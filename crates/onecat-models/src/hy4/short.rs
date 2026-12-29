// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Products of short passes. Matrices that read the same input, or whose results are added up, go in one
//! launch, on the weights that long passes read.

use anyhow::{Result, ensure};
use onecat_ops::linear as ops_linear;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatGemmMixedRowsDesc, OnecatStream};

use super::dense::Dense;

/// Tokens up to which the kernel is the faster one.
const MOST_ROWS: i32 = 32;

/// What a product is written as.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum As {
    Fp16,
    Fp32,
    /// The SiLU of the upper half of the matrix's rows times the lower half. In INT8 only.
    Gated,
}

fn fits(rows: i32) -> bool {
    (1..=MOST_ROWS).contains(&rows) && ops_linear::has_gemm_mixed_rows()
}

/// `x` times every matrix of `products`, each into its place. `false`, with nothing done, if the pass is too
/// long or the kernel does not take one of them.
pub(super) fn below(
    x: DevicePtr,
    products: &[(&Dense, DeviceMutPtr, As)],
    rows: i32,
    stream: OnecatStream,
) -> Result<bool> {
    let mut d = OnecatGemmMixedRowsDesc {
        a: x.as_ptr(),
        num_parts: products.len() as i32,
        m: rows,
        ..Default::default()
    };
    if !fits(rows) || products.len() > d.weights.len() {
        return Ok(false);
    }
    for (i, &(w, out, how)) in products.iter().enumerate() {
        let Some((weight, scale)) = w.parts() else {
            return Ok(false);
        };
        if how == As::Gated && scale.is_null() {
            return Ok(false);
        }
        ensure!(
            i == 0 || d.k == w.cols(),
            "matrices of {} and {} inputs",
            d.k,
            w.cols()
        );
        d.k = w.cols();
        (d.weights[i], d.scales[i]) = (weight.as_ptr(), scale);
        (d.outputs[i], d.rows[i]) = (out.as_mut_ptr(), w.rows());
        d.gated |= i32::from(how == As::Gated) << i;
        d.out_fp32 |= i32::from(how == As::Fp32) << i;
    }
    ops_linear::gemm_mixed_rows(&d, stream)?;
    Ok(true)
}

/// `x0` times `w0` plus `x1` times `w1`, summed in FP32. `false`, with nothing done, as in [`below`].
pub(super) fn beside(
    [(x0, w0), (x1, w1)]: [(DevicePtr, &Dense); 2],
    out: DeviceMutPtr,
    rows: i32,
    stream: OnecatStream,
) -> Result<bool> {
    let (Some((a, a_scale)), Some((b, b_scale))) = (w0.parts(), w1.parts()) else {
        return Ok(false);
    };
    if !fits(rows) || a_scale.is_null() != b_scale.is_null() {
        return Ok(false);
    }
    ensure!(
        w0.rows() == w1.rows(),
        "sums of {} and {} outputs",
        w0.rows(),
        w1.rows()
    );
    let mut d = OnecatGemmMixedRowsDesc {
        a: x0.as_ptr(),
        a1: x1.as_ptr(),
        num_parts: 1,
        m: rows,
        k: w0.cols() + w1.cols(),
        k0: w0.cols(),
        ..Default::default()
    };
    (d.weights[0], d.scales[0]) = (a.as_ptr(), a_scale);
    (d.weights1[0], d.scales1[0]) = (b.as_ptr(), b_scale);
    (d.outputs[0], d.rows[0]) = (out.as_mut_ptr(), w0.rows());
    ops_linear::gemm_mixed_rows(&d, stream)?;
    Ok(true)
}
