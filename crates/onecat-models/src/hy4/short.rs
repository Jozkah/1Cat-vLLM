// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Products of short passes. Several matrices that read the same input, or whose results are added up, go
//! in one launch, on the weights that long passes read.

use anyhow::{Result, ensure};
use onecat_ops::linear as ops_linear;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatGemmFp16RowsDesc, OnecatStream};

use crate::LinearWeight;

/// Tokens up to which the kernel is the faster one.
const MOST_ROWS: i32 = 32;

/// Whether a pass of `rows` tokens takes these products.
pub(super) fn fits(rows: i32) -> bool {
    (1..=MOST_ROWS).contains(&rows) && ops_linear::has_gemm_fp16_rows()
}

/// `x` times the `weights`, one below the other, cut along their rows into `outs`. Bit `i` of
/// `fp32` makes output `i` FP32. Weights that follow each other in memory count as one; `false`, with
/// nothing done, if more than three remain or one is not FP16.
pub(super) fn stacked(
    x: DevicePtr,
    weights: &[&LinearWeight],
    outs: &[(DeviceMutPtr, i32)],
    fp32: i32,
    rows: i32,
    stream: OnecatStream,
) -> Result<bool> {
    let mut parts: Vec<(DevicePtr, i32)> = Vec::with_capacity(weights.len());
    let mut width = 0;
    for w in weights {
        let LinearWeight::Fp16 { weight, n, k } = **w else {
            return Ok(false);
        };
        ensure!(
            width == 0 || width == k,
            "matrices of {width} and {k} inputs"
        );
        width = k;
        match parts.last_mut() {
            Some((start, above))
                if start.as_u64() + *above as u64 * k as u64 * 2 == weight.as_u64() =>
            {
                *above += n;
            }
            _ => parts.push((weight, n)),
        }
    }
    let mut d = OnecatGemmFp16RowsDesc {
        a: x.as_ptr(),
        num_outs: outs.len() as i32,
        m: rows,
        k: width,
        out_fp32: fp32,
        ..Default::default()
    };
    if parts.len() > d.weights.len() || outs.len() > d.outputs.len() {
        return Ok(false);
    }
    for (i, &(w, n)) in parts.iter().enumerate() {
        (d.weights[i], d.weight_rows[i]) = (w.as_ptr(), n);
    }
    for (i, &(out, n)) in outs.iter().enumerate() {
        (d.outputs[i], d.n_list[i]) = (out.as_mut_ptr(), n);
    }
    ops_linear::gemm_fp16_rows(&d, stream)?;
    Ok(true)
}

/// `x0` times `w0` plus `x1` times `w1`, summed in FP32. `false`, with nothing done, if one is not FP16.
pub(super) fn sum(
    (x0, w0): (DevicePtr, &LinearWeight),
    (x1, w1): (DevicePtr, &LinearWeight),
    out: DeviceMutPtr,
    rows: i32,
    stream: OnecatStream,
) -> Result<bool> {
    let (
        LinearWeight::Fp16 { weight: a, n, k },
        LinearWeight::Fp16 {
            weight: b,
            n: n1,
            k: k1,
        },
    ) = (w0, w1)
    else {
        return Ok(false);
    };
    ensure!(n == n1, "sums of {n} and {n1} outputs");
    let mut d = OnecatGemmFp16RowsDesc {
        a: x0.as_ptr(),
        a1: x1.as_ptr(),
        weight1: b.as_ptr(),
        num_outs: 1,
        m: rows,
        k: k + k1,
        k0: *k,
        ..Default::default()
    };
    (d.weights[0], d.weight_rows[0]) = (a.as_ptr(), *n);
    (d.outputs[0], d.n_list[0]) = (out.as_mut_ptr(), *n);
    ops_linear::gemm_fp16_rows(&d, stream)?;
    Ok(true)
}
