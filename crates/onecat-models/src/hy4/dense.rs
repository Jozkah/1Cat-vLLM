// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A matrix that the packer may have put into fewer bits than the checkpoint has.

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmInt8Qpn8Desc, OnecatStream, Session,
};
use onecat_weights::WeightArena;

use crate::LinearWeight;

use super::weights::{linear, tensor};

/// Rows that the INT8 kernels take at once.
const INT8_ROWS: usize = 512;

pub(super) enum Dense {
    Plain(LinearWeight),
    /// Codes in the order of the QPN8 kernels, and a scale for 128 weights of a row.
    Int8 {
        codes: DevicePtr,
        scales: DevicePtr,
        rows: usize,
        cols: usize,
    },
}

impl Dense {
    pub(super) fn resolve(
        arena: &WeightArena,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let codes = format!("{name}.weight_int8");
        if !arena.has(&codes) {
            return Ok(Self::Plain(linear(arena, name, rows, cols)?));
        }
        let scales = tensor(arena, &format!("{codes}_scale"), &[cols / 128, rows])?;
        Ok(Self::Int8 {
            codes: tensor(arena, &codes, &[rows, cols])?,
            scales,
            rows,
            cols,
        })
    }

    /// The matrix if it is in FP16, and so can share a launch with others.
    pub(super) fn in_fp16(&self) -> Option<&LinearWeight> {
        match self {
            Self::Plain(w @ LinearWeight::Fp16 { .. }) => Some(w),
            _ => None,
        }
    }

    pub(super) fn forward(
        &self,
        sess: &Session,
        x: DevicePtr,
        out: DeviceMutPtr,
        tokens: i32,
        work: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let (codes, scales, rows, cols) = match self {
            Self::Plain(w) => {
                let (x, out, size) = (x.as_ptr(), out.as_mut_ptr(), work.len());
                return w.forward(sess, x, out, tokens, work.as_mut_ptr(), size, stream);
            }
            &Self::Int8 {
                codes,
                scales,
                rows,
                cols,
            } => (codes, scales, rows, cols),
        };
        for first in (0..tokens as usize).step_by(INT8_ROWS) {
            let outs = [out.byte_add(first * rows * 2)];
            let widths = [rows as i32];
            ops_linear::gemm_int8_qpn8_sm70(
                &OnecatGemmInt8Qpn8Desc {
                    a: x.byte_add(first * cols * 2).as_ptr(),
                    codes: codes.as_ptr(),
                    scales_f16: scales.as_ptr(),
                    outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs),
                    n_list: widths.as_ptr(),
                    num_outs: 1,
                    m: INT8_ROWS.min(tokens as usize - first) as i32,
                    k: cols as i32,
                    alpha: 1.0,
                    ..Default::default()
                },
                stream,
            )?;
        }
        Ok(())
    }
}
