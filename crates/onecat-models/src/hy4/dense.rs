// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A matrix as the checkpoint has it, or in INT8 if the packer was asked for that.

use std::ptr;

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatGemmInt8Qpn8Desc,
    OnecatStream, Session,
};
use onecat_weights::WeightArena;

use crate::LinearWeight;

use super::at_mut;
use super::weights::{linear, tensor};

/// Rows that the INT8 kernels take at once. A longer pass writes the matrix out in FP16 first, since its
/// products are twice as fast.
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

    pub(super) fn is_int8(&self) -> bool {
        matches!(self, Self::Int8 { .. })
    }

    pub(super) fn rows(&self) -> i32 {
        match self {
            Self::Plain(w) => w.out_features(),
            Self::Int8 { rows, .. } => *rows as i32,
        }
    }

    pub(super) fn cols(&self) -> i32 {
        match self {
            Self::Plain(w) => w.in_features(),
            Self::Int8 { cols, .. } => *cols as i32,
        }
    }

    /// Where the numbers or codes are, and the scales, which FP16 has none of. `None` for other formats.
    pub(super) fn parts(&self) -> Option<(DevicePtr, *const std::ffi::c_void)> {
        match self {
            Self::Plain(LinearWeight::Fp16 { weight, .. }) => Some((*weight, ptr::null())),
            Self::Plain(_) => None,
            Self::Int8 { codes, scales, .. } => Some((*codes, scales.as_ptr())),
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
        if tokens as usize > INT8_ROWS && work.len() >= rows * cols * 2 {
            let (to, shape) = (at_mut(work, 0), (rows as i32, cols as i32));
            ops_linear::int8_qpn8_to_fp16((codes, scales), to, shape, stream)?;
            let desc = OnecatGemmFp16Desc {
                a: x.as_ptr(),
                b: work.as_ptr(),
                bias: ptr::null(),
                c: out.as_mut_ptr(),
                m: tokens,
                n: rows as i32,
                k: cols as i32,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
            };
            return ops_linear::gemm_fp16(sess, &desc, stream);
        }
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
