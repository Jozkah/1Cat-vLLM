// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Four-bit experts as the checkpoint stores them, rearranged in place for the kernels that read them fast.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatMoeNvfp4PrepackDesc, OnecatQuantLayout,
    OnecatStream,
};

use super::MoeExperts;

impl MoeExperts {
    /// Bytes that [`Self::arrange`] works in, 0 if there is nothing to do.
    pub fn arrange_bytes(&self) -> usize {
        let Self::Nvfp4 {
            layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
            num_experts,
            hidden_size,
            inter_size,
            ..
        } = *self
        else {
            return 0;
        };
        if num_experts <= 0 || hidden_size % 32 != 0 || inter_size % 32 != 0 {
            return 0;
        }
        // The larger of the two: gate and up projection, with a scale for 16 numbers of half a byte.
        let codes = num_experts as usize * inter_size as usize * hidden_size as usize;
        codes.next_multiple_of(256) + codes / 8
    }

    /// Rearranges the codes and scales of experts in the checkpoint's order. `work` holds
    /// [`Self::arrange_bytes`].
    pub fn arrange(&mut self, work: &DeviceBuffer, stream: OnecatStream) -> Result<()> {
        if self.arrange_bytes() == 0 {
            return Ok(());
        }
        let Self::Nvfp4 {
            w13_codes,
            w13_scales,
            w2_codes,
            w2_scales,
            layout,
            vec4_interleaved,
            num_experts,
            hidden_size,
            inter_size,
            ..
        } = self
        else {
            return Ok(());
        };
        for (codes, scales, n_rows, k_cols, is_w13) in [
            (*w13_codes, *w13_scales, 2 * *inter_size, *hidden_size, true),
            (*w2_codes, *w2_scales, *hidden_size, *inter_size, false),
        ] {
            let bytes = *num_experts as usize * n_rows as usize * k_cols as usize / 2;
            let scales_at = bytes.next_multiple_of(256);
            ops_moe::moe_nvfp4_qpn_prepack(
                &OnecatMoeNvfp4PrepackDesc {
                    raw_codes: codes.as_ptr(),
                    raw_scales: scales.as_ptr(),
                    dst_qcodes: work.as_mut_ptr(),
                    dst_qscales: DeviceMutPtr::from_buf_offset(work, scales_at).as_mut_ptr(),
                    num_experts: *num_experts,
                    n_rows,
                    k_cols,
                    vec4_interleaved: true,
                    is_w13,
                },
                stream,
            )?;
            for (to, from, bytes) in [(codes, 0, bytes), (scales, scales_at, bytes / 8)] {
                let to = DeviceMutPtr::from_raw_u64(to.as_u64());
                ops_mem::memcpy_d2d_async(
                    to,
                    DevicePtr::from_buf_offset(work, from),
                    bytes,
                    stream,
                )?;
            }
        }
        *layout = OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2;
        *vec4_interleaved = true;
        Ok(())
    }
}
