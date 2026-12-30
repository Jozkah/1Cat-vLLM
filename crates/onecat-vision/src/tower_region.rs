// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Encoder scratch in memory that somebody else uses between pictures.
//!
//! All buffers that live only while a batch is encoded lie in one region, laid out anew for every
//! batch. The embeddings keep a buffer of their own: the language model reads them afterwards.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, OnecatStream, Session};

use crate::MAX_VIT_SUBBATCH_MERGED_TOKENS;
use crate::tower_types::{VisionTowerConfig, VisionWorkspace};

const ALIGN: usize = 256;

/// One batch: patches, pictures, and whether the MLP is gated.
#[derive(Clone, Copy)]
pub(crate) struct Batch {
    pub patches: usize,
    pub images: usize,
    pub gated_mlp: bool,
}

/// Bytes of the buffers in the order of `VisionWorkspace::lay_out`.
fn sizes(cfg: &VisionTowerConfig, b: Batch) -> [usize; 19] {
    let p = b.patches;
    let hidden = p * cfg.hidden_size * 2;
    let merged = p.div_ceil(cfg.merge_size * cfg.merge_size);
    let rope = p * (cfg.head_dim / 2) * 4;
    let mid = p * cfg.intermediate_size * 2;
    let gated = if b.gated_mlp { mid } else { 0 };
    [
        p * cfg.patch_dim(),
        (b.images + 1) * 4,
        b.images * 8,
        rope,
        rope,
        p * cfg.patch_dim() * 2,
        hidden,
        hidden,
        hidden,
        hidden * 3,
        hidden,
        hidden,
        hidden,
        hidden,
        mid,
        gated,
        gated * 2,
        merged * cfg.merged_dim() * 2,
        merged * cfg.projector_hidden_size * 2,
    ]
}

fn total(sizes: &[usize]) -> usize {
    sizes.iter().map(|s| s.next_multiple_of(ALIGN)).sum()
}

/// What the largest sub-batch of pictures needs.
pub(crate) fn region_bytes(cfg: &VisionTowerConfig, gated_mlp: bool) -> usize {
    let merged = MAX_VIT_SUBBATCH_MERGED_TOKENS;
    total(&sizes(
        cfg,
        Batch {
            patches: merged * cfg.merge_size * cfg.merge_size,
            images: merged,
            gated_mlp,
        },
    ))
}

impl VisionWorkspace {
    /// A workspace that encodes in `region`. Whoever lends it must not use it from the moment a batch
    /// is laid out until the encoder's kernels are done.
    pub fn in_region(sess: &Session, region: DeviceBuffer) -> Result<Self> {
        let mut ws = Self::empty(sess)?;
        ws.region = Some(region);
        Ok(ws)
    }

    /// Gives the buffers of its own back. A region stays: the next pictures need it.
    pub fn release(&mut self, sess: &Session) -> Result<()> {
        let region = self.region.take();
        *self = Self::empty(sess)?;
        self.region = region;
        Ok(())
    }

    #[inline]
    pub fn is_lent(&self) -> bool {
        self.region.is_some()
    }

    /// Places the buffers of a batch in the region, and those that do not fit in there in memory of
    /// their own. False when there is no region.
    pub(crate) fn lay_out(
        &mut self,
        sess: &Session,
        cfg: &VisionTowerConfig,
        batch: Batch,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some(region) = self.region.as_ref() else {
            return Ok(false);
        };
        let mut synced = false;
        let mut at = 0;
        for (slot, bytes) in [
            &mut self.d_rgb_u8,
            &mut self.d_cu_seqlens,
            &mut self.d_grid_hw,
            &mut self.d_rope_cos,
            &mut self.d_rope_sin,
            &mut self.d_patches_fp16,
            &mut self.d_pos_embed,
            &mut self.d_hidden,
            &mut self.d_normed,
            &mut self.d_qkv,
            &mut self.d_q,
            &mut self.d_k,
            &mut self.d_v,
            &mut self.d_attn_out,
            &mut self.d_mlp_mid,
            &mut self.d_mlp_aux,
            &mut self.d_mlp_gate_up,
            &mut self.d_merged,
            &mut self.d_proj_mid,
        ]
        .into_iter()
        .zip(sizes(cfg, batch))
        {
            let fits = at + bytes <= region.len();
            if !fits && slot.owned_len() >= bytes {
                continue;
            }
            // The batch before may still read what is given back here.
            if slot.owned_len() > 0 && !synced {
                ops_mem::stream_sync(stream)?;
                synced = true;
            }
            if fits {
                *slot = region.view(at, bytes);
                at += bytes.next_multiple_of(ALIGN);
            } else {
                *slot = sess.alloc_buffer(0)?;
                *slot = sess.alloc_buffer(bytes)?;
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_region_holds_what_the_workspace_would_allocate() {
        // The encoder of Qwen 3.8 Flash-Next.
        let cfg = VisionTowerConfig {
            hidden_size: 1152,
            intermediate_size: 4304,
            num_layers: 27,
            num_heads: 16,
            head_dim: 72,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            projector_hidden_size: 4608,
            text_hidden_size: 2560,
            layer_norm_eps: 1e-6,
            rope_theta: 10000.0,
            neox_rope: true,
            merge_grouped_patches: true,
            dst_channel_first_patches: true,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            min_pixels: 64 * 32 * 32,
            max_pixels: 4096 * 32 * 32,
        };
        let (merged, patches) = (4096, 16_384);
        let bytes = region_bytes(&cfg, false);
        let own = VisionWorkspace::estimated_vram_bytes_for(&cfg, patches, merged, false);
        let outside = merged * cfg.text_hidden_size * 2 + merged * 4;
        let more = bytes - (own - outside);
        assert!(more < 19 * ALIGN, "{more}");
        assert!(bytes < 768 << 20, "{} MiB", bytes >> 20);
    }
}
