// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Target and MTP score virtual pages. Only overflow remaps KV reads and writes
// into GPU hot slots. The draft flushes inline before reusing target scratch.

use anyhow::Result;
use onecat_ops::attention as ops_attn;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatQsaSparseAttnDesc, OnecatStream, Session};

use crate::blocks::{DcpAttentionArgs, PagedKvArena, TIERED_OVERFLOW_GRAPH_BIT, TieredKvShared};

use super::Qwen4MoeRank;
use super::shared::Qwen4ExecView;
use super::types::TargetStepPtrs;

/// All ranks must split the same queries, even when a larger local pool could
/// serve the entire pass. The shared limit counts virtual blocks, not DCP pages.
fn prefill_read_slots(local: usize, common_blocks: usize, dcp: usize, writes: usize) -> usize {
    local.min(common_blocks / dcp).saturating_sub(writes)
}

/// How many queries of a prompt pass one sparse attention call may take so that every page they read
/// has one of the `avail_read` hot slots; `None` when the whole pass fits in one call.
///
/// A sequence never reads more pages than it has, however many queries read them. Only
/// `queries * topk` would cut a pass over a conversation into dozens of calls. `all_pages` are those
/// of all sequences on the DCP rank that holds the most, `longest_pages` those of one sequence.
fn prefill_sub_queries(
    avail_read: usize,
    topk: usize,
    num_tokens: usize,
    (all_pages, longest_pages): (usize, usize),
) -> Option<usize> {
    let raw_sub = (avail_read / topk.max(1)).max(1);
    if num_tokens <= raw_sub || all_pages <= avail_read {
        return None;
    }
    if longest_pages <= avail_read {
        return Some(num_tokens);
    }
    Some(if raw_sub >= 64 {
        ((raw_sub / 64) * 64).min(256)
    } else if raw_sub >= 16 {
        (raw_sub / 16) * 16
    } else {
        raw_sub
    })
}

impl Qwen4ExecView<'_> {
    /// Returns `(kv_slot_mapping, tiered_active)` for layer `li`.
    /// Fast Path (`!overflow_active`) executes ZERO extra kernels and matches native GPU/DCP.
    #[inline]
    pub(super) fn tiered_prepare_kv_write(
        &self,
        li: usize,
        virtual_slots: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<(DevicePtr, bool)> {
        let sh = self.shared;
        let kv = (&sh.kv_arena, sh.tiered_kv.as_ref());
        self.prepare_arena_write(kv, li, virtual_slots, num_tokens, stream)
    }

    pub(super) fn prepare_arena_write(
        &self,
        (arena, tier): (&PagedKvArena, Option<&TieredKvShared>),
        li: usize,
        virtual_slots: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<(DevicePtr, bool)> {
        if let (Some(tkv), Some(sc_tkv)) = (tier, self.tiered_scratch)
            && tkv.is_overflow_active()
        {
            let slots =
                sc_tkv.prepare_layer_writes(tkv, arena, li, virtual_slots, num_tokens, stream)?;
            return Ok((slots, true));
        }
        let slots = if let Some(dcp) = self.dcp {
            dcp.map_slots(virtual_slots, num_tokens, arena, stream)?
        } else {
            virtual_slots
        };
        Ok((slots, false))
    }

    /// Launches async write-behind D2H flush for layer `li` when Active Overflow is engaged.
    /// Returns `true` when async write-behind is in-flight so `resolve_layer_read` pins writes.
    #[inline]
    pub(super) fn tiered_after_kv_write(
        &self,
        li: usize,
        virtual_slots: DevicePtr,
        num_tokens: i32,
        tiered_active: bool,
        stream: OnecatStream,
    ) -> Result<bool> {
        if !tiered_active {
            return Ok(false);
        }
        if let (Some(tkv), Some(sc_tkv)) = (self.shared.tiered_kv.as_ref(), self.tiered_scratch) {
            return sc_tkv.flush_layer_writes(
                tkv,
                &self.shared.kv_arena,
                li,
                virtual_slots,
                num_tokens,
                stream,
            );
        }
        Ok(false)
    }

    /// Resolves sparse (or dense) visible pages into GPU L1 hot slots and returns the attention
    /// `block_table` pointer (`self.d_block_table` with 0 overhead on Fast Path; remapped hot
    /// `d_resolved_block_table` on Active Overflow).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn tiered_resolve_attn_bt(
        &self,
        li: usize,
        use_sparse: bool,
        ptrs: &TargetStepPtrs,
        dims: (i32, i32, i32),
        flags: (bool, bool),
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let sh = self.shared;
        let (pin, active) = flags;
        let kv = (&sh.kv_arena, sh.tiered_kv.as_ref().filter(|_| active));
        self.resolve_arena_read(kv, li, use_sparse, ptrs, dims, pin, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_arena_read(
        &self,
        (arena, tier): (&PagedKvArena, Option<&TieredKvShared>),
        li: usize,
        use_sparse: bool,
        ptrs: &TargetStepPtrs,
        dims: (i32, i32, i32),
        pin_active_writes: bool,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let (num_seqs, num_tokens, max_blocks_per_seq) = dims;
        let virt_bt = DevicePtr::from_buf(self.d_block_table);
        let sh = self.shared;
        let (Some(tkv), Some(sc_tkv)) = (tier, self.tiered_scratch) else {
            return Ok(virt_bt);
        };
        let (topk_ptr, topk_num) = if use_sparse {
            (
                DevicePtr::from_buf(&self.scratch.d_topk_pages),
                sh.qsa_topk_num_pages,
            )
        } else {
            (DevicePtr::null(), 0)
        };
        sc_tkv.resolve_layer_read(
            tkv,
            arena,
            li,
            virt_bt,
            topk_ptr,
            ptrs.seq_lens,
            ptrs.q_start,
            ptrs.positions,
            num_seqs,
            num_tokens,
            max_blocks_per_seq,
            topk_num,
            true,
            pin_active_writes,
            stream,
        )
    }

    /// Zero-overflow query-sub-chunked sparse prefill attention for Active Sparse Host KV.
    ///
    /// Guarantees `sub_q * topk_num_pages <= partition_hot_capacity - write_pages` on every
    /// sub-chunk so GPU L1 hot-slot resolution can mathematically NEVER overflow (`kCntOverflow=0`)
    /// during long-context 4K-chunk prefill (e.g. 500K-1M context on tight VRAM), while keeping
    /// Q/K/V GEMMs, GDN, QSA Scorer, TopK, O-proj, and MoE at full `M = 4096` Tensor Core speed.
    /// Returns `Ok(Some(gate_fused))` if handled, or `Ok(None)` when single-shot fits safely.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_run_tiered_sparse_prefill_subchunked(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        li: usize,
        gate_ptr: DevicePtr,
        ptrs: &TargetStepPtrs,
        dims: (i32, i32, i32, i32, i32),
        softmax_scale: f32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        flags: (bool, bool),
        stream: OnecatStream,
    ) -> Result<Option<bool>> {
        let (num_seqs, num_tokens, max_q_len, max_kv_len, max_blocks_per_seq) = dims;
        let (pin_active_writes, tiered_active) = flags;
        if !tiered_active || max_q_len <= 8 || num_seqs <= 0 || num_tokens <= 0 {
            return Ok(None);
        }
        let sh = self.shared;
        let sc = self.scratch;
        let (Some(tkv), Some(sc_tkv)) = (sh.tiered_kv.as_ref(), self.tiered_scratch) else {
            return Ok(None);
        };
        let q_starts = sc_tkv.query_start_loc();
        if q_starts.len() <= (num_seqs as usize) {
            return Ok(None);
        }
        let part_hot = tkv.partition_hot_capacity(sc_tkv.lane_id());
        let dcp = sh.kv_arena.dcp_size.max(1);
        let blk_sz = sh.kv_arena.block_size.max(1) as usize;
        let write_pages =
            ((num_tokens as usize) / blk_sz + (num_seqs as usize) * 2).div_ceil(dcp) + 16;
        let avail_read = prefill_read_slots(part_hot, tkv.prefill_block_limit(), dcp, write_pages);
        let topk_num = sh.qsa_topk_num_pages.max(1) as usize;
        let Some(safe_sub_q) = prefill_sub_queries(
            avail_read,
            topk_num,
            num_tokens as usize,
            sc_tkv.seq_pages(),
        ) else {
            return Ok(None);
        };
        let safe_sub_q = safe_sub_q as i32;

        let q_dim_local = (sh.local_q_heads * sh.head_dim) as usize;
        let kv = &sh.kv_arena.layers[li];
        let ks = DeviceMutPtr::from_opt_buf(kv.k_scales.as_ref());
        let vs = DeviceMutPtr::from_opt_buf(kv.v_scales.as_ref());

        for s in 0..(num_seqs as usize) {
            let s_beg = q_starts[s].max(0);
            let s_end = q_starts[s + 1].clamp(s_beg, num_tokens);
            let mut q_off = s_beg;
            while q_off < s_end {
                let cur_q = (s_end - q_off).min(safe_sub_q);
                let q_off_u = q_off as usize;
                let sub_bt_src = DevicePtr::from_buf_offset(
                    self.d_block_table,
                    s * (max_blocks_per_seq as usize) * 4,
                );
                let sub_seq_lens = ptrs.seq_lens.byte_add(s * 4);
                let sub_topk = DevicePtr::from_buf_offset(&sc.d_topk_pages, q_off_u * topk_num * 4);
                let sub_pos = ptrs.positions.byte_add(q_off_u * 4);
                let sub_q_start = sc_tkv.sub_q_start_ptr(cur_q as usize);
                let sub_q = DevicePtr::from_buf_offset(&sc.d_qkv, q_off_u * q_dim_local * 2);
                let sub_out =
                    DeviceMutPtr::from_buf_offset(&sc.d_attn_out, q_off_u * q_dim_local * 2);
                let sub_gate = if gate_ptr.is_null() {
                    DevicePtr::null()
                } else {
                    gate_ptr.byte_add(q_off_u * q_dim_local * 2)
                };

                let attn_bt = sc_tkv.resolve_layer_read(
                    tkv,
                    &sh.kv_arena,
                    li,
                    sub_bt_src,
                    sub_topk,
                    sub_seq_lens,
                    sub_q_start,
                    sub_pos,
                    1,
                    cur_q,
                    max_blocks_per_seq,
                    sh.qsa_topk_num_pages,
                    true,
                    pin_active_writes,
                    stream,
                )?;

                if let Some(dcp_st) = self.dcp {
                    dcp_st.forward_attention(
                        sess,
                        comm,
                        &DcpAttentionArgs {
                            q: sub_q,
                            kv_arena: &sh.kv_arena,
                            kv_layer_idx: li,
                            block_table: attn_bt,
                            topk_pages: sub_topk,
                            seq_lens: sub_seq_lens,
                            query_start_loc: sub_q_start,
                            query_positions: sub_pos,
                            q_gate: sub_gate,
                            output: sub_out,
                            workspace: ws_ptr,
                            workspace_bytes: ws_bytes,
                            num_seqs: 1,
                            num_tokens: cur_q,
                            max_q_len: cur_q,
                            max_kv_len,
                            max_blocks_per_seq,
                            topk_num_pages: sh.qsa_topk_num_pages,
                            softmax_scale,
                            is_causal: true,
                        },
                        stream,
                    )?;
                } else {
                    ops_attn::qsa_sparse_attention(
                        sess,
                        &OnecatQsaSparseAttnDesc {
                            q: sub_q.as_ptr(),
                            k_cache: kv.k_cache.as_ptr(),
                            v_cache: kv.v_cache.as_ptr(),
                            k_scales: ks.as_ptr(),
                            v_scales: vs.as_ptr(),
                            block_table: attn_bt.as_typed_ptr::<i32>(),
                            topk_pages: sub_topk.as_typed_ptr::<i32>(),
                            token_to_seq: sc_tkv.sub_zero_t2s_ptr().as_typed_ptr::<i32>(),
                            seq_lens: sub_seq_lens.as_typed_ptr::<i32>(),
                            query_positions: sub_pos.as_typed_ptr::<i32>(),
                            output: sub_out.as_mut_ptr(),
                            workspace: ws_ptr.as_mut_ptr(),
                            workspace_bytes: ws_bytes,
                            num_seqs: 1,
                            num_tokens: cur_q,
                            topk_num_pages: sh.qsa_topk_num_pages,
                            max_blocks_per_seq,
                            num_q_heads: sh.local_q_heads,
                            num_kv_heads: sh.local_kv_heads,
                            head_dim: sh.head_dim,
                            block_size: sh.kv_arena.block_size,
                            softmax_scale,
                            kv_codec: sh.kv_arena.kv_codec,
                        },
                        stream,
                    )?;
                }
                q_off += cur_q;
            }
        }
        Ok(Some(self.dcp.is_some()))
    }

    /// Runs DCP attention with automatic zero-overflow sub-chunking when Active Sparse Host KV
    /// is active during long-context sparse prefill, or single-shot DCP attention otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qsa_dcp_attention(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        dcp: &crate::blocks::DcpAttentionState,
        li: usize,
        use_sparse: bool,
        gate_ptr: DevicePtr,
        ptrs: &TargetStepPtrs,
        dims: (i32, i32, i32, i32, i32),
        softmax_scale: f32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        flags: (bool, bool),
        stream: OnecatStream,
    ) -> Result<bool> {
        if use_sparse
            && let Some(gf) = self.try_run_tiered_sparse_prefill_subchunked(
                sess,
                comm,
                li,
                gate_ptr,
                ptrs,
                dims,
                softmax_scale,
                ws_ptr,
                ws_bytes,
                flags,
                stream,
            )?
        {
            return Ok(gf);
        }
        let (num_seqs, num_tokens, max_q_len, max_kv_len, max_blocks_per_seq) = dims;
        let sh = self.shared;
        let sc = self.scratch;
        let attn_bt = self.tiered_resolve_attn_bt(
            li,
            use_sparse,
            ptrs,
            (num_seqs, num_tokens, max_blocks_per_seq),
            flags,
            stream,
        )?;
        dcp.forward_attention(
            sess,
            comm,
            &DcpAttentionArgs {
                q: DevicePtr::from_buf(&sc.d_qkv),
                kv_arena: &sh.kv_arena,
                kv_layer_idx: li,
                block_table: attn_bt,
                topk_pages: if use_sparse {
                    DevicePtr::from_buf(&sc.d_topk_pages)
                } else {
                    DevicePtr::null()
                },
                seq_lens: ptrs.seq_lens,
                query_start_loc: ptrs.q_start,
                query_positions: ptrs.positions,
                q_gate: gate_ptr,
                output: DeviceMutPtr::from_buf(&sc.d_attn_out),
                workspace: ws_ptr,
                workspace_bytes: ws_bytes,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                topk_num_pages: if use_sparse { sh.qsa_topk_num_pages } else { 0 },
                softmax_scale,
                is_causal: true,
            },
            stream,
        )?;
        Ok(true)
    }

    /// Closes the CUDA-Graph-safe write-behind fork-join edge at the end of a layer range.
    #[inline]
    pub(super) fn tiered_join_write_behind(&self, stream: OnecatStream) -> Result<()> {
        if let (Some(tkv), Some(sc_tkv)) = (self.shared.tiered_kv.as_ref(), self.tiered_scratch)
            && tkv.is_overflow_active()
        {
            sc_tkv.join_write_behind(tkv, stream)?;
        }
        Ok(())
    }
}

impl Qwen4MoeRank {
    /// Active dummy KV block ID for padded step/graph rows:
    ///   - Fast Path (`!overflow_active`): `kv_arena.dummy_block` (`l1_hot_virtual_blocks`)
    ///   - Active Overflow (`overflow_active`): `tiered_kv.virtual_dummy_block()` (`total_virtual_blocks`)
    #[inline]
    pub(super) fn active_dummy_kv_block(&self) -> i32 {
        match self.shared.tiered_kv.as_ref() {
            Some(tkv) if tkv.is_overflow_active() => tkv.virtual_dummy_block(),
            _ => self.shared.kv_arena.dummy_block,
        }
    }

    #[inline]
    pub(super) fn usable_kv_blocks_impl(&self) -> usize {
        self.shared
            .tiered_kv
            .as_ref()
            .map_or(self.shared.kv_arena.usable_blocks, |t| {
                t.total_virtual_blocks()
            })
    }

    #[inline]
    pub(super) fn l1_hot_kv_blocks_impl(&self) -> usize {
        self.shared
            .tiered_kv
            .as_ref()
            .map_or(self.shared.kv_arena.usable_blocks, |t| {
                t.l1_hot_virtual_blocks()
            })
    }

    #[inline]
    pub(super) fn tiered_kv_overflow_active_impl(&self) -> bool {
        self.shared
            .tiered_kv
            .as_ref()
            .is_some_and(|t| t.is_overflow_active())
    }

    #[inline]
    pub(super) fn active_graph_key_bit(&self) -> u64 {
        if self.tiered_kv_overflow_active_impl() {
            TIERED_OVERFLOW_GRAPH_BIT
        } else {
            0
        }
    }

    #[inline]
    pub(super) fn active_sub_key_bit(&self) -> usize {
        if self.tiered_kv_overflow_active_impl() {
            0x8000
        } else {
            0
        }
    }

    /// Gives the hot slots that the picture encoder borrows to it, or back to the pool.
    pub(super) fn lend_scratch(&self, out: bool, stream: OnecatStream) -> Result<()> {
        let Some(tkv) = self.shared.tiered_kv.as_ref() else {
            return Ok(());
        };
        // A pass that was given up between two layers has not waited for its copies to host memory.
        if out && let Some(lane) = self.tiered_scratch.as_ref() {
            lane.join_write_behind(tkv, stream)?;
        }
        tkv.lend(out, stream)
    }

    pub(super) fn sync_tiered_kv_state_impl(
        &mut self,
        sess: &Session,
        dirty_generations: &[(i32, u64)],
        overflow_active: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref tkv) = self.shared.tiered_kv else {
            return Ok(());
        };
        let prev = tkv.is_overflow_active();
        tkv.lend(false, stream)?;
        tkv.sync_state(
            sess,
            &self.shared.kv_arena,
            dirty_generations,
            overflow_active,
            stream,
        )?;
        if let Some(mtp) = self.shared.mtp.as_deref()
            && let Some(draft) = &mtp.tiered_kv
        {
            draft.sync_state(
                sess,
                &mtp.kv_arena,
                dirty_generations,
                overflow_active,
                stream,
            )?;
        }
        // When crossing between Fast Path and Active Overflow, active_dummy_kv_block() changes,
        // so invalidate cached DFlash2/MTP block-table diffs cleanly.
        if prev != overflow_active {
            if let Some(ref mut df) = self.dflash2 {
                df.invalidate_bt_cache();
            }
            if let Some(ref mut mtp) = self.mtp {
                mtp.invalidate_bt_cache();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tiered_kv_tests.rs"]
mod tests;
