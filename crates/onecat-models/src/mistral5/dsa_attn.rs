// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) DCP Token-Sparse MQA-1 (D=256) attention step of the DSA layer
// (pure safe Rust, zero unsafe, zero panic).

use std::ptr;

use anyhow::Result;
use onecat_ops::attention as ops_attn;
use onecat_ops::comm as ops_comm;
use onecat_ops::mla as ops_mla;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDcpLseCombineDesc, OnecatDcpMqaKvWriteDesc,
    OnecatDcpTokenSparseMqaDesc, OnecatDtype, OnecatStream,
};

use super::dsa::DsaLayerArgs;
use super::types::Mistral5ExecView;
use crate::blocks::require_comm;

impl Mistral5ExecView<'_> {
    /// For the few rows of a round that search their context: the KV write `kv`, the LayerNorm of
    /// the index queries' input, the index keys and weights and the AllGather of the attention's
    /// queries, in one launch. Returns where all ranks' queries will be. They are sent, not waited
    /// for: the one-launch top-k of the search is what waits for every rank.
    pub(super) fn prepare_dsa_round(
        &self,
        comm: Option<&Comm>,
        args: &DsaLayerArgs<'_>,
        kv: &OnecatDcpMqaKvWriteDesc,
        kw_ready: bool,
        stream: OnecatStream,
    ) -> Result<Option<DevicePtr>> {
        let (sh, sc) = (self.shared, self.scratch);
        let (dcp, rows) = (sh.dcp_size.max(1), args.num_tokens as usize);
        let direct = ops_mla::has_mla_index_topk_direct(comm, dcp, rows, sh.dsa_topk.max(1));
        let (Some(comm), true) = (comm, direct && kw_ready && !self.is_dense_causal(args)) else {
            return Ok(None);
        };
        let q = (
            DevicePtr::from_buf(&sc.d_dsa_out),
            sh.local_q_heads * sh.head_dim,
        );
        let (norm, index) = (self.dsa_norm_desc(args), self.dsa_prep_desc(args, true));
        ops_mla::attn_dsa_round_prep(comm, &norm, kv, &index, q, stream)
    }

    /// Executes DCP Token-Sparse MQA-1 `D=256` attention (`q` in `self.scratch.d_dsa_out`, all
    /// ranks' queries in `gathered` if `prepare_dsa_round` has sent them) and returns a device
    /// pointer to the contiguous `[T, local_q_dim]` FP16 attention output.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_dsa_sparse_mqa(
        &self,
        comm: Option<&Comm>,
        args: &DsaLayerArgs<'_>,
        q_geom: (i32, i32, i32),
        q_src_in_qkv: bool,
        gathered: Option<DevicePtr>,
        dense_causal: bool,
        dcp: usize,
        num_tokens_u: usize,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let (local_q_heads, head_dim, local_q_dim) = q_geom;
        let (sh, sc) = (self.shared, self.scratch);
        let q_slice_elems = num_tokens_u * (local_q_dim as usize);
        let q_local_buf = if q_src_in_qkv {
            &sc.d_dsa_qkv
        } else {
            &sc.d_dsa_out
        };
        let non_q_buf = if q_src_in_qkv {
            &sc.d_dsa_out
        } else {
            &sc.d_dsa_qkv
        };
        let out_chunk_b = (q_slice_elems * 2).next_multiple_of(16);
        let lse_chunk_b = (num_tokens_u * (local_q_heads as usize) * 4).next_multiple_of(16);
        let peer_stride_b = out_chunk_b + lse_chunk_b;
        let (q_ptr, out_local, lse_local, q_is_ag, peer_stride_i64) = if dcp > 1 {
            if gathered.is_none() {
                ops_comm::all_gather(
                    require_comm(comm, "Mistral5 DCP Q AllGather")?,
                    DevicePtr::from_buf(q_local_buf),
                    DeviceMutPtr::from_buf(&sc.d_dsa_q_ag),
                    q_slice_elems,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
            }
            (
                gathered
                    .unwrap_or(DevicePtr::from_buf(&sc.d_dsa_q_ag))
                    .as_ptr(),
                sc.d_dsa_out_local.as_mut_ptr(),
                DeviceMutPtr::from_buf_offset(&sc.d_dsa_out_local, out_chunk_b)
                    .as_typed_mut_ptr::<f32>(),
                1,
                peer_stride_b as i64,
            )
        } else {
            // Zero aliasing: write attention output into whichever of d_dsa_out / d_dsa_qkv does not hold Q.
            (
                q_local_buf.as_ptr(),
                non_q_buf.as_mut_ptr(),
                ptr::null_mut(),
                0,
                0,
            )
        };

        let topk_ptr = if dense_causal {
            ptr::null()
        } else {
            DevicePtr::from_buf(&sc.d_idx_topk).as_typed_ptr::<i32>()
        };
        let mqa_desc = OnecatDcpTokenSparseMqaDesc {
            q: q_ptr,
            k_cache: args.kv_layer.k_cache.as_ptr(),
            v_cache: args.kv_layer.v_cache.as_ptr(),
            k_scales: DevicePtr::from_opt_buf(args.kv_layer.k_scales.as_ref())
                .as_typed_ptr::<f32>(),
            v_scales: DevicePtr::from_opt_buf(args.kv_layer.v_scales.as_ref())
                .as_typed_ptr::<f32>(),
            block_table: args.block_table.as_typed_ptr::<i32>(),
            topk_tokens: topk_ptr,
            token_to_seq: args.token_to_seq.as_typed_ptr::<i32>(),
            seq_lens: args.seq_lens.as_typed_ptr::<i32>(),
            query_positions: args.positions.as_typed_ptr::<i32>(),
            out_local,
            lse_local,
            workspace: ws_ptr.as_mut_ptr(),
            workspace_bytes: ws_bytes,
            peer_stride_bytes: peer_stride_i64,
            num_seqs: args.num_seqs,
            num_tokens: args.num_tokens,
            max_q_len: args.max_q_len,
            top_k: sh.dsa_topk,
            topk_stride: if dense_causal { -1 } else { sh.dsa_topk },
            max_blocks_per_seq: args.max_blocks_per_seq,
            num_q_heads: local_q_heads,
            num_kv_heads: 1,
            head_dim,
            block_size: sh.dsa_kv.block_size,
            dcp_size: dcp as i32,
            dcp_rank: sh.dcp_rank as i32,
            virtual_dummy_block: sh.dsa_kv.virtual_dummy_block,
            phys_dummy_block: sh.dsa_kv.phys_dummy_block,
            q_is_ag_layout: q_is_ag,
            softmax_scale: (head_dim as f32).powf(-0.5),
            kv_codec: args.kv_codec,
        };
        ops_attn::attn_dcp_token_sparse_mqa(&mqa_desc, stream)?;
        if dcp == 1 {
            return Ok(DevicePtr::from_buf(non_q_buf));
        }

        // Single fused NVLink AllToAll exchanging packed `[O_peer, LSE_peer]` per shard (1 RTT).
        ops_comm::all_to_all(
            require_comm(comm, "Mistral5 DCP (O, LSE) AllToAll")?,
            DevicePtr::from_buf(&sc.d_dsa_out_local),
            DeviceMutPtr::from_buf(&sc.d_dsa_out_ag),
            peer_stride_b / 2,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        let comb_desc = OnecatDcpLseCombineDesc {
            out_partials: sc.d_dsa_out_ag.as_ptr(),
            lse_partials: DevicePtr::from_buf_offset(&sc.d_dsa_out_ag, out_chunk_b)
                .as_typed_ptr::<f32>(),
            output: sc.d_dsa_out.as_mut_ptr(),
            peer_stride_bytes: peer_stride_i64,
            num_tokens: args.num_tokens,
            num_q_heads: local_q_heads,
            head_dim,
            num_shards: dcp as i32,
            ..Default::default()
        };
        ops_attn::attn_dcp_lse_combine(&comb_desc, stream)?;
        Ok(DevicePtr::from_buf(&sc.d_dsa_out))
    }
}
