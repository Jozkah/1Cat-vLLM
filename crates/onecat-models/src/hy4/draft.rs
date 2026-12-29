// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The block drafter (DFly). Five plain layers read the last token, masks for the ones to come, the
//! target's last hidden state, and the target's own cache at the tokens its index picked last. Then the
//! block's positions get their token one after the other, each corrected by the one before it.
//!
//! The block has a row more than it drafts tokens, so its rows are those of the pass that checks it and
//! both read the same positions and block table. Its rows go into the target's cache at positions that the
//! check writes again before it reads them.

use anyhow::{Context, Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, GraphCache, OnecatDflyBlockDesc,
    OnecatDflyDeltaDesc, OnecatDflyPairDesc, OnecatDtype, OnecatRmsNormDesc,
    OnecatSpecRnnMarkovDesc, OnecatStream, Session,
};
use onecat_plan::ModelConfig;
use onecat_weights::WeightArena;

use crate::blocks::{SpecRoundHelpers, require_comm};
use crate::{
    GraphCaptureDims, MTP_DRAFT_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, MtpRoundInput, MtpSyncInput,
    StepInput, spec_graph_key,
};

use super::attention::Reads;
use super::dense::Dense;
use super::ngram::Tokens;
use super::short::As;
use super::sure::drafts_to_check;
use super::weights::{Attention, Mlp, attention, mlp, tensor};
use super::{Hy4Rank, TOPK, at, at_mut};

/// Sequences that a round drafts for at once, and the most tokens it drafts for each.
pub(super) const MOST_SEQS: usize = 8;
const MOST_STEPS: usize = 7;
/// Numbers of the logits' correction before it goes to the vocabulary.
const RANK: i32 = 128;
/// Rows of the block that the target's hidden state is added to.
const FUSED: i32 = 3;

struct DraftLayer {
    norm: DevicePtr,
    attn: Attention,
    ffn_norm: DevicePtr,
    mlp: Mlp,
    /// The target's layer whose cache and picks this one reads.
    target: usize,
}

pub(super) struct Drafter {
    layers: Vec<DraftLayer>,
    token_norm: DevicePtr,
    hidden_norm: DevicePtr,
    fuse: Dense,
    gates: DevicePtr,
    norm: DevicePtr,
    pair_token_norm: DevicePtr,
    pair_hidden_norm: DevicePtr,
    /// Gate and what it gates, from a position's hidden state and from the token picked before it.
    from_hidden: Dense,
    from_token: Dense,
    /// The whole matrix; this rank reads its part of the columns.
    down: DevicePtr,
    out: DevicePtr,
    /// The vocabulary in INT8, if the files have it so.
    head: Option<Dense>,
    scale: Vec<f32>,
    /// The head that says how sure the drafter is of a token.
    sure_weight: DevicePtr,
    sure_bias: f32,
    mask: i32,
    pub(super) steps: usize,
    pub(super) seqs: usize,
    pub(super) capture_steps: usize,
    /// By slot of a sequence: the hidden state of its last checked token, and what the index picked for it.
    hidden: DeviceBuffer,
    picks: Vec<DeviceBuffer>,
    /// By row of the last pass: what the index picked.
    picked: Vec<DeviceBuffer>,
    slots: DeviceBuffer,
    /// The last token of every sequence, then the drafts, position after position, then how sure the
    /// drafter is of each.
    ids: DeviceBuffer,
    lists: DeviceBuffer,
    x: DeviceBuffer,
    pair: DeviceBuffer,
    before: DeviceBuffer,
    /// By row of the block: the correction's part that the hidden state decides.
    known: DeviceBuffer,
    delta: DeviceBuffer,
    zeros: DeviceBuffer,
    /// How sure this rank and all ranks are: they compute the same, but not always to the last bit.
    sure: DeviceBuffer,
    all_sure: DeviceBuffer,
}

impl Drafter {
    /// `None` if the files have no drafter.
    pub(super) fn open(
        sess: &Session,
        arena: &WeightArena,
        model: &ModelConfig,
        (tp, steps, places): (usize, usize, usize),
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        if steps == 0 || !arena.has("draft.fuse.gates") {
            return Ok(None);
        }
        let (c, hidden) = (&model.hy4, model.hidden_size);
        let steps = steps.min(MOST_STEPS);
        if c.draft_layers.is_empty() || c.draft_layers.iter().any(|&l| !c.is_sparse(l)) {
            bail!(
                "the drafter reads layers {:?}, which have no index",
                c.draft_layers
            );
        }
        let layers = c
            .draft_layers
            .iter()
            .enumerate()
            .map(|(i, &target)| {
                let p = format!("draft.layers.{i}");
                let part = |n: &str| tensor(arena, &format!("{p}.{n}.weight"), &[hidden]);
                Ok(DraftLayer {
                    norm: part("input_layernorm")?,
                    attn: attention(arena, &p, model, (c.sparse_heads / tp, true), None)?,
                    ffn_norm: part("post_attention_layernorm")?,
                    mlp: mlp(arena, &format!("{p}.mlp"), hidden, c.draft_inner / tp)?,
                    target,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let norm = |n: &str| tensor(arena, &format!("draft.{n}.weight"), &[hidden]);
        let (rank, inner) = (RANK as usize, hidden / tp);
        let vocab = model.vocab_size / tp;
        let scales = tensor(arena, "draft.correct.scale", &[MOST_STEPS])?;
        let bias = tensor(arena, "draft.sure.bias", &[1])?;
        let (seqs, rows) = (places.min(MOST_SEQS), places.min(MOST_SEQS) * (steps + 1));
        let half = |rows: usize, width: usize| sess.alloc_buffer(rows * width * 2);
        let list = |rows: usize| -> Result<Vec<DeviceBuffer>> {
            let bytes = rows * TOPK as usize * 4;
            (0..layers.len())
                .map(|_| Ok(sess.alloc_zeroed(bytes, stream)?))
                .collect()
        };
        Ok(Some(Self {
            token_norm: norm("fuse.token_norm")?,
            hidden_norm: norm("fuse.hidden_norm")?,
            fuse: Dense::resolve(arena, "draft.fuse.proj", hidden, 2 * hidden)?,
            gates: tensor(arena, "draft.fuse.gates", &[FUSED as usize, hidden])?,
            norm: norm("norm")?,
            pair_token_norm: norm("correct.token_norm")?,
            pair_hidden_norm: norm("correct.hidden_norm")?,
            from_hidden: Dense::resolve(arena, "draft.correct.hidden", 2 * inner, hidden)?,
            from_token: Dense::resolve(arena, "draft.correct.token", 2 * inner, hidden)?,
            down: tensor(arena, "draft.correct.down.weight", &[rank, hidden])?,
            out: tensor(arena, "draft.correct.out.weight", &[vocab, rank])?,
            head: arena
                .has("draft.head.weight_int8")
                .then(|| Dense::resolve(arena, "draft.head", vocab, hidden))
                .transpose()?,
            scale: ops_mem::read_device_vec(scales, MOST_STEPS, stream)?,
            sure_weight: tensor(arena, "draft.sure.weight", &[hidden + rank])?,
            sure_bias: ops_mem::read_device_vec(bias, 1, stream)?[0],
            mask: c.draft_mask,
            steps,
            seqs,
            capture_steps: steps,
            hidden: sess.alloc_zeroed(seqs * hidden * 2, stream)?,
            picks: list(seqs)?,
            picked: list(rows)?,
            slots: sess.alloc_zeroed(seqs * 4, stream)?,
            ids: sess.alloc_zeroed(2 * rows * 4, stream)?,
            lists: sess.alloc_buffer(rows * TOPK as usize * 4)?,
            x: half(rows, hidden)?,
            pair: half(seqs, 2 * hidden)?,
            before: half(seqs, hidden)?,
            known: half(rows, 2 * inner)?,
            delta: half(rows, rank)?,
            zeros: sess.alloc_zeroed(vocab * 4, stream)?,
            sure: sess.alloc_zeroed(rows * 4, stream)?,
            all_sure: sess.alloc_zeroed(tp * rows * 4, stream)?,
            layers,
        }))
    }
}

impl Hy4Rank {
    /// Keeps what the index picked for the rows that may be the last ones of their sequence: `wanted`, or
    /// all rows of a pass that has no more than a round does.
    pub(super) fn keep_picks(
        &self,
        layer: usize,
        rows: i32,
        wanted: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(d) = &self.draft else {
            return Ok(());
        };
        let Some(i) = d.layers.iter().position(|l| l.target == layer) else {
            return Ok(());
        };
        let (from, to) = (at(&self.s.found, 0), at_mut(&d.picked[i], 0));
        let most = d.seqs * (d.steps + 1);
        match wanted {
            Some(list) if !list.is_empty() && list.len() <= most => {
                let ids = at_mut(&self.s.last_visible, 0);
                ops_mem::memcpy_h2d_slice_async(ids, list, stream)?;
                let ids = at(&self.s.last_visible, 0);
                ops_tensor::qpn_gather_rows_fp16(from, ids, to, list.len() as i32, 2 * TOPK, stream)
            }
            None if rows as usize <= most => {
                ops_mem::memcpy_d2d_async(to, from, rows as usize * TOPK as usize * 4, stream)?;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Keeps the hidden state and the picks of row `row` of the last pass for the sequence in `slot`.
    fn keep_state(&self, d: &Drafter, row: usize, slot: i32, stream: OnecatStream) -> Result<()> {
        let Some(slot) = usize::try_from(slot).ok().filter(|&s| s < d.seqs) else {
            return Ok(());
        };
        let of_hidden = self.shape.hidden as usize * 2;
        let of_list = TOPK as usize * 4;
        ops_mem::memcpy_d2d_async(
            at_mut(&d.hidden, slot * of_hidden),
            at(&self.lm_head.d_last_hidden, row * of_hidden),
            of_hidden,
            stream,
        )?;
        for (picks, picked) in d.picks.iter().zip(&d.picked) {
            let (to, from) = (at_mut(picks, slot * of_list), at(picked, row * of_list));
            ops_mem::memcpy_d2d_async(to, from, of_list, stream)?;
        }
        Ok(())
    }

    /// The next pass is not a drafted round. A plain step leaves a state for each of its requests behind, which
    /// is kept only if something else than another plain step of theirs follows.
    pub(super) fn follow_step(&mut self, input: &StepInput, stream: OnecatStream) -> Result<()> {
        let next: &[i32] = if input.is_pure_decode {
            &input.mtp_seq_slots
        } else {
            &[]
        };
        self.keep_states(next, stream)
    }

    fn keep_states(&mut self, next: &[i32], stream: OnecatStream) -> Result<()> {
        let left = std::mem::replace(&mut self.left_states, next.to_vec());
        let lost = |slot: &i32| *slot >= 0 && !next.contains(slot);
        if let Some(d) = self.draft.as_ref().filter(|_| left.iter().any(lost)) {
            for (row, &slot) in left.iter().enumerate() {
                self.keep_state(d, row, slot, stream)?;
            }
        }
        Ok(())
    }

    pub(super) fn draft_prefill_sync(&self, input: &StepInput, stream: OnecatStream) -> Result<()> {
        let Some(d) = &self.draft else {
            return Ok(());
        };
        for (s, &slot) in input.mtp_seq_slots.iter().enumerate() {
            let row = input.logit_token_indices.get(s).copied().unwrap_or(-1);
            let output = input.mtp_produces_output.get(s).copied().unwrap_or(false);
            if output && row >= 0 && s < d.seqs * (d.steps + 1) {
                // Both were kept for the wanted rows only, in the order of the list.
                self.keep_state(d, s, slot, stream)?;
            }
        }
        Ok(())
    }

    pub(super) fn draft_sync(&self, sync: &MtpSyncInput, stream: OnecatStream) -> Result<()> {
        let Some(d) = &self.draft else {
            return Ok(());
        };
        let k = sync.mtp_steps.max(0) as usize;
        for s in 0..sync.num_seqs.max(0) as usize {
            let kept = SpecRoundHelpers::clamped_accept_index(&sync.accept_indices, s, k);
            let slot = sync.mtp_seq_slots.get(s).copied().unwrap_or(-1);
            self.keep_state(d, s * (k + 1) + kept, slot, stream)?;
        }
        Ok(())
    }

    fn norm_rows(
        &self,
        x: DevicePtr,
        weight: DevicePtr,
        out: DeviceMutPtr,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: x.as_ptr(),
                weight: weight.as_ptr(),
                output: out.as_mut_ptr(),
                num_tokens: rows,
                hidden_size: self.shape.hidden,
                eps: self.shape.eps,
                ..Default::default()
            },
            stream,
        )
    }

    /// `x` of the drafter plus the block output in `s.out`, summed over the ranks and normed if the block
    /// has a norm for it.
    fn add_out(
        &self,
        d: &Drafter,
        comm: Option<&Comm>,
        norm: Option<DevicePtr>,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let out = &self.s.out;
        let numbers = rows as usize * self.shape.hidden as usize;
        if self.shape.tp > 1 {
            ops_comm::all_reduce(
                require_comm(comm, "the drafter's block output")?,
                at(out, 0),
                at_mut(out, 0),
                numbers,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        if let Some(norm) = norm {
            self.norm_rows(at(out, 0), norm, at_mut(out, 0), rows, stream)?;
        }
        let x = (at(&d.x, 0), at_mut(&d.x, 0));
        ops_norm::add_fp16(x.0, at(out, 0), x.1, numbers as i64, stream)
    }

    /// Drafts for the sequences whose last tokens, slots and positions have been sent to the device.
    fn draft(
        &self,
        ranks: (&Session, Option<&Comm>),
        d: &Drafter,
        dims: GraphCaptureDims,
        stream: OnecatStream,
    ) -> Result<()> {
        let ((sess, comm), s, shape) = (ranks, &self.s, &self.shape);
        let (n, rows, width) = (dims.num_seqs, dims.num_tokens, dims.max_q_len);
        let hidden = shape.hidden;
        let ids = at(&self.step_io.d_token_ids, 0);
        self.embed
            .lookup(comm, ids, at_mut(&s.out, 0), rows, stream)?;
        let slots = at(&d.slots, 0);
        ops_tensor::qpn_gather_rows_fp16(
            at(&d.hidden, 0),
            slots,
            at_mut(&d.before, 0),
            n,
            hidden,
            stream,
        )?;
        ops_spec::dfly_pair_fp16(
            &OnecatDflyPairDesc {
                a_fp16: s.out.as_ptr(),
                a_norm_fp16: d.token_norm.as_ptr(),
                b_fp16: d.before.as_ptr(),
                b_norm_fp16: d.hidden_norm.as_ptr(),
                out_fp16: d.pair.as_mut_ptr(),
                num_seqs: n,
                a_row_stride: width,
                hidden_size: hidden,
                eps: shape.eps,
            },
            stream,
        )?;
        let fuse = [(&d.fuse, at_mut(&s.normed, 0), As::Fp16)];
        self.products(sess, at(&d.pair, 0), &fuse, n, stream)?;
        ops_spec::dfly_block_fp16(
            &OnecatDflyBlockDesc {
                emb_fp16: s.out.as_ptr(),
                fused_fp16: s.normed.as_ptr(),
                gates_fp32: d.gates.as_typed_ptr::<f32>(),
                out_fp16: d.x.as_mut_ptr(),
                num_seqs: n,
                width,
                fused_slots: FUSED.min(width),
                hidden_size: hidden,
            },
            stream,
        )?;
        for (layer, picks) in d.layers.iter().zip(&d.picks) {
            ops_mla::attn_draft_lists(
                (at(picks, 0), slots),
                at(&self.step_io.d_positions, 0),
                at_mut(&d.lists, 0),
                (n, width, TOPK),
                stream,
            )?;
            let (x, normed) = (at(&d.x, 0), at_mut(&s.normed, 0));
            self.norm_rows(x, layer.norm, normed, rows, stream)?;
            let cache = &self.caches[layer.target];
            let list = Reads::Listed(at(&d.lists, 0), TOPK);
            self.attention(ranks, &layer.attn, cache, list, dims, false, stream)?;
            self.add_out(d, comm, Some(layer.attn.out_norm), rows, stream)?;
            self.norm_rows(x, layer.ffn_norm, normed, rows, stream)?;
            let inner = layer.mlp.down.cols();
            self.mlp(sess, &layer.mlp, inner, rows, stream)?;
            self.add_out(d, comm, None, rows, stream)?;
        }
        let last = &self.lm_head.d_last_hidden;
        self.norm_rows(at(&d.x, 0), d.norm, at_mut(last, 0), rows, stream)?;
        if let Some(head) = &d.head {
            let logits = DeviceMutPtr::from_raw(self.lm_head.logits_ptr().cast_mut());
            let words = [(head, logits, As::Fp16)];
            self.products(sess, at(last, 0), &words, rows, stream)?;
        } else {
            let to = (at_mut(&s.work, 0), s.work.len());
            self.lm_head.project_logits_only(
                sess,
                at(last, 0),
                rows,
                to.0,
                to.1,
                32,
                4096,
                stream,
            )?;
        }
        self.pick(ranks, d, dims, stream)
    }

    /// Goes through the block's positions: corrects the logits by the token before, and takes the best.
    fn pick(
        &self,
        ranks: (&Session, Option<&Comm>),
        d: &Drafter,
        dims: GraphCaptureDims,
        stream: OnecatStream,
    ) -> Result<()> {
        let ((sess, comm), s, shape, head) = (ranks, &self.s, &self.shape, &self.lm_head);
        let (n, width, rows) = (dims.num_seqs, dims.max_q_len, dims.num_tokens);
        let (seqs, vocab) = (n as usize, head.vocab_local as usize);
        let inner = d.from_token.rows() / 2;
        let work = (s.work.as_mut_ptr(), s.work.len());
        let normed = at_mut(&s.normed, 0);
        let hidden = at(&head.d_last_hidden, 0);
        self.norm_rows(hidden, d.pair_hidden_norm, normed, rows, stream)?;
        let known = [(&d.from_hidden, at_mut(&d.known, 0), As::Fp16)];
        self.products(sess, at(&s.normed, 0), &known, rows, stream)?;
        let drafts = width as usize - 1;
        for j in 0..drafts {
            let last = at(&d.ids, j * seqs * 4);
            let of_delta = j * seqs * RANK as usize * 2;
            let delta = at_mut(&d.delta, of_delta);
            let before = at_mut(&d.before, 0);
            self.embed.lookup(comm, last, before, n, stream)?;
            self.norm_rows(at(&d.before, 0), d.pair_token_norm, normed, n, stream)?;
            let gate_up = [(&d.from_token, at_mut(&s.gate_up, 0), As::Fp16)];
            self.products(sess, at(&s.normed, 0), &gate_up, n, stream)?;
            ops_spec::dfly_delta_fp16(
                &OnecatDflyDeltaDesc {
                    gate_up_fp16: s.gate_up.as_ptr(),
                    plus_fp16: at(&d.known, j * 2 * inner as usize * 2).as_ptr(),
                    down_fp16: d.down.byte_add(head.rank * inner as usize * 2).as_ptr(),
                    out_fp16: delta.as_mut_ptr(),
                    num_seqs: n,
                    inner_size: inner,
                    rank_dim: RANK,
                    down_stride: shape.hidden,
                    plus_stride: width,
                    scale: d.scale.get(j).copied().unwrap_or(0.0),
                },
                stream,
            )?;
            if shape.tp > 1 {
                ops_comm::all_reduce(
                    require_comm(comm, "the drafter's correction")?,
                    at(&d.delta, of_delta),
                    delta,
                    seqs * RANK as usize,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
            }
            ops_spec::spec_markov_vocab_argmax(
                &OnecatSpecRnnMarkovDesc {
                    latent_out_fp16: delta.as_mut_ptr(),
                    base_logits: at(&head.d_logits, j * vocab * 2).as_ptr(),
                    fold_weight_fp16: d.out.as_ptr(),
                    fold_bias_fp32: at(&d.zeros, 0).as_typed_ptr::<f32>(),
                    out_max_vals: at_mut(&head.d_local_max_vals, 0).as_typed_mut_ptr::<f32>(),
                    out_max_ids: at_mut(&head.d_local_max_ids, 0).as_typed_mut_ptr::<i32>(),
                    workspace: work.0,
                    workspace_bytes: work.1,
                    num_seqs: n,
                    rank_dim: RANK,
                    local_vocab_size: head.vocab_local,
                    vocab_offset: head.vocab_offset,
                    base_row_stride: width * head.vocab_local,
                    ..Default::default()
                },
                stream,
            )?;
            let to = at_mut(&d.ids, (j + 1) * seqs * 4);
            head.finish_greedy_argmax(comm, n, to, true, true, false, stream)?;
        }
        ops_spec::dfly_confidence_fp16(
            (hidden, at(&d.delta, 0), d.sure_weight, d.sure_bias),
            at_mut(&d.sure, 0),
            (n, width - 1, width, shape.hidden, RANK),
            stream,
        )?;
        let (bytes, mut sure) = (drafts * seqs * 4, at(&d.sure, 0));
        if shape.tp > 1 {
            // Every rank goes by the first one's.
            ops_comm::all_gather(
                require_comm(comm, "the drafter's confidence")?,
                sure,
                at_mut(&d.all_sure, 0),
                bytes,
                OnecatDtype::ONECAT_DTYPE_UINT8,
                stream,
            )?;
            sure = at(&d.all_sure, 0);
        }
        let to = at_mut(&d.ids, (drafts + 1) * seqs * 4);
        ops_mem::memcpy_d2d_async(to, sure, bytes, stream)?;
        Ok(())
    }

    /// Whether the round runs on its graphs, and the sequences that its passes then have.
    fn round_size(
        &self,
        graphs: &GraphCache,
        round: &MtpRoundInput,
        bucket: Option<usize>,
        most: usize,
    ) -> (bool, usize) {
        let (n, k) = (round.num_seqs as usize, round.mtp_steps as usize);
        let of = |base, b| spec_graph_key(base, b, k, most);
        let recorded = bucket.filter(|&b| {
            b >= n
                && round.max_kv_len <= self.graph_most()
                && graphs.has(of(MTP_DRAFT_GRAPH_BASE, b))
                && graphs.has(of(MTP_VERIFY_GRAPH_BASE, b))
        });
        (recorded.is_some(), recorded.unwrap_or(n))
    }

    pub(super) fn draft_round(
        &mut self,
        ranks: (&Session, Option<&Comm>),
        graphs: &GraphCache,
        round: &MtpRoundInput,
        bucket: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.keep_states(&[], stream)?;
        let d = self.draft.as_ref().context("no drafter")?;
        let (n, k) = (round.num_seqs as usize, round.mtp_steps as usize);
        let (most, width) = (d.steps, k + 1);
        if n == 0 || n > d.seqs || k == 0 || k > most {
            bail!(
                "a round of {k} tokens for {n} sequences ({most} for {} at most)",
                d.seqs
            );
        }
        let (recorded, seqs) = self.round_size(graphs, round, bucket, most);
        let mut drafts = vec![d.mask; n * k];
        let slots: Vec<i32> = (0..seqs)
            .map(|s| round.mtp_seq_slots.get(s).copied().unwrap_or(0).max(0))
            .collect();
        ops_mem::memcpy_h2d_slice_async(at_mut(&d.slots, 0), &slots, stream)?;
        let mut last = round.last_accepted_tokens[..n].to_vec();
        last.resize(seqs, 0);
        ops_mem::memcpy_h2d_slice_async(at_mut(&d.ids, 0), &last, stream)?;
        let of_row: Vec<i32> = (0..seqs * width).map(|i| (i / width) as i32).collect();
        let dims = self.send_round(round, &drafts, (seqs, recorded), stream)?;
        let rows = at_mut(&self.step_io.d_token_to_seq, 0);
        ops_mem::memcpy_h2d_slice_async(rows, &of_row, stream)?;

        let d = self.draft.as_ref().context("no drafter")?;
        if recorded {
            graphs.launch(spec_graph_key(MTP_DRAFT_GRAPH_BASE, seqs, k, most), stream)?;
        } else {
            self.draft(ranks, d, dims, stream)?;
        }
        let words: Vec<i32> = ops_mem::read_device_vec(at(&d.ids, seqs * 4), 2 * seqs * k, stream)?;
        let (picked, sure) = words.split_at(seqs * k);
        for (s, drafts) in drafts.chunks_exact_mut(k).enumerate() {
            for (j, t) in drafts.iter_mut().enumerate() {
                *t = picked[j * seqs + s];
            }
        }
        let checked = if recorded && seqs == 1 {
            let sure: Vec<f32> = sure.iter().map(|&w| f32::from_bits(w as u32)).collect();
            self.narrow(graphs, &sure, most, stream)?
        } else {
            k
        };

        if self.lm_head.rank == 0 && std::env::var_os("ONECAT_HY4_DRAFTS").is_some() {
            let sure: Vec<f32> = sure.iter().map(|&w| f32::from_bits(w as u32)).collect();
            let line = format!(
                "base={:?} last={last:?} drafts={drafts:?} sure={sure:.3?} checked={checked}",
                round.base_kv_lens
            );
            eprintln!("HYDRAFT {line}");
        }
        // The check reads the same places; only the tokens are others, and the rows of the n-gram table.
        let mut tokens = vec![0; seqs * width];
        SpecRoundHelpers::build_verify_tokens(&last, &drafts, n, k, &mut tokens);
        let ids = at_mut(&self.step_io.d_token_ids, 0);
        ops_mem::memcpy_h2d_slice_async(ids, &tokens, stream)?;
        if let Some(ngram) = &mut self.ngram {
            // Those of the rows that the check reads.
            let read = if n == 1 { checked + 1 } else { width };
            let positions: Vec<i32> = (0..n * read)
                .map(|i| round.base_kv_lens[i / read] + (i % read) as i32)
                .collect();
            let starts: Vec<i32> = (0..=n).map(|s| (s * read) as i32).collect();
            let step = Tokens {
                ids: &tokens[..n * read],
                positions: &positions,
                slots: &round.verify_slot_mapping,
                starts: &starts,
                table: &round.block_table,
                stride: round.max_blocks_per_seq as usize,
            };
            ngram.prepare(&step, seqs * read, stream)?;
        }
        // No token is -1: what the target says at the last checked row is taken, and nothing after it.
        drafts[checked..k].fill(-1);
        if recorded {
            let key = spec_graph_key(MTP_VERIFY_GRAPH_BASE, seqs, checked, most);
            graphs.launch(key, stream)?;
        } else {
            self.pass(ranks.0, ranks.1, dims, None, stream)?;
        }
        if round.materialize_logits {
            return Ok((drafts, vec![0; n * width]));
        }
        let (head, rows) = (&self.lm_head, (n * width) as i32);
        let best = at_mut(&head.d_verify_tokens, 0);
        head.finish_greedy_argmax(ranks.1, rows, best, true, true, false, stream)?;
        let best = at(&head.d_verify_tokens, 0);
        Ok((drafts, ops_mem::read_device_vec(best, n * width, stream)?))
    }

    /// How many drafts of a single sequence the check reads, for as many as there is a graph for. Its
    /// inputs are the first rows of those that were sent for all.
    fn narrow(
        &self,
        graphs: &GraphCache,
        sure: &[f32],
        most: usize,
        stream: OnecatStream,
    ) -> Result<usize> {
        let there = |&k: &usize| graphs.has(spec_graph_key(MTP_VERIFY_GRAPH_BASE, 1, k, most));
        let widths: Vec<usize> = (1..=sure.len()).filter(there).collect();
        let checked = drafts_to_check(sure, &widths).unwrap_or(sure.len());
        if checked < sure.len() {
            let ends = at_mut(&self.step_io.d_query_start_loc, 0);
            ops_mem::memcpy_h2d_slice_async(ends, &[0, checked as i32 + 1], stream)?;
        }
        Ok(checked)
    }

    /// Sends a round's inputs. The drafter's pass and the check have the same but for the tokens.
    fn send_round(
        &mut self,
        round: &MtpRoundInput,
        drafts: &[i32],
        (seqs, recorded): (usize, bool),
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let (dummy, block, most) = (self.shape.dummy_block, self.shape.block, self.graph_most());
        let width = round.mtp_steps as usize + 1;
        let real = round.num_seqs as usize * width;
        let places: Vec<i32> = (0..real)
            .map(|i| round.base_kv_lens[i / width] + (i % width) as i32)
            .collect();
        let starts: Vec<i32> = (0..=round.num_seqs).map(|s| s * width as i32).collect();
        let step = Tokens {
            ids: &vec![0; real],
            positions: &places,
            slots: &round.verify_slot_mapping,
            starts: &starts,
            table: &round.block_table,
            stride: round.max_blocks_per_seq as usize,
        };
        self.turn(&step, None, &round.rope_pos_deltas, stream)?;
        // What pictures save is in the turns; the positions say where the caches have a token.
        let without;
        let round = if round.rope_pos_deltas.is_empty() {
            round
        } else {
            without = MtpRoundInput {
                rope_pos_deltas: Vec::new(),
                ..round.clone()
            };
            &without
        };
        let (stride, max_kv_len) = self.step_io.upload_mtp_verify_round(
            round, drafts, seqs, recorded, dummy, block, 0, most, stream,
        )?;
        let width = round.mtp_steps + 1;
        let rows = (width as usize, seqs * width as usize);
        self.windows.send_round(&self.caches, round, rows, stream)?;
        Ok(GraphCaptureDims {
            num_seqs: seqs as i32,
            num_tokens: seqs as i32 * width,
            max_q_len: width,
            max_kv_len,
            max_blocks_per_seq: stride as i32,
        })
    }

    pub(super) fn round_capture(
        &mut self,
        seqs: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let width = self.draft.as_ref().map_or(1, |d| d.capture_steps + 1);
        let (dummy, block, most) = (self.shape.dummy_block, self.shape.block, self.graph_most());
        self.windows.send_nobody(seqs * width, stream)?;
        self.step_io
            .prepare_verify_graph_capture(seqs, width, dummy, block, 0, most, stream)
    }

    pub(super) fn draft_recorded(
        &self,
        ranks: (&Session, Option<&Comm>),
        dims: GraphCaptureDims,
        stream: OnecatStream,
    ) -> Result<()> {
        self.draft(
            ranks,
            self.draft.as_ref().context("no drafter")?,
            dims,
            stream,
        )
    }

    /// The sizes of a recorded round's passes.
    pub(super) fn round_dims(&self, seqs: usize) -> GraphCaptureDims {
        let width = self.draft.as_ref().map_or(1, |d| d.capture_steps + 1);
        GraphCaptureDims {
            num_seqs: seqs as i32,
            num_tokens: (seqs * width) as i32,
            max_q_len: width as i32,
            max_kv_len: self.graph_most(),
            max_blocks_per_seq: self.step_io.max_blocks_per_seq_cap as i32,
        }
    }
}

/// Places for the state of requests. The engine starts a round of `(requests, steps)` only while one
/// place is free for each of its rows, beside those of the requests that run.
pub(super) fn state_places(requests: usize, round: Option<(usize, usize)>) -> usize {
    requests + round.map_or(0, |(seqs, steps)| 2 + seqs * (steps + 1))
}

#[cfg(test)]
mod tests {
    use super::state_places;

    #[test]
    fn a_round_of_every_request_finds_its_places_free() {
        assert_eq!(state_places(8, None), 8);
        for running in 1..=8 {
            let free = state_places(8, Some((8, 7))) - running;
            assert!(free >= running * 8, "{running} requests: {free} free");
        }
    }
}
