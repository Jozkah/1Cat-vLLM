// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk): a round in which every sequence has as many of its drafts
// checked as are worth their rows (pure safe Rust).

use anyhow::{Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use crate::{CheckedRows, GraphCaptureDims, MtpRoundInput};

use super::decode_rows::VERIFY_ROWS_MAX_TOKENS;
use super::types::{Mistral5ExecView, Mistral5Rank};

/// How sure the drafter was of its likeliest word, and of 1,000 drafts at each step, behind ones that
/// were taken, those that the model took at temperature 1 and at 0 (61,000 rows of the model's own
/// answers and agents' turns). The drafter's own chance alone says too much from 0.5 to 0.97.
const TAKEN: [(f32, [[u16; 3]; 2]); 11] = [
    (0.14, [[240, 180, 155], [140, 95, 95]]),
    (0.25, [[355, 280, 240], [225, 195, 185]]),
    (0.35, [[415, 340, 310], [320, 260, 280]]),
    (0.45, [[475, 395, 370], [395, 355, 340]]),
    (0.55, [[525, 445, 410], [490, 415, 395]]),
    (0.65, [[560, 480, 455], [570, 510, 460]]),
    (0.75, [[600, 525, 505], [640, 560, 535]]),
    (0.85, [[665, 605, 575], [720, 660, 625]]),
    (0.93, [[745, 700, 670], [800, 745, 705]]),
    (0.97, [[860, 815, 810], [900, 845, 840]]),
    (1.0, [[980, 960, 955], [985, 970, 960]]),
];

/// The share of drafts of `step` that are taken at `temperature` if the drafter was that `sure`.
fn taken(step: usize, sure: f32, temperature: f32) -> f32 {
    let warm = temperature.clamp(0.0, 1.0);
    let of = |place: usize| {
        let (at, [one, zero]) = &TAKEN[place];
        let share = |of: &[u16; 3]| f32::from(of[step.min(2)]) / 1000.0;
        (*at, warm * share(one) + (1.0 - warm) * share(zero))
    };
    let above = TAKEN.partition_point(|&(at, _)| at < sure);
    if above == 0 {
        return of(0).1;
    }
    let ((from, low), (to, high)) = (of(above - 1), of(above.min(TAKEN.len() - 1)));
    if to <= from {
        return high;
    }
    low + (high - low) * (sure - from) / (to - from)
}

/// Every sequence's last word and those of its drafts that are taken with a chance above the round's
/// least, by how `sure` the drafter was of its likeliest word, `[sequence][step]`, and that have a slot
/// for their state. What was drawn doesn't count: a choice that looks at the word itself would change
/// what the answers are drawn from.
pub(super) fn rows_worth_checking(sure: &[f32], k: usize, round: &MtpRoundInput) -> CheckedRows {
    CheckedRows::of_drafts(sure.chunks_exact(k.max(1)).enumerate().map(|(s, steps)| {
        let temperature = round.draft_sampling.get(s).map_or(0.0, |d| d.temperature);
        let mut chance = 1.0;
        let worth = steps.iter().enumerate().take_while(|&(step, &sure)| {
            chance *= taken(step, sure, temperature);
            chance > round.least_chance && round.out_state_slots[s * (k + 1) + step + 1] >= 0
        });
        worth.count()
    }))
}

/// What a round has on the host once its drafts are there.
pub(super) struct Drafted<'a> {
    pub(super) round: &'a MtpRoundInput,
    /// `[sequence][k]`.
    pub(super) drafts: &'a [i32],
    /// `[sequence][k + 1]`.
    pub(super) state_slots_out: &'a [i32],
    pub(super) k: usize,
    /// Sequences of the recorded passes around this one, unused places too.
    pub(super) places: usize,
    pub(super) max_kv_len: i32,
    pub(super) max_blocks_per_seq: i32,
}

/// What the target pass reads for each of the rows `checked`.
#[derive(Debug, PartialEq)]
struct Rows {
    tokens: Vec<i32>,
    positions: Vec<i32>,
    slots: Vec<i32>,
    states_out: Vec<i32>,
    owners: Vec<i32>,
    /// A sequence's length with its rows.
    lens: Vec<i32>,
    starts: Vec<i32>,
    /// Where the row `[sequence][k + 1]` of a full round is among the checked ones, less its own number;
    /// for one that was left out its sequence's last one.
    from: Vec<i32>,
}

impl Rows {
    fn of(checked: &CheckedRows, drafted: &Drafted<'_>) -> Self {
        let (round, k, k1) = (drafted.round, drafted.k, drafted.k + 1);
        let in_round = |s: usize| (0..checked.of(s).len()).map(move |j| (s, j));
        let rows: Vec<(usize, usize)> = (0..checked.sequences()).flat_map(in_round).collect();
        let each = |f: &dyn Fn(usize, usize) -> i32| rows.iter().map(|&(s, j)| f(s, j)).collect();
        Self {
            tokens: each(&|s, j| match j {
                0 => round.last_accepted_tokens[s],
                _ => drafted.drafts[s * k + j - 1],
            }),
            positions: each(&|s, j| round.base_kv_lens[s] + j as i32),
            slots: each(&|s, j| round.verify_slot_mapping[s * k1 + j]),
            states_out: each(&|s, j| drafted.state_slots_out[s * k1 + j]),
            owners: each(&|s, _| s as i32),
            lens: (0..checked.sequences())
                .map(|s| round.base_kv_lens[s] + checked.of(s).len() as i32)
                .collect(),
            starts: (0..checked.sequences())
                .map(|s| checked.of(s).start as i32)
                .chain([checked.rows() as i32])
                .collect(),
            from: (0..checked.sequences() * k1)
                .map(|row| {
                    let of = checked.of(row / k1);
                    (of.start + row % k1).min(of.end - 1) as i32 - row as i32
                })
                .collect(),
        }
    }
}

impl Mistral5Rank {
    /// The target pass over the rows `checked` alone, whose states it leaves one after another where
    /// a full round's are. The draft layer goes over every row later: it finds them at their places,
    /// and what the round put on the GPU as it was.
    pub(super) fn check_rows(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        checked: &CheckedRows,
        drafted: &Drafted<'_>,
        stream: OnecatStream,
    ) -> Result<()> {
        let (b, k, places) = (checked.sequences(), drafted.k, drafted.places);
        ensure!(
            b > 0 && b <= places && drafted.drafts.len() == b * k,
            "{b} sequences of {places} with {} drafts",
            drafted.drafts.len()
        );
        let rows = Rows::of(checked, drafted);
        let (io, mtp) = (&self.step_io, self.mtp_ref()?);
        let put = |to: &DeviceBuffer, numbers: &[i32]| {
            ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(to), numbers, stream)
        };
        put(&io.d_token_ids, &rows.tokens)?;
        put(&io.d_positions, &rows.positions)?;
        put(&io.d_slot_mapping, &rows.slots)?;
        put(&self.d_verify_out_gdn_slots, &rows.states_out)?;
        put(&io.d_token_to_seq, &rows.owners)?;
        put(&io.d_seq_lens, &rows.lens)?;
        put(&io.d_query_start_loc, &rows.starts)?;

        let longest = (0..b).map(|s| checked.of(s).len()).max().unwrap_or(1);
        let dims = GraphCaptureDims {
            num_seqs: b as i32,
            num_tokens: checked.rows() as i32,
            max_q_len: longest as i32,
            max_kv_len: drafted.max_kv_len,
            max_blocks_per_seq: drafted.max_blocks_per_seq,
        };
        let view = Mistral5ExecView {
            rows_max: VERIFY_ROWS_MAX_TOKENS,
            ..self.exec_view()
        };
        let states_out = Some(DevicePtr::from_buf(&self.d_verify_out_gdn_slots));
        view.forward_backbone(sess, comm, dims, states_out, None, None, stream)?;

        put(&self.scratch.d_update_tmp, &rows.from)?;
        ops_tensor::gather_rows_fp16(
            DevicePtr::from_buf(&self.scratch.d_hidden),
            DevicePtr::from_buf(&self.scratch.d_update_tmp),
            DeviceMutPtr::from_buf(&mtp.d_verify_hidden),
            rows.from.len() as i32,
            1,
            self.shared.ctx.hidden_size,
            stream,
        )?;
        let ctrl = self.mtp_ctrl_ptrs(places)?;
        ops_spec::mtp_prep_round(&self.prep_round_desc(mtp, &ctrl, places, k), stream)?;
        let every = CheckedRows::every(places, k + 1);
        let owners: Vec<i32> = every.owners().map(|s| s as i32).collect();
        put(&io.d_token_to_seq, &owners)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DraftSamplingSpec;

    fn round_of(sequences: usize, k: usize, least_chance: f32) -> MtpRoundInput {
        let rows = (sequences * (k + 1)) as i32;
        MtpRoundInput {
            num_seqs: sequences as i32,
            mtp_steps: k as i32,
            last_accepted_tokens: (7..).step_by(10).take(sequences).collect(),
            base_kv_lens: (100..).step_by(100).take(sequences).collect(),
            verify_slot_mapping: (1000..1000 + rows).collect(),
            block_table: Vec::new(),
            max_blocks_per_seq: 1,
            max_kv_len: 0,
            state_slots: vec![0; sequences],
            out_state_slots: (0..rows).collect(),
            mtp_seq_slots: vec![0; sequences],
            materialize_logits: true,
            rope_pos_deltas: Vec::new(),
            draft_sampling: Vec::new(),
            least_chance,
        }
    }

    #[test]
    fn a_draft_is_checked_while_its_chance_is_worth_a_row() {
        // Sure of all three; sure of one and at a loss behind it; at a loss from the start.
        let sure = [1.0, 1.0, 1.0, 1.0, 0.2, 1.0, 0.1, 1.0, 1.0];
        let drafts = |round: MtpRoundInput| {
            let rows = rows_worth_checking(&sure, 3, &round);
            [0, 1, 2].map(|s| rows.of(s).len() - 1)
        };
        let warm = |temperature| DraftSamplingSpec {
            temperature,
            ..DraftSamplingSpec::default()
        };
        let mut round = round_of(3, 3, 0.45);
        assert_eq!(drafts(round.clone()), [3, 1, 0]);
        round.draft_sampling = vec![warm(1.0), warm(0.7), warm(0.0)];
        assert_eq!(drafts(round.clone()), [3, 1, 0]);
        // The first sequence has no slot for its last draft's state.
        round.out_state_slots[3] = -1;
        assert_eq!(drafts(round), [2, 1, 0]);
        assert_eq!(drafts(round_of(3, 3, 0.0)), [3, 3, 3]);
        assert_eq!(drafts(round_of(3, 3, 1.0)), [0, 0, 0]);
    }

    #[test]
    fn a_surer_draft_is_taken_more_often() {
        for step in 0..4 {
            for temperature in [0.0, 0.5, 1.0, 2.0] {
                let share = |sure: i32| taken(step, sure as f32 / 100.0, temperature);
                let shares: Vec<f32> = (0..=100).map(share).collect();
                let which = format!("step {step} at {temperature}");
                assert!(shares.windows(2).all(|w| w[0] <= w[1]), "{which}");
                assert!(shares[0] > 0.09 && shares[100] > 0.95, "{which}");
            }
        }
        assert_eq!(taken(0, 0.25, 1.0), 0.355);
        assert_eq!(taken(0, 0.25, 0.0), 0.225);
        assert!((taken(1, 0.40, 1.0) - 0.3675).abs() < 1e-6);
    }

    #[test]
    fn the_checked_rows_read_what_a_full_round_has_at_their_places() {
        let round = round_of(3, 2, 0.4);
        let rows = Rows::of(
            &CheckedRows::of_drafts([2, 0, 1]),
            &Drafted {
                round: &round,
                drafts: &[8, 9, 18, 19, 28, 29],
                state_slots_out: &[10, 11, 12, 13, 14, 15, 16, 17, 18],
                k: 2,
                places: 4,
                max_kv_len: 303,
                max_blocks_per_seq: 1,
            },
        );
        let want = Rows {
            tokens: vec![7, 8, 9, 17, 27, 28],
            positions: vec![100, 101, 102, 200, 300, 301],
            slots: vec![1000, 1001, 1002, 1003, 1006, 1007],
            states_out: vec![10, 11, 12, 13, 16, 17],
            owners: vec![0, 0, 0, 1, 2, 2],
            lens: vec![103, 201, 302],
            starts: vec![0, 3, 4, 6],
            // Rows 0 to 2 are there; 3 to 5 are all row 3; 6 and 7 are 4 and 5, and so is 8.
            from: vec![0, 0, 0, 0, -1, -2, -2, -2, -3],
        };
        assert_eq!(rows, want);
    }
}
