// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Rounds in which every sequence has a number of drafts of its own: the model leaves out the drafts
//! that are not worth their rows. When a round is one of them, and how many drafts it counts.

use onecat_plan::DraftCut;

use super::ContinuousScheduler;
use crate::request::SamplingParams;

/// The rule for a round of `sequences`, of several that of the most sequences.
fn cut_for(cuts: &[DraftCut], sequences: usize) -> Option<&DraftCut> {
    let fits = |cut: &&DraftCut| usize::from(cut.sequences) <= sequences;
    cuts.iter().rev().find(fits)
}

/// Whether the draw at a verify row goes by that row alone and wants nothing but its word.
fn plain(p: &SamplingParams) -> bool {
    !p.has_penalties_or_bias() && !p.logprobs && p.top_logprobs == 0
}

/// How many of a sequence's drafts the round checked. The others are no word.
pub(super) fn checked_drafts(drafts: &[i32]) -> usize {
    drafts.iter().take_while(|&&draft| draft >= 0).count()
}

impl ContinuousScheduler {
    /// How many drafts the round of `rows` makes and the least chance at which it checks one, if its
    /// family has a rule and its requests allow it: penalties, biases, masks and log-probabilities want every
    /// row at its place.
    pub(super) fn draft_cut(&self, rows: &[usize], masked: bool) -> Option<(usize, f32)> {
        let cut = cut_for(self.draft_cuts, rows.len())?;
        let drafts = usize::from(cut.drafts);
        let is_plain = |&row: &usize| plain(&self.running[row].req.sampling);
        let fits = self.dynamic_spec_enabled() && drafts <= self.mtp_steps;
        (fits && !masked && rows.iter().all(is_plain)).then(|| (drafts, cut.least_chance()))
    }
}

#[cfg(test)]
mod tests {
    use onecat_kv::PagedKvPool;
    use onecat_plan::ModelFamily;

    use super::super::mtp_tests::{dummy_tokenizer, make_req};
    use super::super::{ScheduledMtpRound, ScheduledWork};
    use super::*;
    use crate::request::{SamplingParams, TokenOutput};

    type Listener = tokio::sync::mpsc::UnboundedReceiver<TokenOutput>;

    /// The first round of requests with a prompt of four tokens each, of a family with a rule. A
    /// request whose listener is gone counts as cancelled.
    fn first_round(
        requests: &[SamplingParams],
    ) -> (ContinuousScheduler, ScheduledMtpRound, Vec<Listener>) {
        let kv = PagedKvPool::new(256, 16, false);
        let mut sched = ContinuousScheduler::new(kv, 64, 16, 256, 512, false, 3, 16, vec![127])
            .with_model_family(ModelFamily::Mistral5)
            .with_spec_dynamic(true);
        let mut listeners = Vec::new();
        for (id, sampling) in (1..).zip(requests) {
            let (mut request, listener) = make_req(id, vec![1, 2, 3, 4], 64, None, 0);
            listeners.push(listener);
            request.sampling = SamplingParams {
                max_tokens: 64,
                ..sampling.clone()
            };
            sched.enqueue(request);
        }
        loop {
            match sched.schedule_next() {
                Some(ScheduledWork::Standard(step)) => {
                    let tokens = vec![10; step.seqs.len()];
                    sched.commit_step(&step, &tokens, &dummy_tokenizer());
                }
                Some(ScheduledWork::MtpRound(round)) => return (sched, round, listeners),
                _ => panic!("no round with drafts"),
            }
        }
    }

    #[test]
    fn a_round_leaves_drafts_out_unless_a_request_needs_all_logits() {
        let drawn = SamplingParams {
            temperature: 1.0,
            min_p: 0.005,
            top_k: -1,
            ..SamplingParams::default()
        };
        let greedy = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        let penalized = SamplingParams {
            repetition_penalty: 1.1,
            ..drawn.clone()
        };
        let least = |requests: Vec<SamplingParams>| {
            let round = first_round(&requests).1.round;
            (round.mtp_steps, round.least_chance)
        };
        let one_of_them = |other: &SamplingParams| {
            let mut all = vec![drawn.clone(); 8];
            all[3] = other.clone();
            all
        };
        assert_eq!(least(vec![drawn.clone(); 8]), (2, 0.45));
        assert_eq!(least(one_of_them(&greedy)), (2, 0.45));
        assert_eq!(least(vec![greedy.clone(); 12]), (2, 0.45));
        assert_eq!(least(one_of_them(&penalized)).1, 0.0);
        assert_eq!(least(vec![drawn.clone(); 7]).1, 0.0, "too few");
    }

    #[test]
    fn a_round_short_of_slots_leaves_the_last_drafts_without_one() {
        let requests = vec![SamplingParams::default(); 8];
        let (mut sched, round, _listeners) = first_round(&requests);
        let given = |round: &ScheduledMtpRound| -> Vec<usize> {
            let rows = round.round.out_state_slots.chunks_exact(3);
            rows.map(|row| row.iter().filter(|&&slot| slot >= 0).count())
                .collect()
        };
        assert_eq!(given(&round), [3; 8]);
        let tokens = dummy_tokenizer();
        let commit = |sched: &mut ContinuousScheduler, round: &ScheduledMtpRound| {
            sched.commit_mtp_round(round, &[-1; 16], &[20; 24], Some(8), &tokens);
        };
        commit(&mut sched, &round);
        // Two rows for each of the eight, and three more.
        let all = sched.free_gdn_slots.len();
        let held = sched.free_gdn_slots.split_off(19);
        let Some(ScheduledWork::MtpRound(round)) = sched.schedule_next() else {
            panic!("no round with drafts");
        };
        assert_eq!(
            (round.round.mtp_steps, given(&round)),
            (2, vec![3, 3, 3, 2, 2, 2, 2, 2])
        );
        assert!(sched.free_gdn_slots.is_empty());
        commit(&mut sched, &round);
        sched.free_gdn_slots.extend(held);
        assert_eq!(sched.free_gdn_slots.len(), all, "every slot is back");
    }

    #[test]
    fn a_round_counts_the_drafts_that_it_checked() {
        let requests = vec![SamplingParams::default(); 8];
        let (mut sched, round, _listeners) = first_round(&requests);
        // The first four had one draft checked, which was right, the others none.
        let (mut drafts, mut words) = (vec![-1; 16], vec![0; 24]);
        for s in 0..8 {
            words[3 * s] = 20;
            if s < 4 {
                drafts[2 * s] = 20;
                words[3 * s + 1] = 21;
            }
        }
        let tokens = dummy_tokenizer();
        let (stats, _) = sched.commit_mtp_round(&round, &drafts, &words, Some(8), &tokens);
        let drafts = (stats.mtp_draft_proposed, stats.mtp_draft_accepted);
        assert_eq!((drafts, stats.mtp_verified_tokens), ((4, 4), 12));
    }

    #[test]
    fn a_round_takes_the_rule_of_the_next_smaller_number_of_sequences() {
        let rule = |sequences, drafts| DraftCut {
            sequences,
            drafts,
            least: 450,
        };
        let cuts = [rule(8, 3), rule(24, 2)];
        let drafts = [1, 7, 8, 23, 24, 64].map(|n| cut_for(&cuts, n).map(|cut| cut.drafts));
        assert_eq!(drafts, [None, None, Some(3), Some(3), Some(2), Some(2)]);
        assert_eq!(cut_for(&[], 64), None);
        assert_eq!(rule(8, 3).least_chance(), 0.45);
    }

    #[test]
    fn drafts_that_were_left_out_are_not_counted() {
        assert_eq!(checked_drafts(&[5, 0, 7]), 3);
        assert_eq!(checked_drafts(&[5, -1, -1]), 1);
        assert_eq!(checked_drafts(&[-1, -1, -1]), 0);
    }
}
