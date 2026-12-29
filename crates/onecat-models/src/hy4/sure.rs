// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! How many of a round's drafts the check reads. A row costs time whether or not its token is taken in the
//! end, mostly for the experts that only this row needs, and the drafter knows how sure it is.

/// What a row adds to the time of a round, in parts of what the round takes without any: 0.85 of about
/// 12 ms on four V100-SXM2.
const ROW: f64 = 0.07;
/// The drafter is too sure of itself: over 1,900 drafts of code and prose those that it gave 0.98, 0.86 and
/// 0.75 were right in 0.87, 0.58 and 0.39 of the cases, which is about the cube of what it said.
const TOO_SURE: i32 = 3;

/// Of `widths` (numbers of drafts that a check may read) the one that brings the most tokens for its time.
/// `sure`: for every draft the chance that it is right if all before it are.
pub(super) fn drafts_to_check(sure: &[f32], widths: &[usize]) -> Option<usize> {
    let gain = |k: usize| {
        let (mut all, mut tokens) = (1.0, 1.0);
        for &s in &sure[..k] {
            all *= f64::from(s).clamp(0.0, 1.0).powi(TOO_SURE);
            tokens += all;
        }
        tokens / (1.0 + ROW * (k + 1) as f64)
    };
    widths
        .iter()
        .copied()
        .filter(|&k| k > 0 && k <= sure.len())
        .max_by(|&a, &b| gain(a).total_cmp(&gain(b)).then(a.cmp(&b)))
}

#[cfg(test)]
mod tests {
    use super::drafts_to_check;

    const WIDTHS: [usize; 6] = [7, 5, 4, 3, 2, 1];

    #[test]
    fn a_sure_drafter_gets_all_its_rows_and_an_unsure_one_few() {
        assert_eq!(drafts_to_check(&[0.99; 7], &WIDTHS), Some(7));
        assert_eq!(drafts_to_check(&[0.1; 7], &WIDTHS), Some(1));
        // Sure of three, lost at the fourth.
        let some = [0.95, 0.95, 0.95, 0.05, 0.95, 0.95, 0.95];
        assert_eq!(drafts_to_check(&some, &WIDTHS), Some(3));
    }

    #[test]
    fn only_widths_there_are_and_drafts_there_are_count() {
        assert_eq!(drafts_to_check(&[0.1; 7], &[7, 4]), Some(4));
        assert_eq!(drafts_to_check(&[0.95; 3], &WIDTHS), Some(3));
        assert_eq!(drafts_to_check(&[0.9; 3], &[7]), None);
        assert_eq!(drafts_to_check(&[f32::NAN; 2], &[2]), Some(2));
    }
}
