// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The rows of a two-part prompt pass (`two_part_prefill`): where the pass is cut, and which rank
//! finishes which of them.

use onecat_ops::{Comm, DeviceMutPtr, OnecatCommSandwichNormDesc, OnecatCommTransport};

use super::two_part_prefill::{TwoPartId, TwoPartSublayer};

/// Rows and outputs of a cuBLASLt tile on Volta, and how many of these tiles a V100 has room for.
const TILE: i32 = 128;
const WAVE_TILES: u32 = 160;

/// Where a pass of `rows` rows is cut in two: where its dense products of `(outputs, inputs)` numbers
/// take the fewest waves of tiles, and among such rows nearest to `middle`. A wave takes as long as
/// it has inputs, and some 264 more to begin and to end. Neither part gets less than a third of the
/// rows, since each has to cover the other one's exchange. Without matrices it is `middle`.
pub(super) fn cut_by_waves(rows: i32, middle: i32, matrices: &[(i32, i32)]) -> i32 {
    let tiles = |numbers: i32| numbers.unsigned_abs().div_ceil(TILE.unsigned_abs());
    let time = |rows: i32| -> u64 {
        let waves = |out: i32| (tiles(rows) * tiles(out)).div_ceil(WAVE_TILES);
        let time =
            |&(out, k): &(i32, i32)| u64::from(waves(out)) * u64::from(k.unsigned_abs() + 264);
        matrices.iter().map(time).sum()
    };
    (TILE..rows)
        .step_by(TILE as usize)
        .filter(|&cut| cut == middle || (3 * cut >= rows && 3 * (rows - cut) >= rows))
        .min_by_key(|&cut| (time(cut) + time(rows - cut), (cut - middle).abs()))
        .unwrap_or(middle)
}

/// The norms behind an exchange, for a rank that finishes only its own rows, and where the finished
/// residual of all rows goes (null: nowhere).
pub type OwnRowsNorm<'a> =
    &'a dyn Fn(usize, TwoPartSublayer, TwoPartId) -> (OnecatCommSandwichNormDesc, DeviceMutPtr);

/// Whether the exchange can finish rows of `hidden_size` numbers on the rank that sums them.
pub fn own_rows_serve(comm: &Comm, tp_size: usize, hidden_size: i32) -> bool {
    let copies = matches!(
        comm.transport(),
        OnecatCommTransport::ONECAT_COMM_TRANSPORT_NVLINK_MESH
            | OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P
    );
    copies && matches!(tp_size, 2 | 4) && hidden_size % 8 == 0 && hidden_size <= 8192
}

#[cfg(test)]
mod tests {
    use super::cut_by_waves;

    #[test]
    fn a_pass_is_cut_where_its_products_fill_whole_waves() {
        // Muse Glimmer 1.5 30B on four cards: q, gate, k and v; o; gate and up; down.
        let glimmer = [(2176, 6656), (6656, 1024), (9984, 6656), (6656, 4992)];
        assert_eq!(cut_by_waves(4096, 2048, &glimmer), 1792);
        assert_eq!(cut_by_waves(2048, 1024, &glimmer), 1024);
        assert_eq!(cut_by_waves(4096, 2048, &[]), 2048);
        for rows in [1025, 1500, 2867, 3072, 4000, 8192] {
            let cut = cut_by_waves(rows, rows / 256 * 128, &glimmer);
            assert!(
                cut % 128 == 0 && 3 * cut >= rows && 3 * (rows - cut) >= rows,
                "{rows}: {cut}"
            );
        }
    }
}
