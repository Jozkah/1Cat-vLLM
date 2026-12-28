// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! FP16 weights to INT8 with a scale for 128 weights of a row, in the order that the INT8-QPN8 kernels read
//! (what `onecat_int8_qpn8_quant_pack_fp16` writes on the device). On Hy4.1's attention outputs the error is
//! 0.7% of the weights' size.

use anyhow::{Result, bail};

use crate::gguf_dequant::{f16_to_f32, f32_to_f16};
use crate::pack_qwen4_aux::packer_threads;

/// Weights that share a scale, those of a tile's row that lie side by side, and rows of a tile.
const GROUP: usize = 128;
const RUN: usize = 16;
const TILE: usize = 32;

pub(crate) struct Int8 {
    /// `[rows / 32, cols / 16, 32, 16]`, 128 standing for zero.
    pub(crate) codes: Vec<u8>,
    /// `[cols / 128, rows]` in FP16: 128 steps.
    pub(crate) scales: Vec<u8>,
}

/// Where a row of a tile stands among the 32, and a weight among its 16.
fn lane(row: usize) -> usize {
    (row & 3) | (((row >> 3) & 3) << 2) | (((row >> 2) & 1) << 4)
}
fn place(col: usize) -> usize {
    (col & 8) + ((col & 7) >> 1) + ((col & 1) << 2)
}

/// `fp16`: `[rows, cols]` in little-endian FP16.
pub(crate) fn quantize_int8(fp16: &[u8], rows: usize, cols: usize) -> Result<Int8> {
    if rows == 0
        || cols == 0
        || !rows.is_multiple_of(TILE)
        || !cols.is_multiple_of(GROUP)
        || fp16.len() != rows * cols * 2
    {
        bail!(
            "cannot make INT8 of {} bytes for [{rows}, {cols}]",
            fp16.len()
        );
    }
    let (tile_bytes, groups) = (TILE * cols, cols / GROUP);
    let mut codes = vec![0u8; rows * cols];
    // By row first, since the threads share out the rows.
    let mut by_row = vec![0f32; rows * groups];
    let share = (rows / TILE).div_ceil(packer_threads().max(1));
    std::thread::scope(|scope| {
        for ((part, codes), scales) in fp16
            .chunks(share * tile_bytes * 2)
            .zip(codes.chunks_mut(share * tile_bytes))
            .zip(by_row.chunks_mut(share * TILE * groups))
        {
            scope.spawn(move || {
                for (r, (row, scales)) in part
                    .chunks_exact(cols * 2)
                    .zip(scales.chunks_exact_mut(groups))
                    .enumerate()
                {
                    let tile = &mut codes[r / TILE * tile_bytes..][..tile_bytes];
                    for (g, scale) in scales.iter_mut().enumerate() {
                        let mut w = [0f32; GROUP];
                        for (w, b) in w.iter_mut().zip(row[g * GROUP * 2..].chunks_exact(2)) {
                            *w = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                        }
                        let step = w.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
                        *scale = step * 128.0;
                        let inverse = if step > 0.0 { 1.0 / step } else { 0.0 };
                        for (c, w) in w.iter().enumerate() {
                            let q = (w * inverse).round_ties_even().clamp(-127.0, 127.0);
                            let run = (g * GROUP + c) / RUN;
                            let at = (run * TILE + lane(r % TILE)) * RUN + place(c % RUN);
                            tile[at] = (q as i32 + 128) as u8;
                        }
                    }
                }
            });
        }
    });
    if by_row.iter().any(|s| !s.is_finite()) {
        bail!("cannot make INT8 of weights that are not finite");
    }
    let scales = (0..groups)
        .flat_map(|g| (0..rows).map(move |r| (r, g)))
        .flat_map(|(r, g)| f32_to_f16(by_row[r * groups + g]).to_le_bytes())
        .collect();
    Ok(Int8 { codes, scales })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The weight that the kernels read for a row and a column.
    fn weight(q: &Int8, rows: usize, cols: usize, row: usize, col: usize) -> f32 {
        let at = ((row / TILE * (cols / RUN) + col / RUN) * TILE + lane(row % TILE)) * RUN;
        let s = (col / GROUP * rows + row) * 2;
        let scale = f16_to_f32(u16::from_le_bytes([q.scales[s], q.scales[s + 1]]));
        (f32::from(q.codes[at + place(col % RUN)]) - 128.0) / 128.0 * scale
    }

    #[test]
    fn every_weight_is_found_again_within_half_a_step() {
        let (rows, cols) = (96, 256);
        let of = |r: usize, c: usize| ((r * 131 + c * 37) % 509) as f32 * 1e-3 - 0.25;
        let raw: Vec<u8> = (0..rows * cols)
            .flat_map(|i| f32_to_f16(of(i / cols, i % cols)).to_le_bytes())
            .collect();
        let q = quantize_int8(&raw, rows, cols).unwrap();
        for r in 0..rows {
            for c in 0..cols {
                let (a, b) = (of(r, c), weight(&q, rows, cols, r, c));
                assert!(
                    (a - b).abs() < 0.26 / 127.0 * 0.6,
                    "row {r}, column {c}: {a} became {b}"
                );
            }
        }
    }

    #[test]
    fn places_are_each_taken_once() {
        let mut lanes: Vec<_> = (0..TILE).map(lane).collect();
        let mut places: Vec<_> = (0..RUN).map(place).collect();
        lanes.sort_unstable();
        places.sort_unstable();
        assert!(lanes.iter().copied().eq(0..TILE) && places.iter().copied().eq(0..RUN));
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        assert!(quantize_int8(&[0; 32 * 64 * 2], 32, 64).is_err());
        let infinite: Vec<u8> = f32_to_f16(f32::INFINITY).to_le_bytes().repeat(32 * 128);
        assert!(quantize_int8(&infinite, 32, 128).is_err());
    }
}
