// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! FP16 weights to NVFP4 (E2M1 codes, an E4M3 scale for 16 weights) for a checkpoint that keeps a matrix
//! in 16 bits. The scale of a group is the one with the smallest squared error, not the one that just
//! holds the group's largest weight: on Hy4.1's attention outputs that lowers the error from 9.4% to 8.6%.

use anyhow::{Result, bail};

use crate::gguf_dequant::f16_to_f32;
use crate::pack_ops::{NVFP4_E2M1_LUT, f32_to_fp8_e4m3, fp8_e4m3_to_f32};
use crate::pack_qwen4_aux::packer_threads;

const GROUP: usize = 16;
/// The largest code's value, and that of the largest E4M3 scale.
const MOST: f32 = 6.0;
const MOST_SCALE: f32 = 448.0;
/// Scales below the one that holds the largest weight that are tried, and above it.
const SMALLER: u8 = 9;
const LARGER: u8 = 1;

pub(crate) struct Nvfp4 {
    /// `[rows, cols / 2]`, the first weight of a pair in the low half.
    pub(crate) codes: Vec<u8>,
    /// `[rows, cols / 16]`
    pub(crate) scales: Vec<u8>,
}

/// Nearest E2M1 code of `x >= 0`.
#[inline]
fn code(x: f32) -> u8 {
    let mut c = 0u8;
    for i in 0..7 {
        c += u8::from(x > 0.5 * (NVFP4_E2M1_LUT[i] + NVFP4_E2M1_LUT[i + 1]));
    }
    c
}

fn error(group: &[f32; GROUP], scale: f32) -> f32 {
    let inverse = 1.0 / scale;
    let mut sum = 0.0;
    for &w in group {
        let off = w - NVFP4_E2M1_LUT[code(w * inverse) as usize] * scale;
        sum += off * off;
    }
    sum
}

fn quantize_row(weights: &[f32], global: f32, codes: &mut [u8], scales: &mut [u8]) {
    for ((group, codes), scale) in weights
        .chunks_exact(GROUP)
        .zip(codes.chunks_exact_mut(GROUP / 2))
        .zip(scales)
    {
        let mut sizes = [0f32; GROUP];
        for (s, w) in sizes.iter_mut().zip(group) {
            *s = w.abs();
        }
        let largest = sizes.iter().copied().fold(0.0, f32::max);
        if largest == 0.0 {
            continue;
        }
        let holds = f32_to_fp8_e4m3(largest / MOST / global).max(1);
        let mut best = (f32::INFINITY, holds);
        for candidate in holds.saturating_sub(SMALLER).max(1)..=(holds + LARGER).min(0x7E) {
            let e = error(&sizes, fp8_e4m3_to_f32(candidate) * global);
            if e < best.0 {
                best = (e, candidate);
            }
        }
        *scale = best.1;
        let inverse = 1.0 / (fp8_e4m3_to_f32(best.1) * global);
        for (byte, pair) in codes.iter_mut().zip(group.chunks_exact(2)) {
            let of = |w: f32| code(w.abs() * inverse) | (u8::from(w < 0.0) << 3);
            *byte = of(pair[0]) | (of(pair[1]) << 4);
        }
    }
}

fn value(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

/// The scale that all groups of a matrix share, whose parts (one for each rank) are in little-endian
/// FP16. It leaves room above the largest weight, for a group may take a scale that more than holds it.
pub(crate) fn shared_scale(parts: &[Vec<u8>]) -> Result<f32> {
    let of = |part: &[u8]| {
        part.chunks_exact(2)
            .map(|b| value(b).abs())
            .fold(0.0, f32::max)
    };
    let largest = std::thread::scope(|scope| {
        let threads: Vec<_> = parts.iter().map(|p| scope.spawn(move || of(p))).collect();
        threads
            .into_iter()
            .map(|t| t.join().unwrap_or(f32::INFINITY))
            .fold(0.0, f32::max)
    });
    if !largest.is_finite() {
        bail!("cannot make NVFP4 of weights that are not finite");
    }
    Ok(if largest > 0.0 {
        largest / MOST / MOST_SCALE * 1.25
    } else {
        1.0
    })
}

/// Codes and scales of `[rows, cols]` weights in little-endian FP16.
pub(crate) fn quantize_nvfp4(fp16: &[u8], rows: usize, cols: usize, global: f32) -> Result<Nvfp4> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(GROUP) || fp16.len() != rows * cols * 2 {
        bail!(
            "cannot make NVFP4 of {} bytes for [{rows}, {cols}]",
            fp16.len()
        );
    }
    let share = rows.div_ceil(packer_threads().max(1));
    let mut codes = vec![0u8; rows * cols / 2];
    let mut scales = vec![0u8; rows * cols / GROUP];
    std::thread::scope(|scope| {
        for ((part, codes), scales) in fp16
            .chunks(share * cols * 2)
            .zip(codes.chunks_mut(share * cols / 2))
            .zip(scales.chunks_mut(share * cols / GROUP))
        {
            scope.spawn(move || {
                let mut row = vec![0f32; cols];
                for ((bytes, codes), scales) in part
                    .chunks_exact(cols * 2)
                    .zip(codes.chunks_exact_mut(cols / 2))
                    .zip(scales.chunks_exact_mut(cols / GROUP))
                {
                    for (w, b) in row.iter_mut().zip(bytes.chunks_exact(2)) {
                        *w = value(b);
                    }
                    quantize_row(&row, global, codes, scales);
                }
            });
        }
    });
    Ok(Nvfp4 { codes, scales })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_dequant::f32_to_f16;
    use crate::pack_ops::dequant_nvfp4_to_fp16;

    /// Sums of uniform numbers, so close to a bell curve, as weights are.
    fn weights(n: usize) -> Vec<f32> {
        let mut state = 7u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / 16_777_216.0 - 0.5
        };
        (0..n)
            .map(|_| 0.02 * (0..8).map(|_| next()).sum::<f32>())
            .collect()
    }

    fn bytes(w: &[f32]) -> Vec<u8> {
        w.iter()
            .flat_map(|&x| f32_to_f16(x).to_le_bytes())
            .collect()
    }

    fn there_and_back(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let raw = bytes(w);
        let global = shared_scale(std::slice::from_ref(&raw)).unwrap();
        let q = quantize_nvfp4(&raw, rows, cols, global).unwrap();
        let raw = dequant_nvfp4_to_fp16(&q.codes, &q.scales, rows, cols, global).unwrap();
        raw.chunks_exact(2).map(value).collect()
    }

    #[test]
    fn the_error_is_that_of_the_best_scale() {
        let (rows, cols) = (37, 256);
        let mut w = weights(rows * cols);
        w[3 * cols..3 * cols + 16].fill(0.0);
        let got = there_and_back(&w, rows, cols);
        let size: f32 = w.iter().map(|x| x * x).sum();
        let off: f32 = w.iter().zip(&got).map(|(a, b)| (a - b) * (a - b)).sum();
        let relative = (off / size).sqrt();
        assert!((0.05..0.09).contains(&relative), "{relative}");
        assert!(got[3 * cols..3 * cols + 16].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn signs_and_order_stay() {
        let w: Vec<f32> = (0..64)
            .map(|i| NVFP4_E2M1_LUT[i % 16] * 0.015_625)
            .collect();
        for (a, b) in w.iter().zip(&there_and_back(&w, 2, 32)) {
            assert!((a - b).abs() <= 0.07 * a.abs(), "{a} {b}");
        }
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        assert!(quantize_nvfp4(&[0; 96], 2, 24, 1.0).is_err());
        assert!(shared_scale(&[bytes(&[1.0, f32::INFINITY])]).is_err());
    }
}
