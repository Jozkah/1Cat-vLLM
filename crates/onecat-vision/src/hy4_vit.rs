// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Hy4.1-flash's picture encoder: 27 blocks in which every patch of a picture reads every other, a
//! learned table of places stretched to the picture, and a merger that makes one token of a square of
//! patches. The model reads one more token at the end of each line of the picture, always the same one.
//!
//! The sums between the blocks are FP32, the products FP16 with FP32 sums inside. Attention and the inner
//! layer are shared out over the ranks. The scratch is memory that the caller lends, in two pieces.

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc, OnecatMgvNormDesc,
    OnecatSplit4WayDesc, OnecatStream, OnecatVisionPatchifyDesc, OnecatVisionSdpaDesc, Session,
};
use onecat_weights::WeightArena;
use onecat_weights::pack_hy4_vision::{Hy4VisionMeta, parse_hy4_vision_meta};

use crate::preprocess::RgbImage;

pub const HY4_IMAGE_START_TOKEN_ID: i32 = 120_118;
pub const HY4_IMAGE_END_TOKEN_ID: i32 = 120_119;
pub const HY4_IMAGE_TOKEN_ID: i32 = 120_120;
/// The largest picture has 128 x 128 patches: the side of the table of places.
pub const HY4_MAX_PIXELS: usize = 2048 * 2048;
pub const HY4_MIN_PIXELS: usize = 64 * 64;

/// Rows of the inner layer and of the merger in one product.
const INNER_ROWS: usize = 4096;
const MERGE_ROWS: usize = 1024;

#[derive(Clone, Copy)]
struct Product {
    weight: DevicePtr,
    bias: DevicePtr,
    out: i32,
    into: i32,
}

struct Block {
    norm1: (DevicePtr, DevicePtr),
    qkv: Product,
    out: Product,
    norm2: (DevicePtr, DevicePtr),
    up: Product,
    down: Product,
}

pub struct Hy4VisionTower {
    pub meta: Hy4VisionMeta,
    rank: usize,
    patch: Product,
    places: DevicePtr,
    blocks: Vec<Block>,
    merge_norm: DevicePtr,
    merge: [Product; 2],
    /// The token at the end of a line.
    pub line_end: DevicePtr,
}

/// Where the parts of the first piece of scratch begin. What is only needed at the start or at the end of
/// a picture shares its place with what the blocks need. The second piece holds what a half block adds, and
/// at the end the merger's two inputs, the later one from `wide` on.
#[derive(Debug, PartialEq, Eq)]
struct Places {
    sums: usize,
    normed: usize,
    qkv: usize,
    q: usize,
    k: usize,
    v: usize,
    attn: usize,
    raw: usize,
    patches: usize,
    corners: usize,
    shares: usize,
    order: usize,
    ends: usize,
    total: usize,
    wide: usize,
    second: usize,
}

fn places(m: &Hy4VisionMeta, rows: usize) -> Places {
    let whole = |bytes: usize| bytes.next_multiple_of(256);
    let (h, own) = (m.hidden_size, m.hidden_size / m.tp_size);
    let pixels = 3 * m.patch_size * m.patch_size;
    let group = m.merge_size * m.merge_size;
    let sums = 0;
    // The picture's tokens come where the sums were.
    let normed = whole(rows * h * 4).max(whole(rows / group * m.text_hidden_size * 2));
    let wide = whole((rows / group).min(MERGE_ROWS) * h * group * 2);
    let qkv = normed + whole(rows * h * 2);
    let q = qkv + whole(rows * 3 * own * 2);
    let k = q + whole(rows * own * 2);
    let v = k + whole(rows * own * 2);
    let attn = v + whole(rows * own * 2);
    // Before the first block.
    let raw = qkv;
    let patches = raw + whole(rows * pixels);
    let corners = patches + whole(rows * pixels * 2);
    let shares = corners + whole(rows * 4 * 4);
    let of_start = shares + whole(rows * 4 * 4);
    // The inner layer takes the place of queries, keys and values.
    let of_inner = qkv + whole(rows.min(INNER_ROWS) * m.intermediate_size / m.tp_size * 2);
    let order = (attn + whole(rows * own * 2)).max(of_start).max(of_inner);
    let ends = order + whole(rows * 4);
    Places {
        sums,
        normed,
        qkv,
        q,
        k,
        v,
        attn,
        raw,
        patches,
        corners,
        shares,
        order,
        ends,
        total: ends + 256,
        wide,
        second: whole(rows * h * 4).max(2 * wide),
    }
}

/// The table's four rows around a place in the picture and the share of each, along one side: where the
/// `at`-th of `patches` lies on a table of `side`, stretched as `F.interpolate` does it when it is given the
/// factor `(patches + 0.1) / side`.
fn around(at: usize, patches: usize, side: usize) -> (usize, usize, f32) {
    let step = side as f64 / (patches as f64 + 0.1);
    let x = (((at as f64 + 0.5) * step - 0.5) as f32).max(0.0);
    let low = (x.floor() as usize).min(side - 1);
    (low, (low + 1).min(side - 1), x - low as f32)
}

fn corners(high: usize, wide: usize, side: usize) -> (Vec<i32>, Vec<f32>) {
    let (mut rows, mut shares) = (Vec::new(), Vec::new());
    for y in 0..high {
        let (y0, y1, fy) = around(y, high, side);
        for x in 0..wide {
            let (x0, x1, fx) = around(x, wide, side);
            for (r, c, share) in [
                (y0, x0, (1.0 - fy) * (1.0 - fx)),
                (y0, x1, (1.0 - fy) * fx),
                (y1, x0, fy * (1.0 - fx)),
                (y1, x1, fy * fx),
            ] {
                rows.push((r * side + c) as i32);
                shares.push(share);
            }
        }
    }
    (rows, shares)
}

/// The patches of every square, square after square.
fn squares(high: usize, wide: usize, merge: usize) -> Vec<i32> {
    let mut rows = Vec::with_capacity(high * wide);
    for y in (0..high).step_by(merge) {
        for x in (0..wide).step_by(merge) {
            for dy in 0..merge {
                rows.extend((0..merge).map(|dx| ((y + dy) * wide + x + dx) as i32));
            }
        }
    }
    rows
}

impl Hy4VisionTower {
    pub fn from_arena(
        arena: &WeightArena,
        rank: usize,
        tp: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let get = |name: &str| -> Result<DevicePtr> { Ok(DevicePtr::from_raw(arena.get(name)?.1)) };
        let (desc, meta) = arena.get("hyv.meta_json")?;
        let len = desc.shape.first().copied().unwrap_or(0) as usize;
        let bytes = ops_mem::read_device_vec::<u8>(DevicePtr::from_raw(meta), len, stream)?;
        let meta = parse_hy4_vision_meta(&bytes)?;
        if meta.tp_size != tp {
            bail!(
                "the picture encoder is packed for {} GPUs, not {tp}",
                meta.tp_size
            );
        }
        let product = |name: &str| -> Result<Product> {
            let (desc, weight) = arena.get(&format!("{name}.weight"))?;
            let [out, into] = desc.shape[..] else {
                bail!("'{name}.weight' is no matrix: {:?}", desc.shape);
            };
            Ok(Product {
                weight: DevicePtr::from_raw(weight),
                bias: get(&format!("{name}.bias"))?,
                out: out as i32,
                into: into as i32,
            })
        };
        let norm = |name: &str| -> Result<(DevicePtr, DevicePtr)> {
            Ok((
                get(&format!("{name}.weight"))?,
                get(&format!("{name}.bias"))?,
            ))
        };
        let blocks = (0..meta.num_layers)
            .map(|i| {
                let of = |part: &str| format!("hyv.layers.{i}.{part}");
                Ok(Block {
                    norm1: norm(&of("norm1"))?,
                    qkv: product(&of("qkv"))?,
                    out: product(&of("out"))?,
                    norm2: norm(&of("norm2"))?,
                    up: product(&of("up"))?,
                    down: product(&of("down"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            rank,
            patch: product("hyv.patch")?,
            places: get("hyv.places")?,
            blocks,
            merge_norm: get("hyv.merge.norm")?,
            merge: [product("hyv.merge.0")?, product("hyv.merge.2")?],
            line_end: get("hyv.line_end")?,
            meta,
        })
    }

    /// Bytes of the two pieces of scratch for the largest picture.
    pub fn scratch_bytes(&self) -> [usize; 2] {
        let at = places(&self.meta, self.meta.pos_side * self.meta.pos_side);
        [at.total, at.second]
    }

    /// Lines of tokens and tokens a line of a picture, without the one at the end of a line.
    pub fn grid(&self, img: &RgbImage) -> Result<(usize, usize)> {
        let cell = self.meta.patch_size * self.meta.merge_size;
        let side = self.meta.pos_side / self.meta.merge_size;
        let (high, wide) = (img.height / cell, img.width / cell);
        if !img.height.is_multiple_of(cell)
            || !img.width.is_multiple_of(cell)
            || high * wide == 0
            || high * wide > side * side
        {
            bail!(
                "a picture of {}x{} does not fit the encoder",
                img.width,
                img.height
            );
        }
        Ok((high, wide))
    }

    /// The tokens of a picture whose sides are whole squares, line after line, as FP16 rows of the text
    /// model's width at the start of the first piece of `scratch`.
    pub fn encode(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        scratch: [(DeviceMutPtr, usize); 2],
        img: &RgbImage,
        stream: OnecatStream,
    ) -> Result<(DevicePtr, usize)> {
        let m = &self.meta;
        let (lines, a_line) = self.grid(img)?;
        let (high, wide) = (lines * m.merge_size, a_line * m.merge_size);
        let (rows, side) = (high * wide, m.patch_size);
        let at = places(m, rows);
        let [(first, bytes), (second, more)] = scratch;
        if bytes < at.total || more < at.second {
            bail!(
                "a picture needs {} and {} bytes of scratch, there are {bytes} and {more}",
                at.total,
                at.second
            );
        }
        let write = |offset: usize| first.byte_add(offset);
        let read = |offset: usize| first.byte_add(offset).as_const();
        let added = |offset: usize| second.byte_add(offset);
        let comm = (m.tp_size > 1).then_some(comm).flatten();
        if m.tp_size > 1 && comm.is_none() {
            bail!("the picture encoder's ranks have no way to each other");
        }

        let mut pixels = Vec::with_capacity(rows * side * side * 3);
        for patch in 0..rows {
            let (y, x) = (patch / wide * side, patch % wide * side);
            for line in y..y + side {
                pixels.extend_from_slice(&img.data[(line * img.width + x) * 3..][..side * 3]);
            }
        }
        let (corners, shares) = corners(high, wide, m.pos_side);
        let order = squares(high, wide, m.merge_size);
        let n = rows as i32;
        ops_mem::memcpy_h2d_slice_async(write(at.raw), &pixels, stream)?;
        ops_mem::memcpy_h2d_slice_async(write(at.corners), &corners, stream)?;
        ops_mem::memcpy_h2d_slice_async(write(at.shares), &shares, stream)?;
        ops_mem::memcpy_h2d_slice_async(write(at.order), &order, stream)?;
        ops_mem::memcpy_h2d_slice_async(write(at.ends), &[0, n], stream)?;

        ops_vision::normalize_patchify_fp16(
            &OnecatVisionPatchifyDesc {
                src_rgb_u8: read(at.raw).as_typed_ptr::<u8>(),
                dst_fp16: write(at.patches).as_mut_ptr(),
                num_patches: n,
                patch_dim: (3 * side * side) as i32,
                mean_r: 0.5,
                mean_g: 0.5,
                mean_b: 0.5,
                std_r: 0.5,
                std_g: 0.5,
                std_b: 0.5,
                dst_channel_first: true,
            },
            stream,
        )?;
        let product = |p: &Product, from: DevicePtr, to: DeviceMutPtr, rows, fp32, bias| {
            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: from.as_ptr(),
                    b: p.weight.as_ptr(),
                    bias: if bias {
                        p.bias.as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    c: to.as_mut_ptr(),
                    m: rows,
                    n: p.out,
                    k: p.into,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: fp32,
                    accumulate_fp32: true,
                },
                stream,
            )
        };
        let (patches, sums) = (read(at.patches), write(at.sums));
        product(&self.patch, patches, sums, n, true, true)?;
        ops_vision::mgv_pos_embed_add(
            sums,
            self.places,
            read(at.corners),
            read(at.shares),
            n,
            m.hidden_size as i32,
            stream,
        )?;

        // Adds what a half block made to the sums, and gives their normed rows.
        let norm = |add: bool, weights: (DevicePtr, DevicePtr), centred: bool| {
            ops_vision::mgv_norm_f32(
                &OnecatMgvNormDesc {
                    x: sums.as_mut_ptr(),
                    delta: if add {
                        added(0).as_const().as_ptr()
                    } else {
                        std::ptr::null()
                    },
                    gamma: weights.0.as_ptr(),
                    beta: weights.1.as_ptr(),
                    out_f16: write(at.normed).as_mut_ptr(),
                    out_f32: std::ptr::null_mut(),
                    rows: n,
                    hidden: m.hidden_size as i32,
                    eps: m.norm_eps,
                    layer_norm: centred,
                    write_x: add,
                },
                stream,
            )
        };
        let join = || -> Result<()> {
            let Some(c) = comm else { return Ok(()) };
            let numbers = rows * m.hidden_size;
            let kind = OnecatDtype::ONECAT_DTYPE_FP32;
            ops_comm::all_reduce(c, added(0).as_const(), added(0), numbers, kind, stream)?;
            Ok(())
        };
        let own = (m.hidden_size / m.tp_size) as i32;
        let head_dim = m.hidden_size / m.num_heads;
        // A bias that every rank has is added once.
        let adds = self.rank == 0;
        for (i, b) in self.blocks.iter().enumerate() {
            norm(i > 0, b.norm1, true)?;
            product(&b.qkv, read(at.normed), write(at.qkv), n, false, true)?;
            ops_tensor::split_4way_fp16(
                &OnecatSplit4WayDesc {
                    src: read(at.qkv).as_ptr(),
                    out0: write(at.q).as_mut_ptr(),
                    out1: write(at.k).as_mut_ptr(),
                    out2: write(at.v).as_mut_ptr(),
                    out3: std::ptr::null_mut(),
                    num_tokens: n,
                    d0: own,
                    d1: own,
                    d2: own,
                    d3: 0,
                },
                stream,
            )?;
            ops_vision::varlen_sdpa(
                &OnecatVisionSdpaDesc {
                    q: read(at.q).as_ptr(),
                    k: read(at.k).as_ptr(),
                    v: read(at.v).as_ptr(),
                    cu_seqlens: read(at.ends).as_typed_ptr::<i32>(),
                    output: write(at.attn).as_mut_ptr(),
                    total_tokens: n,
                    num_images: 1,
                    num_heads: (m.num_heads / m.tp_size) as i32,
                    head_dim: head_dim as i32,
                    softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                },
                stream,
            )?;
            product(&b.out, read(at.attn), added(0), n, true, adds)?;
            join()?;
            norm(true, b.norm2, true)?;
            for from in (0..rows).step_by(INNER_ROWS) {
                let some = INNER_ROWS.min(rows - from);
                let inner = (write(at.qkv), read(at.qkv));
                let input = read(at.normed + from * m.hidden_size * 2);
                product(&b.up, input, inner.0, some as i32, false, true)?;
                let numbers = some as i64 * i64::from(b.up.out);
                ops_vision::mgv_gelu_erf_fp16(inner.1, inner.0, numbers, stream)?;
                let output = added(from * m.hidden_size * 4);
                product(&b.down, inner.1, output, some as i32, true, adds)?;
            }
            join()?;
        }

        norm(true, (self.merge_norm, DevicePtr::null()), false)?;
        let (tokens, group) = (lines * a_line, m.merge_size * m.merge_size);
        for from in (0..tokens).step_by(MERGE_ROWS) {
            let some = MERGE_ROWS.min(tokens - from);
            ops_vision::mgv_pixel_shuffle(
                read(at.normed),
                read(at.order + from * group * 4),
                added(0),
                some as i32,
                m.hidden_size as i32,
                group as i32,
                stream,
            )?;
            let [first, last] = &self.merge;
            let (squares, wide) = (added(0).as_const(), added(at.wide));
            product(first, squares, wide, some as i32, false, true)?;
            let numbers = some as i64 * i64::from(first.out);
            ops_vision::mgv_gelu_erf_fp16(wide.as_const(), wide, numbers, stream)?;
            let output = write(at.sums + from * m.text_hidden_size * 2);
            product(last, wide.as_const(), output, some as i32, false, true)?;
        }
        Ok((read(at.sums), tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> Hy4VisionMeta {
        Hy4VisionMeta {
            hidden_size: 1152,
            intermediate_size: 4304,
            num_layers: 27,
            num_heads: 16,
            patch_size: 16,
            merge_size: 2,
            pos_side: 128,
            norm_eps: 1e-5,
            text_hidden_size: 3072,
            tp_size: 4,
        }
    }

    #[test]
    fn what_lives_at_the_same_time_has_places_of_its_own() {
        let m = meta();
        for rows in [4, 1024, 16384] {
            let (p, own) = (places(&m, rows), rows * 288 * 2);
            let apart = |parts: &[(usize, usize)]| {
                for pair in parts.windows(2) {
                    assert!(pair[0].0 + pair[0].1 <= pair[1].0, "{rows}: {parts:?}");
                }
            };
            let sums = (p.sums, rows * 4608);
            let normed = (p.normed, rows * 2304);
            let qkv = (p.qkv, 3 * own);
            let end = (p.order, rows * 4);
            apart(&[sums, normed, qkv, (p.q, own), (p.k, own), (p.v, own)]);
            apart(&[(p.v, own), (p.attn, own), end, (p.ends, 8), (p.total, 0)]);
            let start = [(p.raw, rows * 768), (p.patches, rows * 1536)];
            apart(&[sums, start[0], start[1], (p.corners, rows * 16)]);
            apart(&[(p.corners, rows * 16), (p.shares, rows * 16), end]);
            let inner = (p.qkv, rows.min(INNER_ROWS) * 1076 * 2);
            apart(&[sums, normed, inner, end]);
            let some = (rows / 4).min(MERGE_ROWS) * 9216;
            let tokens = (p.sums, rows / 4 * 6144);
            apart(&[tokens, normed, end]);
            apart(&[(0, some), (p.wide, some), (p.second, 0)]);
            assert!(p.second >= rows * 4608);
        }
    }

    #[test]
    fn the_table_is_stretched_as_the_reference_does_it() {
        // `F.interpolate(torch.arange(8.).view(1, 1, 1, 8), scale_factor=(1, (w + 0.1) / 8), mode="bilinear")`
        // by its formula: the place of a patch is (x + 0.5) * 8 / (w + 0.1) - 0.5, not below 0.
        let at = |x: usize, w: usize| {
            let (low, high, share) = around(x, w, 8);
            low as f32 * (1.0 - share) + high as f32 * share
        };
        for w in [1, 3, 8, 12] {
            for x in 0..w {
                let want = ((x as f32 + 0.5) * 8.0 / (w as f32 + 0.1) - 0.5).clamp(0.0, 7.0);
                assert!((at(x, w) - want).abs() < 1e-5, "{x} of {w}");
            }
        }
        let (rows, shares) = corners(2, 3, 128);
        assert_eq!((rows.len(), shares.len()), (24, 24));
        assert!(
            shares
                .chunks(4)
                .all(|s| (s.iter().sum::<f32>() - 1.0).abs() < 1e-6)
        );
    }

    #[test]
    fn a_square_is_its_two_lines_after_each_other() {
        assert_eq!(squares(2, 4, 2), [0, 1, 4, 5, 2, 3, 6, 7]);
    }
}
