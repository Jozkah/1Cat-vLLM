// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer 1.5 vision tower on SM70: 50 pre-norm blocks (window attention inside 32x32-patch
// windows, full attention every fourth block), bilinear learned position embedding, 2D RoPE,
// 2x2 pixel shuffle, GELU adapter, projection into the text model and a weightless RMSNorm.
//
// Numerics: the residual stream reaches |x| ~ 2e5 after the last block, past FP16, so it is FP32
// (`onecat_mgv_norm_f32`), and the two row-parallel GEMMs that feed it (attention proj, fc2) write
// FP32 and are all-reduced in FP32. q/k/v, fc1 and the adapter stay FP16 (largest value seen in
// an FP32 reference: 7.6e3 at fc1 of the last block). GEMMs accumulate in FP32.
//
// The patches of one picture are put in window order once, on the host: every block then works
// on contiguous windows, the full-attention blocks see the whole picture as one sequence, and the
// pixel shuffle reads the rows back through a source list, so nothing is permuted on the GPU.

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc,
    OnecatMgvNormDesc, OnecatSplit4WayDesc, OnecatStream, OnecatVisionPatchifyDesc,
    OnecatVisionRope2dDesc, OnecatVisionSdpaDesc, Session,
};
use onecat_weights::WeightArena;
use onecat_weights::pack_muse_glimmer_vision::{
    MuseGlimmerVisionMeta, parse_muse_glimmer_vision_meta,
};
use tracing::info;

use crate::preprocess::RgbImage;

/// `<|patch|>`: one per merged vision token.
pub const MUSE_GLIMMER_IMAGE_TOKEN_ID: i32 = 200_092;
/// `<|image_start|>` / `<|image_end|>` around the patch tokens of one picture.
pub const MUSE_GLIMMER_IMAGE_START_TOKEN_ID: i32 = 200_080;
pub const MUSE_GLIMMER_IMAGE_END_TOKEN_ID: i32 = 200_081;
/// The HF processor's default cap on merged tokens per picture.
pub const MUSE_GLIMMER_MAX_IMAGE_TOKENS: usize = 4096;
pub const MUSE_GLIMMER_PATCH_SIZE: usize = 14;
pub const MUSE_GLIMMER_MERGE_SIZE: usize = 2;
/// The cap on merged tokens per picture: `ONECAT_GLIMMER_MAX_IMAGE_TOKENS`, else the HF default.
/// Read by the server (prompt expansion) and the model (scratch sizing) alike.
pub fn muse_glimmer_max_image_tokens() -> usize {
    std::env::var("ONECAT_GLIMMER_MAX_IMAGE_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v >= 16)
        .map_or(MUSE_GLIMMER_MAX_IMAGE_TOKENS, |v| {
            v.min(4 * MUSE_GLIMMER_MAX_IMAGE_TOKENS)
        })
}

/// Rows of the MLP and the adapter run per GEMM; bounds their scratch.
const MLP_CHUNK_ROWS: usize = 4096;
const ADAPTER_CHUNK_ROWS: usize = 1024;

/// HF `smart_resize`: the grid of `cell = patch * merge` pixel cells closest to the picture's
/// aspect ratio with at most `max_tokens` cells. Returns `(cells_h, cells_w)`.
pub fn plan_muse_glimmer_grid(
    height: usize,
    width: usize,
    cell: usize,
    max_tokens: usize,
) -> (usize, usize) {
    let (h, w) = (height as f64, width as f64);
    let mut ih = h / cell as f64;
    let mut iw = w / cell as f64;
    let ratio = if ih > 0.0 { iw / ih } else { 1.0 };
    if ih * iw > max_tokens as f64 {
        ih = (max_tokens as f64 / ratio).sqrt();
        iw = ih * ratio;
    }
    let mut best: Option<(usize, usize)> = None;
    let target = h / w;
    for ph in [ih.floor() as usize, ih.ceil() as usize] {
        for pw in [iw.floor() as usize, iw.ceil() as usize] {
            if ph < 1 || pw < 1 || ph * pw > max_tokens {
                continue;
            }
            let better = match best {
                None => true,
                Some((bh, bw)) => {
                    ((ph as f64 / pw as f64) - target).abs()
                        < ((bh as f64 / bw as f64) - target).abs()
                }
            };
            if better {
                best = Some((ph, pw));
            }
        }
    }
    best.unwrap_or(((ih.round() as usize).max(1), (iw.round() as usize).max(1)))
}

/// Resizes a picture to its grid the way the model's processor does (`PIL.Image.LANCZOS`, exactly).
pub fn resize_muse_glimmer(
    img: &crate::RgbImage,
    target_h: usize,
    target_w: usize,
) -> Result<crate::RgbImage> {
    if target_h == 0 || target_w == 0 {
        bail!("resize_muse_glimmer: target dims must be positive");
    }
    if img.height == target_h && img.width == target_w {
        return Ok(img.clone());
    }
    let out =
        crate::pil_resample::pil_lanczos_rgb(&img.data, img.width, img.height, target_w, target_h);
    crate::RgbImage::new(target_w, target_h, out)
}

/// Host-side layout of one picture: patches in window order and everything that follows from it.
struct PictureLayout {
    /// Raster patch index of each row, in window order.
    order: Vec<usize>,
    /// Window boundaries over the rows (prefix sums).
    cu_window: Vec<i32>,
    /// `[rows, half_head_dim]` RoPE angles' cos / sin.
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// Bilinear position-embedding corners and weights per row.
    pos_idx: Vec<i32>,
    pos_w: Vec<f32>,
    /// Source row (window order) for each `(merged token, k)` of the pixel shuffle.
    shuffle_src: Vec<i32>,
}

fn layout_picture(gh: usize, gw: usize, m: &MuseGlimmerVisionMeta) -> PictureLayout {
    let win = m.pos_side; // window = pos_side * patch pixels = pos_side patches
    let n = gh * gw;
    let nwh = gh / win + 1;
    let nww = gw / win + 1;
    let mut order = Vec::with_capacity(n);
    let mut cu_window = vec![0i32];
    for wh in 0..nwh {
        for ww in 0..nww {
            let before = order.len();
            for r in wh * win..((wh + 1) * win).min(gh) {
                for c in ww * win..((ww + 1) * win).min(gw) {
                    order.push(r * gw + c);
                }
            }
            if order.len() > before {
                cu_window.push(order.len() as i32);
            }
        }
    }
    let mut row_of = vec![0usize; n];
    for (row, &p) in order.iter().enumerate() {
        row_of[p] = row;
    }

    let half = m.head_dim / 2;
    let quarter = half / 2;
    let inv: Vec<f64> = (0..quarter)
        .map(|j| 1.0 / m.rope_theta.powf((2 * j) as f64 / half as f64))
        .collect();
    let side = m.pos_side as f64;
    let mut cos = Vec::with_capacity(n * half);
    let mut sin = Vec::with_capacity(n * half);
    let mut pos_idx = Vec::with_capacity(n * 4);
    let mut pos_w = Vec::with_capacity(n * 4);
    for &p in &order {
        let (r, c) = (p / gw, p % gw);
        // RoPE: first quarter by column (w), second by row (h); positions start at 1.
        for j in 0..half {
            let a = if j < quarter {
                (c + 1) as f64 * inv[j]
            } else {
                (r + 1) as f64 * inv[j - quarter]
            } as f32;
            cos.push(a.cos());
            sin.push(a.sin());
        }
        // grid_sample(align_corners=False, padding zeros) over the pos_side x pos_side table.
        let hg = ((r as f32 + 0.5) * (side as f32 / gh as f32)) - 0.5;
        let wg = ((c as f32 + 0.5) * (side as f32 / gw as f32)) - 0.5;
        let (hf, wf) = (hg.floor(), wg.floor());
        let (fh, fw) = (hg - hf, wg - wf);
        let s = m.pos_side as i64;
        let valid = |x: i64| x >= 0 && x < s;
        let clamp = |x: i64| x.clamp(0, s - 1);
        let (h0, w0) = (hf as i64, wf as i64);
        for (dh, dw, wt) in [
            (0i64, 0i64, (1.0 - fh) * (1.0 - fw)),
            (0, 1, (1.0 - fh) * fw),
            (1, 0, fh * (1.0 - fw)),
            (1, 1, fh * fw),
        ] {
            let (hh, ww) = (h0 + dh, w0 + dw);
            pos_idx.push((clamp(hh) * s + clamp(ww)) as i32);
            pos_w.push(if valid(hh) && valid(ww) { wt } else { 0.0 });
        }
    }

    let ms = m.merge_size;
    let mut shuffle_src = Vec::with_capacity(n);
    for bi in 0..gh / ms {
        for bj in 0..gw / ms {
            for di in 0..ms {
                for dj in 0..ms {
                    shuffle_src.push(row_of[(bi * ms + di) * gw + bj * ms + dj] as i32);
                }
            }
        }
    }
    PictureLayout {
        order,
        cu_window,
        cos,
        sin,
        pos_idx,
        pos_w,
        shuffle_src,
    }
}

#[derive(Clone, Copy)]
struct Lin {
    w: DevicePtr,
    b: Option<DevicePtr>,
    n: i32,
    k: i32,
}

impl Lin {
    fn gemm(
        &self,
        sess: &Session,
        a: DevicePtr,
        c: DeviceMutPtr,
        m: i32,
        out_fp32: bool,
        bias: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_linear::gemm_fp16(
            sess,
            &OnecatGemmFp16Desc {
                a: a.as_ptr(),
                b: self.w.as_ptr(),
                bias: if bias {
                    DevicePtr::from_opt(self.b).as_ptr()
                } else {
                    std::ptr::null()
                },
                c: c.as_mut_ptr(),
                m,
                n: self.n,
                k: self.k,
                alpha: 1.0,
                beta: 0.0,
                out_fp32,
                accumulate_fp32: true,
            },
            stream,
        )
    }
}

struct Block {
    norm1: (DevicePtr, DevicePtr),
    norm2: (DevicePtr, DevicePtr),
    qkv: Lin,
    proj: Lin,
    fc1: Lin,
    fc2: Lin,
    window: bool,
}

/// Scratch for one picture, grown on demand.
#[derive(Default)]
pub struct MuseGlimmerVisionWorkspace {
    cap_rows: usize,
    cap_merged: usize,
    cap_windows: usize,
    bufs: Vec<(&'static str, DeviceBuffer)>,
}

impl MuseGlimmerVisionWorkspace {
    fn get(&self, name: &str) -> Result<&DeviceBuffer> {
        self.bufs
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, b)| b)
            .ok_or_else(|| anyhow::anyhow!("Muse-Glimmer vision workspace '{name}' missing"))
    }

    fn set(&mut self, name: &'static str, b: DeviceBuffer) {
        self.bufs.retain(|(n, _)| *n != name);
        self.bufs.push((name, b));
    }

    /// Bytes the workspace needs for a picture of `rows` patches (largest buffers only).
    pub fn bytes_for(tower: &MuseGlimmerVisionTower, rows: usize) -> usize {
        let m = &tower.meta;
        let (h, lh, li) = (m.hidden_size, tower.local_hidden, tower.local_inter);
        let merged = rows / (m.merge_size * m.merge_size);
        let pd = 3 * m.patch_size * m.patch_size;
        let mc = merged.min(ADAPTER_CHUNK_ROWS);
        rows * (pd * 3 + h * 4 * 2 + h * 2 + 3 * lh * 2 + 4 * lh * 2 + (m.head_dim / 2) * 8 + 32)
            + rows.min(MLP_CHUNK_ROWS) * li * 2
            + mc * (m.out_hidden_size * 2 + m.projector_hidden_size * 4 + m.text_hidden_size * 4)
            + merged * m.text_hidden_size * 2
    }

    fn ensure(
        &mut self,
        sess: &Session,
        t: &MuseGlimmerVisionTower,
        rows: usize,
        merged: usize,
        windows: usize,
    ) -> Result<()> {
        let m = &t.meta;
        let (h, lh, li) = (m.hidden_size, t.local_hidden, t.local_inter);
        let pd = 3 * m.patch_size * m.patch_size;
        if rows > self.cap_rows {
            let r = rows;
            self.set("raw", sess.alloc_buffer(r * pd)?);
            self.set("patch", sess.alloc_buffer(r * pd * 2)?);
            self.set("res", sess.alloc_buffer(r * h * 4)?);
            self.set("delta", sess.alloc_buffer(r * h * 4)?);
            self.set("normed", sess.alloc_buffer(r * h * 2)?);
            self.set("qkv", sess.alloc_buffer(r * 3 * lh * 2)?);
            self.set("q", sess.alloc_buffer(r * lh * 2)?);
            self.set("k", sess.alloc_buffer(r * lh * 2)?);
            self.set("v", sess.alloc_buffer(r * lh * 2)?);
            self.set("attn", sess.alloc_buffer(r * lh * 2)?);
            self.set("f1", sess.alloc_buffer(r.min(MLP_CHUNK_ROWS) * li * 2)?);
            self.set("cos", sess.alloc_buffer(r * (m.head_dim / 2) * 4)?);
            self.set("sin", sess.alloc_buffer(r * (m.head_dim / 2) * 4)?);
            self.set("pidx", sess.alloc_buffer(r * 16)?);
            self.set("pw", sess.alloc_buffer(r * 16)?);
            self.set("src", sess.alloc_buffer(r * 4)?);
            self.cap_rows = r;
        }
        if merged > self.cap_merged {
            let mc = merged.min(ADAPTER_CHUNK_ROWS);
            self.set("merged", sess.alloc_buffer(mc * m.out_hidden_size * 2)?);
            self.set("a1", sess.alloc_buffer(mc * m.projector_hidden_size * 2)?);
            self.set("a2", sess.alloc_buffer(mc * m.projector_hidden_size * 2)?);
            self.set("proj", sess.alloc_buffer(mc * m.text_hidden_size * 4)?);
            self.set("out", sess.alloc_buffer(merged * m.text_hidden_size * 2)?);
            self.cap_merged = merged;
        }
        if windows + 1 > self.cap_windows {
            self.set("cuw", sess.alloc_buffer((windows + 1) * 4)?);
            self.set("cuf", sess.alloc_buffer(8)?);
            self.cap_windows = windows + 1;
        }
        Ok(())
    }
}

/// TP-sharded Muse-Glimmer vision tower loaded from the vision sidecar arena.
pub struct MuseGlimmerVisionTower {
    pub meta: MuseGlimmerVisionMeta,
    pub local_hidden: usize,
    pub local_inter: usize,
    pub rank: usize,
    patch_embed: Lin,
    pos_table: DevicePtr,
    ln_pre: (DevicePtr, DevicePtr),
    ln_post: (DevicePtr, DevicePtr),
    blocks: Vec<Block>,
    adapter_fc1: Lin,
    adapter_fc2: Lin,
    projection: Lin,
}

fn ptr(arena: &WeightArena, name: &str) -> Result<DevicePtr> {
    Ok(DevicePtr::from_raw(arena.get(name)?.1))
}

fn lin(arena: &WeightArena, name: &str, bias: Option<&str>) -> Result<Lin> {
    let (meta, p) = arena.get(name)?;
    if meta.shape.len() != 2 {
        bail!(
            "Muse-Glimmer vision tensor '{name}' expected 2D, got {:?}",
            meta.shape
        );
    }
    Ok(Lin {
        w: DevicePtr::from_raw(p),
        b: bias.map(|b| ptr(arena, b)).transpose()?,
        n: meta.shape[0] as i32,
        k: meta.shape[1] as i32,
    })
}

impl MuseGlimmerVisionTower {
    pub fn from_arena(
        arena: &WeightArena,
        rank: usize,
        tp: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let (desc, mp) = arena.get("mgv.meta_json")?;
        let len = desc.shape.first().copied().unwrap_or(0) as usize;
        let bytes = ops_mem::read_device_vec::<u8>(DevicePtr::from_raw(mp), len, stream)?;
        let meta = parse_muse_glimmer_vision_meta(&bytes)?;
        if meta.tp_size != tp {
            bail!(
                "vision sidecar packed for tp {}, running tp {tp}",
                meta.tp_size
            );
        }
        let mut blocks = Vec::with_capacity(meta.num_layers);
        for (i, &window) in meta.layer_is_window.iter().enumerate() {
            let p = format!("mgv.layers.{i}");
            blocks.push(Block {
                norm1: (
                    ptr(arena, &format!("{p}.norm1.weight"))?,
                    ptr(arena, &format!("{p}.norm1.bias"))?,
                ),
                norm2: (
                    ptr(arena, &format!("{p}.norm2.weight"))?,
                    ptr(arena, &format!("{p}.norm2.bias"))?,
                ),
                qkv: lin(
                    arena,
                    &format!("{p}.qkv.weight"),
                    Some(&format!("{p}.qkv.bias")),
                )?,
                proj: lin(
                    arena,
                    &format!("{p}.proj.weight"),
                    Some(&format!("{p}.proj.bias")),
                )?,
                fc1: lin(
                    arena,
                    &format!("{p}.fc1.weight"),
                    Some(&format!("{p}.fc1.bias")),
                )?,
                fc2: lin(
                    arena,
                    &format!("{p}.fc2.weight"),
                    Some(&format!("{p}.fc2.bias")),
                )?,
                window,
            });
        }
        let local_hidden = meta.hidden_size / tp;
        let local_inter = meta.intermediate_size / tp;
        if blocks
            .first()
            .is_some_and(|b| b.proj.k as usize != local_hidden || b.fc2.k as usize != local_inter)
        {
            bail!("vision sidecar shard widths do not match tp {tp}");
        }
        let t = Self {
            local_hidden,
            local_inter,
            rank,
            patch_embed: lin(arena, "mgv.patch_embed.weight", None)?,
            pos_table: ptr(arena, "mgv.pos_table")?,
            ln_pre: (
                ptr(arena, "mgv.ln_pre.weight")?,
                ptr(arena, "mgv.ln_pre.bias")?,
            ),
            ln_post: (
                ptr(arena, "mgv.ln_post.weight")?,
                ptr(arena, "mgv.ln_post.bias")?,
            ),
            blocks,
            adapter_fc1: lin(arena, "mgv.adapter.fc1.weight", None)?,
            adapter_fc2: lin(arena, "mgv.adapter.fc2.weight", None)?,
            projection: lin(arena, "mgv.projection.weight", None)?,
            meta,
        };
        if rank == 0 {
            info!(
                layers = t.meta.num_layers,
                hidden = t.meta.hidden_size,
                heads = t.meta.num_heads,
                tp,
                arena_gib = arena.arena_bytes() as f64 / (1u64 << 30) as f64,
                "Muse-Glimmer vision tower loaded (fp16 weights, fp32 residual)"
            );
        }
        Ok(t)
    }

    #[allow(clippy::too_many_arguments)]
    fn norm(
        &self,
        x: &DeviceBuffer,
        delta: Option<&DeviceBuffer>,
        gb: Option<(DevicePtr, DevicePtr)>,
        out_f16: Option<&DeviceBuffer>,
        out_f32: Option<&DeviceBuffer>,
        rows: i32,
        hidden: i32,
        eps: f32,
        layer_norm: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_vision::mgv_norm_f32(
            &OnecatMgvNormDesc {
                x: x.as_mut_ptr(),
                delta: delta.map_or(std::ptr::null(), |d| d.as_ptr()),
                gamma: gb.map_or(std::ptr::null(), |g| g.0.as_ptr()),
                beta: gb.map_or(std::ptr::null(), |g| g.1.as_ptr()),
                out_f16: out_f16.map_or(std::ptr::null_mut(), |o| o.as_mut_ptr()),
                out_f32: out_f32.map_or(std::ptr::null_mut(), |o| o.as_mut_ptr()),
                rows,
                hidden,
                eps,
                layer_norm,
                write_x: delta.is_some(),
            },
            stream,
        )
    }

    /// Encodes one picture already resized to `gh * patch` x `gw * patch` pixels; returns the
    /// `[merged, text_hidden]` FP16 embeddings in merged raster order (the prompt's patch order).
    pub fn encode(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        ws: &mut MuseGlimmerVisionWorkspace,
        img: &RgbImage,
        stream: OnecatStream,
    ) -> Result<(DevicePtr, usize)> {
        let m = &self.meta;
        let ps = m.patch_size;
        let cell = ps * m.merge_size;
        if img.height % cell != 0 || img.width % cell != 0 {
            bail!(
                "Muse-Glimmer picture {}x{} is not a multiple of {cell}",
                img.height,
                img.width
            );
        }
        let (gh, gw) = (img.height / ps, img.width / ps);
        let n = gh * gw;
        let group = m.merge_size * m.merge_size;
        let merged = n / group;
        let lay = layout_picture(gh, gw, m);
        let windows = lay.cu_window.len() - 1;
        ws.ensure(sess, self, n, merged, windows)?;

        let pd = 3 * ps * ps;
        let mut raw = Vec::with_capacity(n * pd);
        for &p in &lay.order {
            let (y0, x0) = ((p / gw) * ps, (p % gw) * ps);
            for dy in 0..ps {
                let off = ((y0 + dy) * img.width + x0) * 3;
                raw.extend_from_slice(&img.data[off..off + ps * 3]);
            }
        }
        let (h, lh) = (m.hidden_size as i32, self.local_hidden as i32);
        let ni = n as i32;
        let (raw_b, patch, res, delta, normed) = (
            ws.get("raw")?,
            ws.get("patch")?,
            ws.get("res")?,
            ws.get("delta")?,
            ws.get("normed")?,
        );
        let (qkv, q, k, v, attn, f1) = (
            ws.get("qkv")?,
            ws.get("q")?,
            ws.get("k")?,
            ws.get("v")?,
            ws.get("attn")?,
            ws.get("f1")?,
        );
        let (cos, sin, pidx, pw, src, cuw, cuf) = (
            ws.get("cos")?,
            ws.get("sin")?,
            ws.get("pidx")?,
            ws.get("pw")?,
            ws.get("src")?,
            ws.get("cuw")?,
            ws.get("cuf")?,
        );
        raw_b.copy_from_host_slice(&raw, stream)?;
        cos.copy_from_host_slice(&lay.cos, stream)?;
        sin.copy_from_host_slice(&lay.sin, stream)?;
        pidx.copy_from_host_slice(&lay.pos_idx, stream)?;
        pw.copy_from_host_slice(&lay.pos_w, stream)?;
        src.copy_from_host_slice(&lay.shuffle_src, stream)?;
        cuw.copy_from_host_slice(&lay.cu_window, stream)?;
        cuf.copy_from_host_slice(&[0i32, ni], stream)?;

        // Patches -> FP32 rows -> + position -> ln_pre (in place).
        ops_vision::normalize_patchify_fp16(
            &OnecatVisionPatchifyDesc {
                src_rgb_u8: raw_b.as_ptr() as *const u8,
                dst_fp16: patch.as_mut_ptr(),
                num_patches: ni,
                patch_dim: pd as i32,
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
        self.patch_embed.gemm(
            sess,
            DevicePtr::from_buf(patch),
            DeviceMutPtr::from_buf(res),
            ni,
            true,
            false,
            stream,
        )?;
        ops_vision::mgv_pos_embed_add(
            DeviceMutPtr::from_buf(res),
            self.pos_table,
            DevicePtr::from_buf(pidx),
            DevicePtr::from_buf(pw),
            ni,
            h,
            stream,
        )?;
        let eps = m.layer_norm_eps;
        self.norm(
            res,
            None,
            Some(self.ln_pre),
            None,
            Some(res),
            ni,
            h,
            eps,
            true,
            stream,
        )?;

        let tp_comm = (m.tp_size > 1).then_some(comm).flatten();
        let all_reduce = |buf: &DeviceBuffer| -> Result<()> {
            if let Some(c) = tp_comm {
                ops_comm::all_reduce(
                    c,
                    DevicePtr::from_buf(buf),
                    DeviceMutPtr::from_buf(buf),
                    n * m.hidden_size,
                    OnecatDtype::ONECAT_DTYPE_FP32,
                    stream,
                )?;
            }
            Ok(())
        };
        let bias_here = self.rank == 0;
        let local_heads = (m.num_heads / m.tp_size) as i32;
        let hd = m.head_dim as i32;
        let scale = 1.0f32 / (m.head_dim as f32).sqrt();
        for (l, b) in self.blocks.iter().enumerate() {
            // x = x + delta (from the block before) -> norm1.
            let d = (l > 0).then_some(delta);
            self.norm(
                res,
                d,
                Some(b.norm1),
                Some(normed),
                None,
                ni,
                h,
                eps,
                true,
                stream,
            )?;
            b.qkv.gemm(
                sess,
                DevicePtr::from_buf(normed),
                DeviceMutPtr::from_buf(qkv),
                ni,
                false,
                true,
                stream,
            )?;
            ops_tensor::split_4way_fp16(
                &OnecatSplit4WayDesc {
                    src: qkv.as_ptr(),
                    out0: q.as_mut_ptr(),
                    out1: k.as_mut_ptr(),
                    out2: v.as_mut_ptr(),
                    out3: DeviceMutPtr::null().as_mut_ptr(),
                    num_tokens: ni,
                    d0: lh,
                    d1: lh,
                    d2: lh,
                    d3: 0,
                },
                stream,
            )?;
            ops_vision::rope_2d_fp16(
                &OnecatVisionRope2dDesc {
                    q_inout: q.as_mut_ptr(),
                    k_inout: k.as_mut_ptr(),
                    rotary_pos_cos: DevicePtr::from_buf(cos).as_typed_ptr::<f32>(),
                    rotary_pos_sin: DevicePtr::from_buf(sin).as_typed_ptr::<f32>(),
                    total_tokens: ni,
                    num_heads: local_heads,
                    head_dim: hd,
                    neox_style: true,
                },
                stream,
            )?;
            let (cu, segs) = if b.window { (cuw, windows) } else { (cuf, 1) };
            ops_vision::varlen_sdpa_fp16(
                &OnecatVisionSdpaDesc {
                    q: q.as_ptr(),
                    k: k.as_ptr(),
                    v: v.as_ptr(),
                    cu_seqlens: DevicePtr::from_buf(cu).as_typed_ptr::<i32>(),
                    output: attn.as_mut_ptr(),
                    total_tokens: ni,
                    num_images: segs as i32,
                    num_heads: local_heads,
                    head_dim: hd,
                    softmax_scale: scale,
                },
                stream,
            )?;
            b.proj.gemm(
                sess,
                DevicePtr::from_buf(attn),
                DeviceMutPtr::from_buf(delta),
                ni,
                true,
                bias_here,
                stream,
            )?;
            all_reduce(delta)?;
            self.norm(
                res,
                Some(delta),
                Some(b.norm2),
                Some(normed),
                None,
                ni,
                h,
                eps,
                true,
                stream,
            )?;
            let mut r0 = 0usize;
            while r0 < n {
                let rc = (n - r0).min(MLP_CHUNK_ROWS);
                let a = DevicePtr::from_buf_offset(normed, r0 * m.hidden_size * 2);
                b.fc1.gemm(
                    sess,
                    a,
                    DeviceMutPtr::from_buf(f1),
                    rc as i32,
                    false,
                    true,
                    stream,
                )?;
                ops_vision::mgv_gelu_erf_fp16(
                    DevicePtr::from_buf(f1),
                    DeviceMutPtr::from_buf(f1),
                    (rc * self.local_inter) as i64,
                    stream,
                )?;
                let out = DeviceMutPtr::from_buf_offset(delta, r0 * m.hidden_size * 4);
                b.fc2.gemm(
                    sess,
                    DevicePtr::from_buf(f1),
                    out,
                    rc as i32,
                    true,
                    bias_here,
                    stream,
                )?;
                r0 += rc;
            }
            all_reduce(delta)?;
        }
        // x = x + delta -> ln_post (FP16 rows, window order).
        self.norm(
            res,
            Some(delta),
            Some(self.ln_post),
            Some(normed),
            None,
            ni,
            h,
            eps,
            true,
            stream,
        )?;

        // Pixel shuffle + adapter + projection + weightless RMSNorm, in chunks of merged rows.
        let (mg, a1, a2, pj, out) = (
            ws.get("merged")?,
            ws.get("a1")?,
            ws.get("a2")?,
            ws.get("proj")?,
            ws.get("out")?,
        );
        let th = m.text_hidden_size;
        let mut m0 = 0usize;
        while m0 < merged {
            let mc = (merged - m0).min(ADAPTER_CHUNK_ROWS);
            let mci = mc as i32;
            ops_vision::mgv_pixel_shuffle(
                DevicePtr::from_buf(normed),
                DevicePtr::from_buf_offset(src, m0 * group * 4),
                DeviceMutPtr::from_buf(mg),
                mci,
                h,
                group as i32,
                stream,
            )?;
            self.adapter_fc1.gemm(
                sess,
                DevicePtr::from_buf(mg),
                DeviceMutPtr::from_buf(a1),
                mci,
                false,
                false,
                stream,
            )?;
            let ap = (mc * m.projector_hidden_size) as i64;
            ops_vision::mgv_gelu_erf_fp16(
                DevicePtr::from_buf(a1),
                DeviceMutPtr::from_buf(a1),
                ap,
                stream,
            )?;
            self.adapter_fc2.gemm(
                sess,
                DevicePtr::from_buf(a1),
                DeviceMutPtr::from_buf(a2),
                mci,
                false,
                false,
                stream,
            )?;
            ops_vision::mgv_gelu_erf_fp16(
                DevicePtr::from_buf(a2),
                DeviceMutPtr::from_buf(a2),
                ap,
                stream,
            )?;
            self.projection.gemm(
                sess,
                DevicePtr::from_buf(a2),
                DeviceMutPtr::from_buf(pj),
                mci,
                true,
                false,
                stream,
            )?;
            ops_vision::mgv_norm_f32(
                &OnecatMgvNormDesc {
                    x: pj.as_mut_ptr(),
                    delta: std::ptr::null(),
                    gamma: std::ptr::null(),
                    beta: std::ptr::null(),
                    out_f16: DeviceMutPtr::from_buf_offset(out, m0 * th * 2).as_mut_ptr(),
                    out_f32: std::ptr::null_mut(),
                    rows: mci,
                    hidden: th as i32,
                    eps: m.text_rms_eps,
                    layer_norm: false,
                    write_x: false,
                },
                stream,
            )?;
            m0 += mc;
        }
        Ok((DevicePtr::from_buf(out), merged))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> MuseGlimmerVisionMeta {
        MuseGlimmerVisionMeta {
            hidden_size: 1536,
            intermediate_size: 8960,
            num_layers: 2,
            num_heads: 16,
            head_dim: 96,
            patch_size: 14,
            merge_size: 2,
            pos_side: 32,
            layer_is_window: vec![true, false],
            layer_norm_eps: 1e-5,
            rope_theta: 10000.0,
            out_hidden_size: 6144,
            projector_hidden_size: 4096,
            text_hidden_size: 6656,
            text_rms_eps: 1e-5,
            image_token_id: MUSE_GLIMMER_IMAGE_TOKEN_ID,
            tp_size: 4,
        }
    }

    #[test]
    fn smart_resize_matches_hf_examples() {
        // HF: 512x384 -> grid [28, 38] patches (14 x 19 cells), 640x320 -> [22, 44], 448x448 -> [32, 32].
        assert_eq!(plan_muse_glimmer_grid(384, 512, 28, 4096), (14, 19));
        assert_eq!(plan_muse_glimmer_grid(320, 640, 28, 4096), (11, 22));
        assert_eq!(plan_muse_glimmer_grid(448, 448, 28, 4096), (16, 16));
        // 1600x1200 -> [86, 114] patches.
        assert_eq!(plan_muse_glimmer_grid(1200, 1600, 28, 4096), (43, 57));
    }

    #[test]
    fn window_order_covers_every_patch_once() {
        let m = meta();
        let lay = layout_picture(80, 56, &m);
        let mut seen = lay.order.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..80 * 56).collect::<Vec<_>>());
        // 80 rows -> windows of 32, 32, 16; 56 cols -> 32, 24.
        assert_eq!(lay.cu_window, vec![0, 1024, 1792, 2816, 3584, 4096, 4480]);
        assert_eq!(lay.shuffle_src.len(), 80 * 56);
        // First merged token takes raster patches 0, 1, 56, 57: all in the first window.
        assert_eq!(&lay.shuffle_src[..4], &[0, 1, 32, 33]);
    }
}
