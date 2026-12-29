// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Hy4.1-flash's picture encoder as files of its own beside the text pack
//! (`<pack_dir>/vision_tp{N}/rank{r}.1cw`), in FP16. Attention and the inner layer are shared out over
//! the ranks; the norms, the patch product, the table of places and the merger are on every rank.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::info;

use crate::onecw_writer::OnecwWriter;
use crate::pack_muse_glimmer_vision::{
    add_rep, add_shard, cfg_usize, muse_glimmer_vision_dir, read_f32, read_linear,
};
use crate::safetensors::SafetensorsSource;

const ARCH: &str = "hy4_vision";

/// Kept as `hyv.meta_json` in every file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hy4VisionMeta {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    /// Side of the square table of places.
    pub pos_side: usize,
    pub norm_eps: f32,
    pub text_hidden_size: usize,
    pub tp_size: usize,
}

pub fn parse_hy4_vision_meta(bytes: &[u8]) -> Result<Hy4VisionMeta> {
    serde_json::from_slice(bytes).context("failed to parse hyv.meta_json")
}

fn read_config(model_dir: &Path) -> Option<Value> {
    let text = fs::read_to_string(model_dir.join("config.json")).ok()?;
    serde_json::from_str(&text).ok()
}

/// Whether `model_dir` is a Hy4.1-flash checkpoint whose weights hold the picture encoder.
pub fn hy4_has_vision(model_dir: &Path) -> bool {
    let is_hy4 = read_config(model_dir).is_some_and(|c| {
        c.get("model_type").and_then(Value::as_str) == Some("hy_v4_flash")
            && c.get("vision_config").is_some_and(Value::is_object)
    });
    is_hy4
        && SafetensorsSource::open(model_dir).is_ok_and(|s| {
            crate::source::WeightSource::meta(&s, "vit.perceive.norm.weight").is_some()
        })
}

/// Packs the encoder if its files are not there yet. They are written under another name first, so a
/// start that is stopped leaves nothing half done.
pub fn ensure_hy4_vision_pack(model_dir: &Path, pack_dir: &Path, tp: usize) -> Result<PathBuf> {
    let dir = muse_glimmer_vision_dir(pack_dir, tp);
    if (0..tp).all(|r| dir.join(format!("rank{r}.1cw")).is_file()) {
        return Ok(dir);
    }
    let tmp = pack_dir.join(format!(".vision_tp{tp}.tmp.{}", std::process::id()));
    fs::create_dir_all(&tmp).with_context(|| format!("creating '{}'", tmp.display()))?;
    if let Err(e) = pack(model_dir, &tmp, tp) {
        fs::remove_dir_all(&tmp).ok();
        return Err(e);
    }
    if dir.exists() {
        fs::remove_dir_all(&dir).ok();
    }
    fs::rename(&tmp, &dir)
        .with_context(|| format!("renaming '{}' to '{}'", tmp.display(), dir.display()))?;
    Ok(dir)
}

fn meta_of(root: &Value, tp: usize) -> Result<Hy4VisionMeta> {
    let vc = root.get("vision_config").context("no vision_config")?;
    let (hidden_size, num_heads) = (
        cfg_usize(vc, "hidden_size")?,
        cfg_usize(vc, "num_attention_heads")?,
    );
    let patch_size = cfg_usize(vc, "patch_size")?;
    let m = Hy4VisionMeta {
        hidden_size,
        intermediate_size: cfg_usize(vc, "intermediate_size")?,
        num_layers: cfg_usize(vc, "num_hidden_layers")?,
        num_heads,
        patch_size,
        merge_size: cfg_usize(vc, "spatial_merge_size")?,
        pos_side: cfg_usize(vc, "max_image_size")? / patch_size,
        norm_eps: vc
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-5) as f32,
        text_hidden_size: cfg_usize(vc, "out_hidden_size")?,
        tp_size: tp,
    };
    if hidden_size % num_heads != 0
        || !num_heads.is_multiple_of(tp)
        || !m.intermediate_size.is_multiple_of(tp)
    {
        bail!(
            "the picture encoder's {num_heads} heads or inner layer do not split over {tp} ranks"
        );
    }
    Ok(m)
}

/// A convolution without overlap as a product: an input row is the `side * side` patches of a square
/// one after the other, each with all its channels.
fn conv_as_product(v: &[f32], (out, channels, side): (usize, usize, usize)) -> Vec<f32> {
    let cells = side * side;
    let mut rows = vec![0.0; v.len()];
    for o in 0..out {
        for c in 0..channels {
            for cell in 0..cells {
                rows[(o * cells + cell) * channels + c] = v[(o * channels + c) * cells + cell];
            }
        }
    }
    rows
}

fn sized(src: &SafetensorsSource, key: &str, numbers: usize) -> Result<Vec<f32>> {
    let v = read_f32(src, key)?;
    if v.len() != numbers {
        bail!("'{key}' has {} numbers instead of {numbers}", v.len());
    }
    Ok(v)
}

fn pack(model_dir: &Path, out_dir: &Path, tp: usize) -> Result<()> {
    let started = Instant::now();
    let root = read_config(model_dir).context("no config.json")?;
    let m = meta_of(&root, tp)?;
    let src = SafetensorsSource::open(model_dir)?;
    let (h, inner, group) = (
        m.hidden_size,
        m.intermediate_size,
        m.merge_size * m.merge_size,
    );
    let (wide, text) = (h * group, m.text_hidden_size);
    let mut files: Vec<OnecwWriter> = (0..tp)
        .map(|r| {
            let path = out_dir.join(format!("rank{r}.1cw"));
            OnecwWriter::create(path, r as u32, tp as u32, tp as u32, 1, ARCH, false, false)
        })
        .collect::<Result<_>>()?;
    let meta = serde_json::to_vec(&m)?;
    for w in &mut files {
        let len = meta.len();
        let shape = vec![len as i64];
        w.add_tensor(
            "hyv.meta_json",
            Some(&meta),
            "uint8",
            "row_major",
            shape,
            len as u64,
            true,
            1.0,
            false,
        )?;
    }

    let shape = |rows: usize, cols: usize| vec![rows as i64, cols as i64];
    let pixels = 3 * m.patch_size * m.patch_size;
    let embed = "vit.embeddings.patch_embedding";
    let v = sized(&src, &format!("{embed}.weight"), h * pixels)?;
    add_rep(&mut files, "hyv.patch.weight", &v, shape(h, pixels))?;
    let v = sized(&src, &format!("{embed}.bias"), h)?;
    add_rep(&mut files, "hyv.patch.bias", &v, vec![h as i64])?;
    // The first row belongs to a token that this encoder does not have.
    let places = m.pos_side * m.pos_side;
    let key = "vit.embeddings.position_embedding.weight";
    let v = sized(&src, key, (places + 1) * h)?;
    add_rep(&mut files, "hyv.places", &v[h..], shape(places, h))?;
    let v = sized(&src, "vit.perceive.norm.weight", h)?;
    add_rep(&mut files, "hyv.merge.norm", &v, vec![h as i64])?;
    let v = sized(&src, "vit.perceive.proj.0.weight", wide * wide)?;
    let v = conv_as_product(&v, (wide, h, m.merge_size));
    add_rep(&mut files, "hyv.merge.0.weight", &v, shape(wide, wide))?;
    let v = sized(&src, "vit.perceive.proj.0.bias", wide)?;
    add_rep(&mut files, "hyv.merge.0.bias", &v, vec![wide as i64])?;
    let v = sized(&src, "vit.perceive.proj.2.weight", text * wide)?;
    add_rep(&mut files, "hyv.merge.2.weight", &v, shape(text, wide))?;
    let v = sized(&src, "vit.perceive.proj.2.bias", text)?;
    add_rep(&mut files, "hyv.merge.2.bias", &v, vec![text as i64])?;
    let v = sized(&src, "vit.perceive.image_newline", text)?;
    add_rep(&mut files, "hyv.line_end", &v, shape(1, text))?;
    for i in 0..m.num_layers {
        let (from, to) = (format!("vit.layers.{i}"), format!("hyv.layers.{i}"));
        for (a, b) in [
            ("input_layernorm.weight", "norm1.weight"),
            ("input_layernorm.bias", "norm1.bias"),
            ("post_attention_layernorm.weight", "norm2.weight"),
            ("post_attention_layernorm.bias", "norm2.bias"),
            ("self_attn.o_proj.bias", "out.bias"),
            ("mlp.dense_4h_to_h.bias", "down.bias"),
        ] {
            let v = sized(&src, &format!("{from}.{a}"), h)?;
            add_rep(&mut files, &format!("{to}.{b}"), &v, vec![h as i64])?;
        }
    }
    for w in &mut files {
        w.finish_replicated_phase()?;
    }

    let (own, own_inner) = (h / tp, inner / tp);
    for i in 0..m.num_layers {
        let (from, to) = (format!("vit.layers.{i}"), format!("hyv.layers.{i}"));
        let mut qkv = Vec::with_capacity(3);
        for name in ["q_proj", "k_proj", "v_proj"] {
            let key = format!("{from}.self_attn.{name}");
            let weight = read_linear(&src, &key)?;
            qkv.push((weight, sized(&src, &format!("{key}.bias"), h)?));
        }
        let out = read_linear(&src, &format!("{from}.self_attn.o_proj"))?;
        let up = read_linear(&src, &format!("{from}.mlp.dense_h_to_4h"))?;
        let up_bias = sized(&src, &format!("{from}.mlp.dense_h_to_4h.bias"), inner)?;
        let down = read_linear(&src, &format!("{from}.mlp.dense_4h_to_h"))?;
        if qkv.iter().any(|(w, _)| (w.rows, w.cols) != (h, h))
            || (out.rows, out.cols) != (h, h)
            || (up.rows, up.cols) != (inner, h)
            || (down.rows, down.cols) != (h, inner)
        {
            bail!("layer {i} of the picture encoder has other shapes than its config says");
        }
        for (r, w) in files.iter_mut().enumerate() {
            let (mut rows, mut bias) = (Vec::new(), Vec::new());
            for (weight, b) in &qkv {
                rows.extend(weight.rows(r * own, own));
                bias.extend_from_slice(&b[r * own..][..own]);
            }
            let mut add = |name: &str, v: &[f32], shape: Vec<i64>| {
                add_shard(w, &format!("{to}.{name}"), v, shape)
            };
            add("qkv.weight", &rows, shape(3 * own, h))?;
            add("qkv.bias", &bias, vec![3 * own as i64])?;
            add("out.weight", &out.cols(r * own, own), shape(h, own))?;
            let v = up.rows(r * own_inner, own_inner);
            add("up.weight", &v, shape(own_inner, h))?;
            let v = &up_bias[r * own_inner..][..own_inner];
            add("up.bias", v, vec![own_inner as i64])?;
            let v = down.cols(r * own_inner, own_inner);
            add("down.weight", &v, shape(h, own_inner))?;
        }
    }
    let mut bytes = 0;
    for w in files {
        bytes += w.finish()?.file_bytes;
    }
    info!(
        out = %out_dir.display(),
        tp,
        disk_gb = bytes as f64 / 1e9,
        elapsed_s = started.elapsed().as_secs_f64(),
        "packed Hy4's picture encoder"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_convolution_is_the_product_with_the_cells_of_a_square_in_a_row() {
        // Two outputs, three channels, a square of 2x2.
        let (out, channels, side) = (2, 3, 2);
        let v: Vec<f32> = (0..out * channels * side * side)
            .map(|x| x as f32)
            .collect();
        let picture = |c: usize, y: usize, x: usize| (1 + c * 7 + y * 3 + x) as f32;
        let row: Vec<f32> = (0..side * side)
            .flat_map(|cell| (0..channels).map(move |c| picture(c, cell / side, cell % side)))
            .collect();
        let product = conv_as_product(&v, (out, channels, side));
        for o in 0..out {
            let mut want = 0.0;
            for c in 0..channels {
                for y in 0..side {
                    for x in 0..side {
                        want += v[((o * channels + c) * side + y) * side + x] * picture(c, y, x);
                    }
                }
            }
            let of_row = &product[o * row.len()..][..row.len()];
            let got: f32 = of_row.iter().zip(&row).map(|(a, b)| a * b).sum();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn the_config_gives_the_encoder_and_a_split_that_does_not_work_is_refused() {
        let root = serde_json::json!({"vision_config": {
            "hidden_size": 1152, "intermediate_size": 4304, "num_hidden_layers": 27,
            "num_attention_heads": 16, "patch_size": 16, "spatial_merge_size": 2,
            "max_image_size": 2048, "out_hidden_size": 3072, "rms_norm_eps": 1e-5}});
        let m = meta_of(&root, 4).unwrap();
        assert_eq!((m.pos_side, m.text_hidden_size), (128, 3072));
        assert_eq!(
            parse_hy4_vision_meta(&serde_json::to_vec(&m).unwrap()).unwrap(),
            m
        );
        assert!(meta_of(&root, 3).is_err());
    }
}
