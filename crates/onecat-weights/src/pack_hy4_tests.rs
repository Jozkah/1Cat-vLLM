// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A checkpoint of three small layers through the packer: what each rank gets of it.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use super::int8::in_int8;
use super::*;
use crate::gguf_dequant::{f16_to_f32, f32_to_f16};
use crate::onecw_writer::OnecwFile;
use crate::pack_qwen4::pack_qwen4_linear::ShardedTensor;

const HIDDEN: usize = 64;
const TP: usize = 4;

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("onecat_hy4_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct Checkpoint {
    header: Map<String, Value>,
    data: Vec<u8>,
}

impl Checkpoint {
    fn raw(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        let from = self.data.len();
        self.data.extend_from_slice(bytes);
        let entry =
            json!({"dtype": dtype, "shape": shape, "data_offsets": [from, self.data.len()]});
        self.header.insert(name.into(), entry);
    }

    /// Element `i` is `i % 251`, which FP32 and FP16 hold exactly.
    fn count(&mut self, name: &str, shape: &[usize]) {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|i| (i % 251) as f32).collect();
        self.raw(name, "F32", shape, &f32_bytes(&v));
    }

    fn save(self, dir: &Path) {
        let header = serde_json::to_vec(&self.header).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(self.data);
        fs::write(dir.join("model.safetensors"), file).unwrap();
    }
}

fn config() -> Value {
    json!({
        "architectures": ["HYV4FlashForCausalLM"], "model_type": "hy_v4_flash",
        "hidden_size": HIDDEN, "intermediate_size": 128, "num_hidden_layers": 3, "vocab_size": 32,
        "num_attention_heads": 4, "swa_num_attention_heads": 8, "rms_norm_eps": 1e-5,
        "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention"],
        "q_lora_rank": 32, "kv_lora_rank": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8,
        "v_head_dim": 8, "compressed_indexer_num_attention_heads": 2, "compressed_indexer_head_dim": 8,
        "first_k_dense_replace": 1, "n_routed_experts": 2, "num_experts_per_tok": 1,
        "moe_intermediate_size": 64, "routed_expert_hidden_size": 32, "hc_mult": 4,
        "engram_layer_ids": [2], "engram_max_ngram_size": 3, "engram_n_head_per_ngram": 2,
        "engram_n_embed_per_ngram": 8, "engram_pad_id": 1, "engram_seed": 0,
        "engram_layer_head_vocab_sizes": {"2": [[3, 5], [7, 11]]}
    })
}

fn checkpoint() -> Checkpoint {
    let mut c = Checkpoint::default();
    c.count("model.embed_tokens.weight", &[32, HIDDEN]);
    c.count("lm_head.weight", &[32, HIDDEN]);
    c.count("model.norm.weight", &[HIDDEN]);
    c.count("model.hc_head.hc_head_fn", &[4, 4 * HIDDEN]);
    c.count("model.hc_head.hc_head_base", &[4]);
    c.count("model.hc_head.hc_head_scale", &[1]);
    for l in 0..3 {
        let p = format!("model.layers.{l}");
        let a = format!("{p}.self_attn");
        let heads = if l == 2 { 8 } else { 4 };
        for mix in ["hc_attn_layer", "hc_mlp_layer"] {
            c.count(&format!("{p}.{mix}.hc_pre.hc_fn"), &[8, 4 * HIDDEN]);
            c.count(&format!("{p}.{mix}.hc_pre.hc_base"), &[8]);
            c.count(&format!("{p}.{mix}.hc_pre.hc_scale"), &[2]);
        }
        for (name, shape) in [
            ("input_layernorm.weight", vec![HIDDEN]),
            ("post_attention_layernorm.weight", vec![HIDDEN]),
            ("self_attn.q_a_proj.weight", vec![32, HIDDEN]),
            ("self_attn.q_a_layernorm.weight", vec![32]),
            ("self_attn.kv_a_proj_with_mqa.weight", vec![24, HIDDEN]),
            ("self_attn.kv_a_layernorm.weight", vec![16]),
            ("self_attn.post_proj_norm.weight", vec![HIDDEN]),
            ("self_attn.q_b_proj.weight", vec![heads * 16, 32]),
            ("self_attn.kv_b_proj.weight", vec![heads * 16, 16]),
            ("self_attn.linear_gate.weight", vec![heads * 8, HIDDEN]),
            ("self_attn.o_proj.weight", vec![HIDDEN, heads * 8]),
            ("self_attn.learnable_sink_param", vec![heads]),
        ] {
            c.count(&format!("{p}.{name}"), &shape);
        }
        if l < 2 {
            for (name, shape) in [
                ("token_key_projection.weight", vec![8, HIDDEN]),
                ("token_key_norm.weight", vec![8]),
                ("key_value_projection.weight", vec![8, 8]),
                ("key_gate_projection.weight", vec![8, 8]),
                ("intra_group_ape", vec![4, 8]),
                ("key_norm.weight", vec![8]),
                ("query_projection.weight", vec![16, 32]),
                ("head_weight_projection.weight", vec![2, HIDDEN]),
            ] {
                c.count(&format!("{a}.compressed_indexer.{name}"), &shape);
            }
        }
        let (mlp, inner) = if l == 0 {
            c.count(&format!("{p}.mlp.post_fc2_norm.weight"), &[HIDDEN]);
            (format!("{p}.mlp"), 128)
        } else {
            c.count(&format!("{p}.mlp.combine_output_norm.weight"), &[HIDDEN]);
            c.count(&format!("{p}.mlp.gate.weight"), &[2, HIDDEN]);
            c.count(&format!("{p}.mlp.gate.e_score_correction_bias"), &[2]);
            c.count(
                &format!("{p}.mlp.routed_expert_down_proj.weight"),
                &[32, HIDDEN],
            );
            c.count(
                &format!("{p}.mlp.routed_expert_up_proj.weight"),
                &[HIDDEN, 32],
            );
            for e in 0..2 {
                for (part, rows, cols) in [("gate", 64, 32), ("up", 64, 32), ("down", 32, 64)] {
                    let x = format!("{p}.mlp.experts.{e}.{part}_proj");
                    let codes: Vec<u8> = (0..rows * cols / 2).map(|i| i as u8).collect();
                    c.raw(&format!("{x}.weight"), "U8", &[rows, cols / 2], &codes);
                    let scales = vec![0x38; rows * cols / 16];
                    c.raw(
                        &format!("{x}.weight_scale"),
                        "F8_E4M3",
                        &[rows, cols / 16],
                        &scales,
                    );
                    c.raw(
                        &format!("{x}.weight_scale_2"),
                        "F32",
                        &[],
                        &0.5f32.to_le_bytes(),
                    );
                }
            }
            (format!("{p}.mlp.shared_experts"), 64)
        };
        c.count(&format!("{mlp}.gate_proj.weight"), &[inner, HIDDEN]);
        c.count(&format!("{mlp}.up_proj.weight"), &[inner, HIDDEN]);
        c.count(&format!("{mlp}.down_proj.weight"), &[HIDDEN, inner]);
    }
    let n = "model.layers.1.engram_layer";
    for s in 0..4 {
        c.count(&format!("{n}.key_projs.{s}.weight"), &[HIDDEN, 16]);
        c.count(&format!("{n}.key_projs.{s}.bias"), &[HIDDEN]);
        c.count(&format!("{n}.norm_query.{s}.weight"), &[HIDDEN]);
        c.count(&format!("{n}.norm_key.{s}.weight"), &[HIDDEN]);
        c.count(&format!("{n}.unified_per_hc_scales.{s}"), &[HIDDEN]);
        c.count(&format!("{n}.lookup_per_head_norms.{s}.weight"), &[4]);
    }
    c.count(&format!("{n}.value_proj.weight"), &[HIDDEN, 16]);
    c.count(&format!("{n}.value_proj.bias"), &[HIDDEN]);
    c.count(&format!("{n}.unified_pre_gamma"), &[HIDDEN]);
    let map: Vec<u8> = (0..30i32).flat_map(|i| (i / 2).to_le_bytes()).collect();
    c.raw(&format!("{n}.lookup_table"), "I32", &[30], &map);
    let rows = 3 + 5 + 7 + 11;
    let table = format!("{n}.multi_head_embedding.embedding.weight");
    c.raw(&table, "BF16", &[rows, 4], &vec![7u8; rows * 4 * 2]);
    c
}

fn bytes(file: &OnecwFile, name: &str) -> Vec<u8> {
    file.read_tensor_bytes(name).unwrap().unwrap()
}

fn fp16(file: &OnecwFile, name: &str) -> Vec<f32> {
    let raw = bytes(file, name);
    raw.chunks_exact(2)
        .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
        .collect()
}

#[test]
fn every_rank_gets_its_heads_columns_and_experts() {
    let (src, dst) = (Dir::new("src"), Dir::new("dst"));
    fs::write(src.0.join("config.json"), config().to_string()).unwrap();
    checkpoint().save(&src.0);
    let opts = Hy4PackOptions {
        tp_size: TP,
        dedup_replicated: false,
        skip_verify: false,
        dense_bits: 16,
    };
    pack_hy4(&src.0, &dst.0, &opts).unwrap();
    let files: Vec<_> = (0..TP)
        .map(|r| OnecwFile::open(&dst.0.join(format!("rank{r}.1cw"))).unwrap())
        .collect();
    let shape = |name: &str| files[1].tensor(name).unwrap().shape.clone();
    let source = |i: usize| (i % 251) as f32;

    // Rank 2 of a window layer: heads 4 and 5 of 8, each with 8 numbers of the key and 8 values.
    assert_eq!(shape("layers.2.self_attn.w_uk.weight"), [2, 16, 8]);
    assert_eq!(shape("layers.2.self_attn.w_uv.weight"), [2, 8, 16]);
    let (uk, uv) = (
        fp16(&files[2], "layers.2.self_attn.w_uk.weight"),
        fp16(&files[2], "layers.2.self_attn.w_uv.weight"),
    );
    let row = |head: usize, r: usize| (head * 16 + r) * 16;
    assert_eq!(uk[(16 + 3) * 8 + 5], source(row(5, 5) + 3));
    assert_eq!(uv[(8 + 6) * 16 + 9], source(row(5, 8 + 6) + 9));
    // The output projection by columns, the gate by rows, the sink by heads.
    let out = fp16(&files[3], "layers.0.self_attn.o_proj.weight");
    assert_eq!((out.len(), out[8 + 1]), (HIDDEN * 8, source(32 + 24 + 1)));
    assert_eq!(
        shape("layers.0.self_attn.out_gate.weight"),
        [8, HIDDEN as i64]
    );
    assert_eq!(
        bytes(&files[1], "layers.2.self_attn.sink"),
        f32_bytes(&[2.0, 3.0])
    );
    // Gate rows of a rank, then its up rows.
    let gate_up = fp16(&files[1], "layers.1.mlp.shared.gate_up_proj.weight");
    assert_eq!(
        shape("layers.1.mlp.shared.gate_up_proj.weight"),
        [32, HIDDEN as i64]
    );
    assert_eq!(gate_up[0], source(16 * HIDDEN));
    assert_eq!(gate_up[16 * HIDDEN], source(16 * HIDDEN));
    // Mixing weights: 8 rows of the checkpoint, then zeros.
    let mix = fp16(&files[0], "layers.1.mix_ffn.weight");
    assert_eq!(mix.len(), 24 * 4 * HIDDEN);
    assert_eq!(mix[7 * 4 * HIDDEN + 2], source(7 * 4 * HIDDEN + 2));
    assert!(mix[8 * 4 * HIDDEN..].iter().all(|&x| x == 0.0));
    // Two experts of 32 by 64 numbers in four bits.
    assert_eq!(shape("layers.1.mlp.experts.w13.weight_packed"), [2, 32, 16]);
    assert_eq!(shape("layers.1.mlp.experts.w2.weight_packed"), [2, 32, 8]);
    // The index is there in the sparse layers only.
    assert!(
        files[0]
            .tensor("layers.1.self_attn.indexer.pool_bias.weight")
            .is_some()
    );
    assert!(
        files[0]
            .tensor("layers.2.self_attn.indexer.key.weight")
            .is_none()
    );

    // The table stays where it is.
    let gate = bytes(&files[0], "layers.1.ngram.gate");
    assert_eq!(gate[4 * (HIDDEN + 9)..][..4], 81f32.to_le_bytes());
    let meta: Value = serde_json::from_slice(&fs::read(dst.0.join("ngram.json")).unwrap()).unwrap();
    let layer = &meta["layers"][0];
    let table = fs::read(layer["path"].as_str().unwrap()).unwrap();
    let from = layer["offset"].as_u64().unwrap() as usize;
    assert_eq!(table[from..], [7u8; 26 * 4 * 2]);
    assert_eq!(layer["multipliers"][0], 81_853_575_799_317i64);
    assert_eq!(
        fs::read(dst.0.join("ngram_tokens.i32")).unwrap().len(),
        30 * 4
    );
}

#[test]
fn a_matrix_in_int8_has_the_ranks_codes_and_their_scales() {
    let part = |r: usize| -> Vec<u8> {
        (0..32 * 128)
            .flat_map(|i| f32_to_f16((i % 97 + r * 100) as f32 * 0.01).to_le_bytes())
            .collect()
    };
    let whole = sharded("a.weight".into(), vec![32, 128], vec![part(0), part(1)]);
    let [codes, scales] = in_int8(whole).unwrap();
    let is = |t: &ShardedTensor, name: &str, dtype: &str, shape: [i64; 2]| {
        assert_eq!(
            (t.canon.as_str(), t.dtype, &t.shape[..]),
            (name, dtype, &shape[..])
        );
    };
    is(&codes, "a.weight_int8", "uint8", [32, 128]);
    is(&scales, "a.weight_int8_scale", "fp16", [1, 32]);
    // The largest weight of the second rank's rows is 1.96: its step times 128.
    let first = f16_to_f32(u16::from_le_bytes([
        scales.per_rank[1][0],
        scales.per_rank[1][1],
    ]));
    assert!((first - 1.96 / 127.0 * 128.0).abs() < 2e-3, "{first}");
}

#[test]
fn only_large_matrices_of_a_fitting_shape_go_in_int8() {
    let goes = |bits, name: &str, shape: [i64; 2]| goes_in_int8(bits, name, &shape);
    assert!(goes(8, "layers.3.mlp.expert_in.weight", [1536, 3072]));
    assert!(goes(
        8,
        "layers.3.mlp.shared.gate_up_proj.weight",
        [768, 3072]
    ));
    assert!(goes(
        8,
        "draft.layers.0.self_attn.q_b_proj.weight",
        [2048, 1024]
    ));
    assert!(!goes(16, "layers.3.mlp.expert_in.weight", [1536, 3072]));
    assert!(!goes(8, "layers.3.mlp.gate.weight", [512, 3072]));
    assert!(!goes(8, "layers.3.self_attn.w_uv.weight", [256, 512]));
    assert!(!goes(8, "layers.3.mlp.expert_in.weight", [1536, 3000]));
}
