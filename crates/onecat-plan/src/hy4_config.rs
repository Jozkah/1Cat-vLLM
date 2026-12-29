// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Hy4.1-flash (`hy_v4_flash`): what its config.json says beyond the shared fields, and the bytes that
//! its caches take.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::accel::{AccelDecision, SpecAccelPolicy};
use crate::config::EngineConfig;
use crate::model_config::ModelConfig;
use crate::state_pool_budget::compute_unified_prefix_state_slots;
use crate::vram_budget::target_min_kv_bytes;

/// The n-gram table ("Engram"): for some layers every token looks up `heads` rows for each n-gram order.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Hy4NgramConfig {
    /// Layers, counted from 0, in order.
    pub layers: Vec<usize>,
    /// The longest n-gram; every order from 2 to it has its own rows.
    pub order: usize,
    pub heads_per_order: usize,
    pub row_dim: usize,
    pub pad_id: i64,
    /// Rows of each bucket, `[layer][(order - 2) * heads_per_order + head]`.
    pub buckets: Vec<Vec<i64>>,
}

impl Hy4NgramConfig {
    /// Rows a token looks up in one layer.
    pub fn heads(&self) -> usize {
        self.order.saturating_sub(1) * self.heads_per_order
    }

    /// Rows of the whole table.
    pub fn rows(&self) -> i64 {
        self.buckets.iter().flatten().sum()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Hy4Config {
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    /// `true`: the layer searches its whole context with an index. `false`: it sees the window.
    pub sparse: Vec<bool>,
    pub sparse_heads: usize,
    pub window_heads: usize,
    pub window: usize,
    pub sparse_theta: f64,
    pub window_theta: f64,
    pub index_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    /// Tokens that share one key of the index.
    pub index_pool: usize,
    /// Width of the space that the routed experts work in.
    pub expert_dim: usize,
    pub routed_scale: f32,
    pub swiglu_limit: f32,
    pub dense_layers: usize,
    pub streams: usize,
    pub stream_eps: f32,
    pub stream_magnitude: f32,
    pub ngram: Hy4NgramConfig,
    /// The layers whose caches the block drafter reads, one for each of its own. Empty: no drafter.
    pub draft_layers: Vec<usize>,
    pub draft_inner: usize,
    pub draft_mask: i32,
}

/// How the drafter runs, and the tokens it drafts at a time.
pub(crate) fn drafting(
    in_files: bool,
    steps: usize,
    layers: usize,
) -> (AccelDecision<SpecAccelPolicy>, usize) {
    if in_files {
        let what = format!("DFly-{steps} block draft + {layers}L verify");
        (
            AccelDecision::active(SpecAccelPolicy::DFlash2Parallel, what),
            steps,
        )
    } else {
        (
            AccelDecision::fallback(SpecAccelPolicy::None, "no drafter in the model's files"),
            0,
        )
    }
}

fn number(from: &Value, key: &str, default: usize) -> usize {
    let v = from.get(key).and_then(Value::as_u64);
    v.map_or(default, |v| v as usize)
}

impl Hy4Config {
    /// `root` is the whole config, which has the drafter's settings beside the model's own part, `text`.
    pub fn from_json(root: &Value, text: &Value, num_layers: usize) -> Self {
        let u = |k: &str, d: usize| number(text, k, d);
        let f = |k: &str, d: f64| text.get(k).and_then(Value::as_f64).unwrap_or(d);
        let sparse = text
            .get("layer_types")
            .and_then(Value::as_array)
            .map(|kinds| {
                kinds
                    .iter()
                    .map(|k| k.as_str() == Some("deepseek_sparse_attention"))
                    .collect::<Vec<_>>()
            })
            .filter(|v| v.len() == num_layers)
            .unwrap_or_else(|| (0..num_layers).map(|l| l == 0 || l % 4 == 1).collect());
        let theta = |kind: &str, d: f64| {
            text.pointer(&format!("/rope_parameters/{kind}/rope_theta"))
                .and_then(Value::as_f64)
                .unwrap_or(d)
        };
        Self {
            q_lora_rank: u("q_lora_rank", 1024),
            kv_lora_rank: u("kv_lora_rank", 512),
            qk_nope_head_dim: u("qk_nope_head_dim", 192),
            qk_rope_head_dim: u("qk_rope_head_dim", 64),
            v_head_dim: u("v_head_dim", 256),
            sparse,
            sparse_heads: u("num_attention_heads", 32),
            window_heads: u("swa_num_attention_heads", 64),
            window: u("sliding_window", 512),
            sparse_theta: theta("deepseek_sparse_attention", 1e7),
            window_theta: theta("sliding_attention", 1e4),
            index_heads: u("compressed_indexer_num_attention_heads", 16),
            index_head_dim: u("compressed_indexer_head_dim", 128),
            index_topk: u("compressed_indexer_candidate_topk", 2048),
            index_pool: u("compressed_indexer_compress_ratio", 4).max(1),
            expert_dim: u("routed_expert_hidden_size", 1536),
            routed_scale: f("routed_scaling_factor", 1.0) as f32,
            swiglu_limit: f("swiglu_limit", 0.0) as f32,
            dense_layers: u("first_k_dense_replace", 1),
            streams: u("hc_mult", 4),
            stream_eps: f("hc_eps", 1e-6) as f32,
            stream_magnitude: f("hc_magnitude", 2.0) as f32,
            ngram: Self::ngram_from_json(text),
            draft_layers: root
                .get("dfly_target_kv_layers")
                .and_then(Value::as_array)
                .map(|v| {
                    v.iter()
                        .filter_map(|x| Some(x.as_u64()? as usize))
                        .collect()
                })
                .unwrap_or_default(),
            draft_inner: number(root, "dfly_intermediate_size", 9216),
            draft_mask: number(root, "dfly_mask_token_id", 0) as i32,
        }
    }

    /// `engram_layer_ids` counts layers from 1, and `engram_layer_head_vocab_sizes` is keyed by them.
    fn ngram_from_json(text: &Value) -> Hy4NgramConfig {
        let u = |k: &str, d: usize| number(text, k, d);
        let ids: Vec<usize> = text
            .get("engram_layer_ids")
            .and_then(Value::as_array)
            .map(|v| {
                v.iter()
                    .filter_map(|x| x.as_u64().map(|x| x as usize))
                    .collect()
            })
            .unwrap_or_default();
        let sizes = text.get("engram_layer_head_vocab_sizes");
        let buckets: Vec<Vec<i64>> = ids
            .iter()
            .filter_map(|id| sizes?.get(id.to_string())?.as_array())
            .map(|orders| {
                orders
                    .iter()
                    .filter_map(Value::as_array)
                    .flatten()
                    .filter_map(Value::as_i64)
                    .collect()
            })
            .collect();
        let heads = u("engram_n_head_per_ngram", 8).max(1);
        Hy4NgramConfig {
            layers: ids.iter().filter_map(|id| id.checked_sub(1)).collect(),
            order: u("engram_max_ngram_size", 3),
            heads_per_order: heads,
            row_dim: u("engram_n_embed_per_ngram", 768) / heads,
            pad_id: u("engram_pad_id", 0) as i64,
            buckets,
        }
    }

    pub fn is_sparse(&self, layer: usize) -> bool {
        self.sparse.get(layer).copied().unwrap_or(false)
    }

    pub fn heads(&self, layer: usize) -> usize {
        if self.is_sparse(layer) {
            self.sparse_heads
        } else {
            self.window_heads
        }
    }

    pub fn sparse_layers(&self) -> usize {
        self.sparse.iter().filter(|s| **s).count()
    }

    pub fn window_layers(&self) -> usize {
        self.sparse.len() - self.sparse_layers()
    }

    /// Numbers of a cached row: the normed latent and the rope part of the key.
    pub fn kv_row(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    /// Bytes of a cached row: the latent in INT8 with a scale for 64 numbers, the rope part in FP16.
    pub fn row_bytes(&self) -> usize {
        self.kv_lora_rank + self.kv_lora_rank.div_ceil(64) * 4 + self.qk_rope_head_dim * 2
    }

    /// Bytes that a token takes in the caches of the sparse layers, before the ranks share out its blocks:
    /// a row, the index's token key in FP16 and the token's part of the pool's key, which is INT8 with two
    /// scales.
    pub fn token_bytes(&self) -> usize {
        let key = self.index_head_dim * 2 + (self.index_head_dim + 8).div_ceil(self.index_pool);
        self.sparse_layers() * (self.row_bytes() + key)
    }

    /// The same for the layers with a window, which keep a request's last tokens only.
    pub fn window_token_bytes(&self) -> usize {
        self.window_layers() * self.row_bytes()
    }

    /// Blocks of the layers with a window that a request or a snapshot holds at the most.
    pub fn window_tail(&self, block: usize) -> usize {
        (self.window + WINDOW_SLACK).div_ceil(block) + 2
    }

    /// Blocks of the layers with a window for `requests` at once, passes of `step` tokens and `snapshots`, so
    /// that each of `ranks` can hold its part of the worst case.
    pub fn window_blocks(
        &self,
        (block, ranks): (usize, usize),
        (requests, step, snapshots): (usize, usize, usize),
    ) -> usize {
        let tail = self.window_tail(block);
        let all = requests * (tail + 2) + step.div_ceil(block) + snapshots * tail;
        all.next_multiple_of(ranks) + ranks * requests
    }

    /// Bytes of a rank for that many blocks, and for one that nobody reads.
    pub fn window_bytes(&self, blocks: usize, (block, ranks): (usize, usize)) -> usize {
        (blocks.div_ceil(ranks) + 1) * block * self.window_token_bytes()
    }
}

/// Snapshots of prefixes that the caches make room for: these, or four for each request that runs at once. One
/// takes the memory of 1,100 tokens in the paged layers, and a conversation needs one for its next turn.
const SNAPSHOTS: usize = 128;

/// Tokens behind the window that a request keeps, for a snapshot that ends a little before its last token.
pub const WINDOW_SLACK: usize = 64;

/// What the caches get of a rank's memory.
pub(crate) struct Hy4Caches {
    pub(crate) paged_bytes: u64,
    pub(crate) window_bytes: u64,
    pub(crate) block_bytes: u64,
    pub(crate) snapshots: usize,
}

/// Shares `bytes` out: blocks for the layers with a window as many as `requests` at once, passes of `step`
/// tokens and the snapshots of prefixes can need, the rest for the sparse layers, which keep every token.
pub(crate) fn caches(
    c: &Hy4Config,
    (block, ranks): (usize, usize),
    (requests, step): (usize, usize),
    bytes: u64,
    snapshots: impl FnOnce(u64, u64, u64) -> usize,
) -> Hy4Caches {
    let of = |n: usize| {
        let blocks = c.window_blocks((block, ranks), (requests, step, n));
        c.window_bytes(blocks, (block, ranks)) as u64
    };
    let block_bytes = (block * c.token_bytes()).div_ceil(ranks) as u64;
    let of_snapshot =
        (c.window_tail(block) * block * c.window_token_bytes()).div_ceil(ranks) as u64;
    let snapshots = snapshots(of_snapshot, block_bytes, bytes.saturating_sub(of(0)))
        .min(SNAPSHOTS.max(requests * 4));
    let window_bytes = of(snapshots);
    Hy4Caches {
        paged_bytes: bytes.saturating_sub(window_bytes),
        window_bytes,
        block_bytes,
        snapshots,
    }
}

/// The same for an engine's settings: bytes of the paged layers, bytes of those with a window, bytes of a paged
/// block and the number of snapshots.
pub(crate) fn shares(
    config: &EngineConfig,
    model: &ModelConfig,
    (ranks, step): (usize, usize),
    bytes: u64,
    prefix_ratio: f32,
) -> (u64, u64, u64, usize) {
    let requests = config.max_concurrency.clamp(1, 64);
    let shape = (config.block_size, ranks.max(1));
    let split = caches(
        &model.hy4,
        shape,
        (requests, step),
        bytes,
        |of_snapshot, of_block, free| {
            let min_kv = target_min_kv_bytes(config, model, of_block, free);
            let (enabled, ratio) = (config.enable_prefix_cache, prefix_ratio);
            compute_unified_prefix_state_slots(enabled, of_snapshot, free, requests, min_kv, ratio)
                .0
        },
    );
    let Hy4Caches {
        paged_bytes,
        window_bytes,
        block_bytes,
        snapshots,
    } = split;
    (paged_bytes, window_bytes, block_bytes, snapshots)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn text() -> Value {
        let kinds: Vec<&str> = (0..42)
            .map(|l| {
                if l == 0 || l % 4 == 1 {
                    "deepseek_sparse_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect();
        let row = |a: i64| (0..8).map(|h| a + h).collect::<Vec<_>>();
        json!({
            "layer_types": kinds, "num_attention_heads": 32, "swa_num_attention_heads": 64,
            "routed_scaling_factor": 3.998, "swiglu_limit": 10.0, "engram_layer_ids": [2, 12],
            "engram_max_ngram_size": 3, "engram_n_head_per_ngram": 8, "engram_n_embed_per_ngram": 768,
            "engram_pad_id": 120002,
            "engram_layer_head_vocab_sizes": {"12": [row(300), row(400)], "2": [row(100), row(200)]},
            "rope_parameters": {
                "deepseek_sparse_attention": {"rope_theta": 10000000},
                "sliding_attention": {"rope_theta": 10000}
            }
        })
    }

    #[test]
    fn layers_heads_and_thetas_follow_the_config() {
        let c = Hy4Config::from_json(&text(), &text(), 42);
        assert_eq!((c.sparse_layers(), c.window_layers()), (12, 30));
        assert!(c.is_sparse(0) && c.is_sparse(1) && !c.is_sparse(2) && c.is_sparse(41));
        assert_eq!((c.heads(1), c.heads(2)), (32, 64));
        assert_eq!((c.sparse_theta, c.window_theta), (1e7, 1e4));
        assert_eq!(c.routed_scale, 3.998);
        assert_eq!(c.kv_row(), 576);
    }

    #[test]
    fn the_table_is_ordered_by_layer_and_counts_from_zero() {
        let n = Hy4Config::from_json(&text(), &text(), 42).ngram;
        assert_eq!(n.layers, [1, 11]);
        assert_eq!((n.heads(), n.row_dim), (16, 96));
        assert_eq!(
            (n.buckets[0][0], n.buckets[0][8], n.buckets[1][15]),
            (100, 200, 407)
        );
        assert_eq!(n.rows(), (100 + 200 + 300 + 400) * 8 + 4 * 28);
    }

    #[test]
    fn cache_bytes() {
        let c = Hy4Config::from_json(&text(), &text(), 42);
        assert_eq!(c.row_bytes(), 512 + 8 * 4 + 64 * 2);
        // A key of 128 in FP16, a quarter of 128 bytes and two scales.
        assert_eq!(c.token_bytes(), 12 * (672 + 256 + 34));
        assert_eq!(c.window_token_bytes(), 30 * 672);
    }

    #[test]
    fn snapshots_and_running_requests_have_their_window_blocks() {
        let c = Hy4Config::from_json(&text(), &text(), 42);
        // A window of 512, 64 tokens behind it, and a block cut at each end.
        assert_eq!(c.window_tail(16), 38);
        let caches = caches(&c, (16, 4), (8, 4096), 5 << 30, |of_snapshot, _, free| {
            assert_eq!(of_snapshot, 38 * 16 * 30 * 672 / 4);
            assert!(free < 5 << 30 && free > 4 << 30);
            64
        });
        assert_eq!(caches.snapshots, 64);
        for (requests, wanted) in [(1, 128), (8, 128), (64, 256)] {
            let many = super::caches(&c, (16, 4), (requests, 4096), 5 << 30, |_, _, _| 2048);
            assert_eq!(many.snapshots, wanted);
        }
        assert_eq!(caches.paged_bytes + caches.window_bytes, 5 << 30);
        assert_eq!(caches.block_bytes, 16 * 11_544 / 4);
        // Room for more than twice the context that a row in all layers would leave.
        let tokens = caches.paged_bytes / caches.block_bytes * 16;
        let before = (5u64 << 30) / (16 * (11_544 + 20_160) / 4) * 16;
        assert!(
            tokens as f64 > 2.4 * before as f64,
            "{tokens} against {before}"
        );
    }

    #[test]
    fn the_drafters_settings_are_beside_the_models() {
        let root = serde_json::json!({
            "dfly_target_kv_layers": [25, 29, 33, 37, 41],
            "dfly_intermediate_size": 9216,
            "dfly_mask_token_id": 120009,
            "text_config": text(),
        });
        let c = Hy4Config::from_json(&root, &root["text_config"], 42);
        assert_eq!(c.draft_layers, [25, 29, 33, 37, 41]);
        assert!(c.draft_layers.iter().all(|&l| c.is_sparse(l)));
        assert_eq!((c.draft_inner, c.draft_mask), (9216, 120009));
    }
}
