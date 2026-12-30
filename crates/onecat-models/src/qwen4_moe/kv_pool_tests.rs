// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use onecat_plan::HostKvTierMode;

use super::*;

#[test]
fn the_draft_layers_kv_shrinks_only_behind_a_host_backed_pool() {
    use KvCodecKind::{Fp16, Int8PerTokenHead};
    assert_eq!(mtp_kv_codec(Fp16, 2, true), Int8PerTokenHead);
    assert_eq!(mtp_kv_codec(Fp16, 2, false), Fp16);
    assert_eq!(mtp_kv_codec(Fp16, 1, true), Fp16);
    assert_eq!(mtp_kv_codec(Int8PerTokenHead, 2, true), Int8PerTokenHead);
}

/// Qwen 3.8 Flash-Next on four V100-32GB with 120 GB of host RAM: the GPUs bound the pool.
#[test]
fn the_smaller_draft_kv_enlarges_a_pool_that_the_gpus_bound() {
    let host_kv = HostKvPlan {
        mode: HostKvTierMode::UnifiedActiveSparse,
        active_host_bytes_per_rank: 24_159_191_040,
        total_virtual_blocks: 245_760,
        ..HostKvPlan::default()
    };
    let blocks = |draft: KvCodecKind| {
        let page = compact_kv_page_bytes(16, 1, 256, draft);
        compute_qwen4_tiered_kv_geometry(
            &host_kv,
            3_331 << 20,
            30_000,
            12,
            16,
            compact_kv_page_bytes(16, 1, 256, KvCodecKind::Fp16),
            2,
            4 * 128 * 2,
            1,
            page / 2,
            None,
        )
        .unwrap()
        .0
    };
    let (fp16, int8) = (
        blocks(KvCodecKind::Fp16),
        blocks(KvCodecKind::Int8PerTokenHead),
    );
    assert!(int8 * 100 > fp16 * 122, "{fp16} to {int8} blocks");
}

/// Flash-Next again, slots a rank: the draft layer keeps a slot for each of the target's.
#[test]
fn a_tiered_draft_grows_with_the_slots_that_are_lent() {
    let data = 16 * 256 * 2 * 2;
    let page = compact_kv_page_bytes(16, 1, 256, KvCodecKind::Fp16);
    let grow = |draft_hot, least| {
        let pool = (240_000, 12_192, draft_hot);
        grow_by_lent(pool, 2, 12, (data, page, page), (676 << 20, least))
    };
    let ((total, hot, draft_hot), lent) = grow(12_192, 512).unwrap();
    assert_eq!((total, draft_hot), (240_000, hot));
    assert!(hot > 12_192 && lent.first >= 512 && 2 * (lent.first + lent.count) <= hot);
    let ((_, alone, resident), _) = grow(0, 512).unwrap();
    assert!(alone >= hot && resident == 0);
    assert_eq!(grow(12_192, lent.first + 1), None);
}
