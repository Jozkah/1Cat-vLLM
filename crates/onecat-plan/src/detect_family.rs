// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Which model family a config.json names.

use crate::ModelFamily;

pub(crate) fn detect_family(arch: &str, model_type: &str, num_experts: usize) -> ModelFamily {
    let a = arch.to_ascii_lowercase();
    let m = model_type.to_ascii_lowercase();
    if a.contains("mistral5")
        || m.contains("mistral5")
        || a.contains("nemochonk")
        || m.contains("nemochonk")
    {
        ModelFamily::Mistral5
    } else if a.contains("gemma4") || m.contains("gemma4") {
        ModelFamily::Gemma4
    } else if a.contains("muse_glimmer")
        || a.contains("museglimmer")
        || m.contains("muse_glimmer")
        || m.contains("museglimmer")
    {
        ModelFamily::MuseGlimmer
    } else if a.contains("qwen4")
        || m.contains("qwen4")
        || ((a.contains("qwen3_5")
            || a.contains("qwen3_6")
            || m.contains("qwen3_5")
            || m.contains("qwen3_6"))
            && num_experts > 0)
    {
        ModelFamily::Qwen4Moe
    } else if a.contains("hyv4flash") || m.contains("hy_v4_flash") {
        ModelFamily::HyV4Flash
    } else if a.contains("glm_loop") || a.contains("glmloop") || m.contains("glm_loop") {
        ModelFamily::GlmLoop
    } else if a.contains("deepseek") || m.contains("deepseek") {
        ModelFamily::DeepseekV41
    } else if a.contains("inkling") || m.contains("inkling") {
        ModelFamily::Inkling2
    } else {
        ModelFamily::Qwen35Dense
    }
}
