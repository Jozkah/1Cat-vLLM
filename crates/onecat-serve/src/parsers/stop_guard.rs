// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Where each family's reasoning lies in the raw text, so that stop strings only end the answer.

use onecat_engine::request::ReasoningStopGuard;

use super::ParserFamily;

impl ParserFamily {
    /// Where this family's reasoning opens and closes in the raw text, for stop strings that must
    /// only end the answer. `implicit_thinking`: the prompt already opened it.
    pub fn guard(
        self,
        parse_reasoning: bool,
        implicit_thinking: bool,
    ) -> Option<ReasoningStopGuard> {
        let (start, ends, reopens): (_, &'static [&'static str], _) = match self {
            Self::MuseGlimmer => ("to=self<|message|>", &["<|eom|>", "<|eot|>"], true),
            Self::Mistral5 if implicit_thinking => ("[THINK]", &["[/THINK]", "[TOOL_CALLS]"], true),
            Self::Mistral5 => ("[THINK]", &["[/THINK]"], true),
            Self::Qwen | Self::Qwen4 | Self::Generic if implicit_thinking => {
                ("<think>", &["</think>", "<tool_call>"], false)
            }
            Self::Qwen
            | Self::Qwen4
            | Self::Generic
            | Self::DeepSeekV41
            | Self::DeepSeekV32
            | Self::Glm => ("<think>", &["</think>"], false),
            Self::Inkling2 | Self::Gemma4 => return None,
        };
        parse_reasoning.then_some(ReasoningStopGuard {
            start,
            ends,
            opened: implicit_thinking && self != Self::MuseGlimmer,
            reopens,
        })
    }
}
