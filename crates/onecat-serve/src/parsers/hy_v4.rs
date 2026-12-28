// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Hy4.1 writes thinking and tool calls with the tags of GLM, each with `:opensource` before its `>`, and
//! puts `<tool_calls>` around a turn's calls. This takes the suffix and the outer pair away, so that the
//! parsers for the plain tags read the rest.

use super::reasoning::partial_tag_overlap;

const TAGS: [(&str, &str); 12] = [
    ("<think:opensource>", "<think>"),
    ("</think:opensource>", "</think>"),
    ("<tool_calls:opensource>", ""),
    ("</tool_calls:opensource>", ""),
    ("<tool_call:opensource>", "<tool_call>"),
    ("</tool_call:opensource>", "</tool_call>"),
    ("<arg_key:opensource>", "<arg_key>"),
    ("</arg_key:opensource>", "</arg_key>"),
    ("<arg_value:opensource>", "<arg_value>"),
    ("</arg_value:opensource>", "</arg_value>"),
    ("<tool_response:opensource>", "<tool_response>"),
    ("</tool_response:opensource>", "</tool_response>"),
];

/// Rewrites the tags of a stream of text. What could still become a tag is held back.
#[derive(Default)]
pub(super) struct PlainTags {
    held: String,
}

impl PlainTags {
    pub(super) fn push(&mut self, delta: &str) -> String {
        self.held.push_str(delta);
        let mut out = String::with_capacity(self.held.len());
        let mut rest = self.held.as_str();
        while let Some(at) = rest.find('<') {
            out.push_str(&rest[..at]);
            rest = &rest[at..];
            if let Some((tag, plain)) = TAGS.iter().find(|(tag, _)| rest.starts_with(tag)) {
                out.push_str(plain);
                rest = &rest[tag.len()..];
            } else if TAGS
                .iter()
                .any(|(tag, _)| partial_tag_overlap(rest, tag) == rest.len())
            {
                break;
            } else {
                out.push('<');
                rest = &rest[1..];
            }
        }
        if !rest.starts_with('<') {
            out.push_str(rest);
            rest = "";
        }
        self.held = rest.to_string();
        out
    }

    /// The rest, which turned out to be no tag.
    pub(super) fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{OutputStreamParser, ParsedEvent, ParserFamily, parse_complete};
    use super::*;

    const ANSWER: &str = "<think:opensource>Two < three.</think:opensource>I look.\
        <tool_calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource>\
        <arg_value:opensource>Lisbon <b></arg_value:opensource></tool_call:opensource>\
        </tool_calls:opensource>";

    #[test]
    fn tags_lose_their_suffix_wherever_the_stream_is_cut() {
        let plain = "<think>Two < three.</think>I look.<tool_call>weather<arg_key>city</arg_key>\
            <arg_value>Lisbon <b></arg_value></tool_call>";
        for size in [1, 2, 5, 17, 400] {
            let (mut tags, mut out) = (PlainTags::default(), String::new());
            for part in ANSWER.as_bytes().chunks(size) {
                out.push_str(&tags.push(std::str::from_utf8(part).unwrap()));
            }
            out.push_str(&tags.finish());
            assert_eq!(out, plain, "pieces of {size}");
        }
        let mut tags = PlainTags::default();
        assert_eq!(tags.push("1 <th"), "1 ");
        assert_eq!(tags.push("e"), "<the");
        assert_eq!(tags.push(" <think:open"), " ");
        assert_eq!(tags.finish(), "<think:open");
    }

    #[test]
    fn a_turn_with_thinking_and_a_call() {
        let whole = parse_complete(ParserFamily::HyV4, ANSWER, false, true, true);
        assert_eq!(whole.reasoning.as_deref(), Some("Two < three."));
        assert_eq!(whole.content, "I look.");
        assert_eq!(whole.tool_calls.len(), 1);
        assert_eq!(whole.tool_calls[0].name, "weather");
        assert_eq!(whole.tool_calls[0].arguments, r#"{"city":"Lisbon <b>"}"#);
    }

    #[test]
    fn a_cut_answer_keeps_what_looked_like_a_tag() {
        let mut p = OutputStreamParser::new(ParserFamily::HyV4, false, true, true);
        let mut events = p.push("a <thi");
        events.extend(p.finish_truncated());
        let text: String = events
            .into_iter()
            .map(|e| match e {
                ParsedEvent::Content(c) => c,
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(text, "a <thi");
    }
}
