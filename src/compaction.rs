// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified by Phantom: from Switchyard's crates/switchyard-translation/src/compaction.rs,
// kept only the `has_compaction` half of `normalize_compaction` and
// `has_hermes_marker`. The `is_compaction` half (is this request itself a
// compaction?) and the Codex header check are gone: the stage router never
// reads them.

//! Spots a compaction summary in a conversation.
//!
//! When an agent's context overflows, the agent replaces the old turns with a
//! summary. The router treats that as a reason to use Frontier (see
//! `scoring.rs`), so it needs to know when a summary is in the history.

use crate::conversation::{ContentBlock, Conversation};

const HERMES_REPLAY: &str = "[still in progress \u{2014} this is the active request, restated after the compaction boundary";

pub fn has_compaction(conversation: &Conversation) -> bool {
    conversation
        .messages
        .iter()
        .flat_map(|message| &message.content)
        .any(|block| match block {
            ContentBlock::Text { text } => {
                let text = text.to_lowercase();
                text.contains("session is being continued") || has_hermes_marker(&text)
            }
            _ => false,
        })
}

fn has_hermes_marker(text: &str) -> bool {
    text.lines().any(|line| {
        let line = line.trim_start();
        line.starts_with("[context compaction \u{2014} reference only]")
            || line.starts_with(HERMES_REPLAY)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversation::{Message, Role, ToolResult, ToolResultOrigin};

    fn with(blocks: Vec<ContentBlock>) -> Conversation {
        Conversation {
            messages: vec![Message {
                role: Role::User,
                content: blocks,
            }],
            ..Conversation::default()
        }
    }

    #[test]
    fn finds_claude_code_and_hermes_markers() {
        for text in [
            "This session is being continued from a previous conversation.",
            "prior context\n[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] summary",
        ] {
            assert!(has_compaction(&with(vec![ContentBlock::Text {
                text: text.to_string()
            }])));
        }
    }

    #[test]
    fn ignores_plain_text_and_tool_results() {
        assert!(!has_compaction(&with(vec![ContentBlock::Text {
            text: "Fix the parser".to_string()
        }])));
        let result = ContentBlock::ToolResult(ToolResult {
            tool_call_id: String::new(),
            content: vec![ContentBlock::Text {
                text: "This session is being continued".to_string(),
            }],
            is_error: None,
            origin: ToolResultOrigin::AgentDefinedTool,
        });
        assert!(!has_compaction(&with(vec![result])));
    }
}
