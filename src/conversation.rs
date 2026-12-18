// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified by Phantom: cut down from Switchyard's crates/protocol/src/llm.rs
// (LlmRequest, Message, Role, ContentBlock, ToolCall, ToolResult) to the parts
// the router reads. Images, audio, files and reasoning keep no payload, tools,
// sampling, output and preservation fields are gone, and the Codex tool
// namespaces have their own field instead of living in a provider extension map.
// `Role` has no `Tool` variant: a `ToolResult` records which kind of tool
// produced it in its `origin` field. `ContentBlock::text` reads the text of a
// text or refusal block, and an unknown block keeps its JSON object.

//! A conversation as the router sees it, one type for all three request formats.
//!
//! The decoders in `decode/` turn an OpenAI Chat Completions, OpenAI Responses
//! or Anthropic Messages body into a [`Conversation`]. Everything after that
//! reads only this type. The formats still split a turn into messages in
//! different ways: Chat and Responses give each parallel tool result its own
//! message, Anthropic packs them into one, and Responses sends the agent's
//! text apart from its calls. Code that measures how long a conversation ran
//! counts turns, as `count_turns` in `tool_signals.rs` does.

use serde_json::{Map, Value};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Format {
    OpenAiChat,
    OpenAiResponses,
    AnthropicMessages,
}

impl Format {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "openai_chat" => Some(Self::OpenAiChat),
            "openai_responses" => Some(Self::OpenAiResponses),
            "anthropic_messages" => Some(Self::AnthropicMessages),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Conversation {
    pub messages: Vec<Message>,
    pub has_compaction: bool,
    pub tool_namespaces: Map<String, Value>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Role {
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

impl Message {
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            content: vec![ContentBlock::Text { text: text.into() }],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ContentBlock {
    Text {
        text: String,
    },
    Refusal {
        text: String,
    },
    Reasoning,
    Media,
    ToolCall(ToolCall),
    ToolResult(ToolResult),
    Unknown {
        format: Format,
        raw: Map<String, Value>,
    },
}

impl ContentBlock {
    /// The words a text or refusal block holds. Other blocks hold none.
    pub fn text(&self) -> Option<&str> {
        match self {
            Self::Text { text } | Self::Refusal { text } => Some(text),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolResult {
    pub tool_call_id: String,
    pub content: Vec<ContentBlock>,
    pub is_error: Option<bool>,
    pub origin: ToolResultOrigin,
}

/// Which kind of tool produced a [`ToolResult`]. `tool_signals.rs` reads the
/// two kinds differently.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ToolResultOrigin {
    /// A function or custom tool the agent defined. Its call is a
    /// [`ContentBlock::ToolCall`] with the same id.
    AgentDefinedTool,
    /// An OpenAI Responses built-in tool (`shell_call_output`,
    /// `apply_patch_call_output`). Its call stays a [`ContentBlock::Unknown`],
    /// and the decoder built the text and the failure flag from the item.
    ResponsesBuiltInTool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_text_and_refusal_blocks_hold_text() {
        let text = ContentBlock::Text {
            text: "Fixed".into(),
        };
        let refusal = ContentBlock::Refusal { text: "No".into() };
        assert_eq!((text.text(), refusal.text()), (Some("Fixed"), Some("No")));
        let unknown = ContentBlock::Unknown {
            format: Format::OpenAiResponses,
            raw: Map::from_iter([("text".to_string(), Value::from("unread"))]),
        };
        for block in [ContentBlock::Reasoning, ContentBlock::Media, unknown] {
            assert_eq!(block.text(), None, "{block:?}");
        }
    }
}
