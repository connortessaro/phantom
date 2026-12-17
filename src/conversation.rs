// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified by Phantom: cut down from Switchyard's crates/protocol/src/llm.rs
// (LlmRequest, Message, Role, ContentBlock, ToolCall, ToolResult) to the parts
// the router reads. Images, audio, files and reasoning keep no payload, tools,
// sampling, output and preservation fields are gone, and the Codex tool
// namespaces have their own field instead of living in a provider extension map.

//! A conversation as the router sees it, the same for all three request formats.
//!
//! The decoders in `decode/` turn an OpenAI Chat Completions, OpenAI Responses
//! or Anthropic Messages body into a [`Conversation`]. Everything after that
//! reads only this shape.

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
    Tool,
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
        raw: Value,
    },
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
}
