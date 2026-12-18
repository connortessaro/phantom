// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified by Phantom: the helpers below come from Switchyard's
// crates/switchyard-translation/src/util.rs (`object`, `string_value`,
// `stable_id`, `json_string`), codecs/common.rs (`is_known_role_name`) and
// error.rs (`unsupported_role`). Switchyard's translation policy is fixed here at
// its default (keep unknown fields, allow lossy conversion, generate missing
// ids as `sw_00000001`), so the policy type is gone, and so are the lossy
// diagnostics nothing read. `unsupported_role` also lists `function`, a role
// `is_known_role_name` accepts.

//! Turns a request body into a [`Conversation`].
//!
//! Each format has its own file. They keep only what the router reads: the
//! messages, their roles, text, tool calls and tool results. A body Switchyard
//! would reject (an unknown role, a wrong type) is rejected here too, with the
//! same reason.

mod anthropic_messages;
mod openai_chat;
mod openai_responses;

use std::fmt;

use serde_json::{Map, Value};

use crate::compaction::has_compaction;
use crate::conversation::{Conversation, Format};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeError {
    pub path: String,
    pub message: String,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} at {}", self.message, self.path)
    }
}

impl std::error::Error for DecodeError {}

pub fn decode(format: Format, body: &Value) -> Result<Conversation, DecodeError> {
    let mut conversation = match format {
        Format::OpenAiChat => openai_chat::decode(body)?,
        Format::OpenAiResponses => openai_responses::decode(body)?,
        Format::AnthropicMessages => anthropic_messages::decode(body)?,
    };
    conversation.has_compaction = has_compaction(&conversation);
    Ok(conversation)
}

fn invalid_type(path: impl Into<String>, expected: &str) -> DecodeError {
    DecodeError {
        path: path.into(),
        message: format!("expected {expected}"),
    }
}

fn invalid_value(path: impl Into<String>, message: impl Into<String>) -> DecodeError {
    DecodeError {
        path: path.into(),
        message: message.into(),
    }
}

fn unsupported_role(path: impl Into<String>, value: &str) -> DecodeError {
    invalid_value(
        path,
        format!(
            "Invalid value: {value:?}. Supported message roles are \
             system, developer, user, assistant, tool, function."
        ),
    )
}

fn object<'a>(value: &'a Value, path: &str) -> Result<&'a Map<String, Value>, DecodeError> {
    value
        .as_object()
        .ok_or_else(|| invalid_type(path, "object"))
}

fn string_value(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Null => None,
        Value::Bool(value) => Some(if *value { "True" } else { "False" }.to_string()),
        other => Some(other.to_string()),
    }
}

fn json_string(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => serde_json::to_string(other).unwrap_or_else(|_| other.to_string()),
    }
}

fn generated_id(counter: usize) -> String {
    format!("sw_{counter:08}")
}

fn is_known_role_name(name: &str) -> bool {
    matches!(
        name,
        "system" | "developer" | "user" | "assistant" | "tool" | "function"
    )
}

fn text_from_blocks(content: &[crate::conversation::ContentBlock], separator: &str) -> String {
    use crate::conversation::ContentBlock;
    content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } | ContentBlock::Refusal { text } => Some(text.as_str()),
            ContentBlock::Unknown { raw, .. } => raw.as_str(),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join(separator)
}
