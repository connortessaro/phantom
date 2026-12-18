// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified by Phantom: from Switchyard's
// crates/switchyard-translation/src/codecs/anthropic/buffered.rs, kept the
// request half of `decode_request` and its helpers `decode_anthropic_system`
// (only to reject the same bodies), `decode_anthropic_content`,
// `decode_anthropic_content_block`, `decode_tool_result_content` and
// `decode_anthropic_output_format` (only to reject the same bodies), plus
// `desanitize_anthropic_tool_use_id` from util.rs. Sampling, output, thinking
// settings, tools and preservation are not read. Images and documents become
// `ContentBlock::Media` and thinking becomes `ContentBlock::Reasoning`, with no
// payload.

//! Reads an Anthropic Messages body (`{"messages": [...]}`).

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use serde_json::{Map, Value, json};

use super::{
    DecodeError, generated_id, invalid_type, invalid_value, is_known_role_name, json_string,
    object, string_value, unsupported_role,
};
use crate::conversation::{
    ContentBlock, Conversation, Format, Message, Role, ToolCall, ToolResult, ToolResultOrigin,
};

const ENCODED_TOOL_ID_PREFIX: &str = "sy64_";

pub(super) fn decode(body: &Value) -> Result<Conversation, DecodeError> {
    let body = object(body, "$")?;
    check_fields_the_router_skips(body)?;
    let mut conversation = Conversation::default();
    let Some(messages) = body.get("messages") else {
        return Ok(conversation);
    };
    let messages = messages
        .as_array()
        .ok_or_else(|| invalid_type("$.messages", "array"))?;
    let mut generated = 0;
    for (index, message) in messages.iter().enumerate() {
        let Some(message) = message.as_object() else {
            continue;
        };
        // Anthropic defines only `user` and `assistant`.
        let role = match message.get("role").and_then(Value::as_str) {
            Some("assistant") => Role::Assistant,
            None => Role::User,
            Some(other) if is_known_role_name(other) => Role::User,
            Some(other) => {
                return Err(unsupported_role(format!("$.messages[{index}].role"), other));
            }
        };
        generated += 1;
        let content = decode_anthropic_content(
            message
                .get("content")
                .unwrap_or(&Value::String(String::new())),
            generated,
        );
        conversation.messages.push(Message { role, content });
    }
    Ok(conversation)
}

fn check_fields_the_router_skips(body: &Map<String, Value>) -> Result<(), DecodeError> {
    if body
        .get("fallback_credit_token")
        .is_some_and(|value| !value.is_null())
        && body.get("fallbacks").is_some_and(|value| !value.is_null())
    {
        return Err(invalid_value(
            "$.fallback_credit_token",
            "fallback_credit_token cannot be combined with fallbacks",
        ));
    }
    if body
        .get("max_tokens")
        .is_some_and(|value| value.as_u64().is_none())
    {
        return Err(invalid_value(
            "$.max_tokens",
            "expected a non-negative integer",
        ));
    }
    if let Some(system) = body.get("system")
        && !matches!(system, Value::String(_) | Value::Null | Value::Array(_))
    {
        return Err(invalid_type("$.system", "string or array of text blocks"));
    }
    Ok(())
}

fn decode_anthropic_content(value: &Value, counter: usize) -> Vec<ContentBlock> {
    match value {
        Value::String(text) => vec![ContentBlock::Text { text: text.clone() }],
        Value::Null => vec![ContentBlock::Text {
            text: String::new(),
        }],
        Value::Array(blocks) => {
            let mut content = Vec::new();
            for (index, block) in blocks.iter().enumerate() {
                let Some(block) = block.as_object() else {
                    continue;
                };
                content.extend(decode_anthropic_content_block(block, counter + index));
            }
            if content.is_empty() {
                content.push(ContentBlock::Text {
                    text: String::new(),
                });
            }
            content
        }
        other => vec![ContentBlock::Text {
            text: string_value(other).unwrap_or_default(),
        }],
    }
}

fn decode_anthropic_content_block(block: &Map<String, Value>, counter: usize) -> Vec<ContentBlock> {
    match block.get("type").and_then(Value::as_str) {
        Some("text") => vec![ContentBlock::Text {
            text: block
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
        }],
        Some("thinking") => vec![ContentBlock::Reasoning],
        Some("tool_use") => vec![ContentBlock::ToolCall(ToolCall {
            id: block
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .map(decode_tool_id)
                .unwrap_or_else(|| generated_id(counter)),
            name: block
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            arguments: block.get("input").cloned().unwrap_or_else(|| json!({})),
        })],
        Some("tool_result") => vec![ContentBlock::ToolResult(ToolResult {
            tool_call_id: block
                .get("tool_use_id")
                .and_then(Value::as_str)
                .map(decode_tool_id)
                .unwrap_or_default(),
            content: decode_tool_result_content(block.get("content").unwrap_or(&Value::Null)),
            is_error: block.get("is_error").and_then(Value::as_bool),
            origin: ToolResultOrigin::AgentDefinedTool,
        })],
        Some("image") | Some("input_file") | Some("file") | Some("document") => {
            vec![ContentBlock::Media]
        }
        Some("input_image") | Some("image_url") => vec![ContentBlock::Media],
        _ => vec![ContentBlock::Unknown {
            format: Format::AnthropicMessages,
            raw: Value::Object(block.clone()),
        }],
    }
}

fn decode_tool_result_content(value: &Value) -> Vec<ContentBlock> {
    match value {
        Value::String(text) => vec![ContentBlock::Text { text: text.clone() }],
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(Value::as_object)
            .map(|block| match block.get("type").and_then(Value::as_str) {
                Some("text") => ContentBlock::Text {
                    text: block
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                },
                Some("image") | Some("document") => ContentBlock::Media,
                _ => ContentBlock::Unknown {
                    format: Format::AnthropicMessages,
                    raw: Value::Object(block.clone()),
                },
            })
            .collect(),
        Value::Null => vec![ContentBlock::Text {
            text: String::new(),
        }],
        other => vec![ContentBlock::Text {
            text: json_string(other),
        }],
    }
}

fn decode_tool_id(encoded: &str) -> String {
    let Some(payload) = encoded.strip_prefix(ENCODED_TOOL_ID_PREFIX) else {
        return encoded.to_string();
    };
    URL_SAFE_NO_PAD
        .decode(payload)
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .unwrap_or_else(|| encoded.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_use_and_tool_result_blocks_keep_their_ids_and_error_flag() {
        let body = json!({"messages": [
            {"role": "user", "content": "Fix the build"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "make"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": true, "content": [{"type": "text", "text": "boom"}]}
            ]}
        ]});
        let conversation = decode(&body).unwrap();
        assert_eq!(conversation.messages.len(), 3);
        assert_eq!(conversation.messages[1].content[0], ContentBlock::Reasoning);
        assert_eq!(
            conversation.messages[2].content[0],
            ContentBlock::ToolResult(ToolResult {
                tool_call_id: "toolu_1".into(),
                content: vec![ContentBlock::Text {
                    text: "boom".into()
                }],
                is_error: Some(true),
                origin: ToolResultOrigin::AgentDefinedTool,
            })
        );
    }

    #[test]
    fn encoded_tool_ids_are_restored() {
        assert_eq!(decode_tool_id("sy64_Y2FsbC4x"), "call.1");
        assert_eq!(decode_tool_id("toolu_1"), "toolu_1");
        assert_eq!(decode_tool_id("sy64_!!"), "sy64_!!");
    }

    #[test]
    fn bodies_switchyard_rejects_are_rejected() {
        assert!(decode(&json!({"messages": [{"role": "robot", "content": "hi"}]})).is_err());
        assert!(decode(&json!({"max_tokens": -1, "messages": []})).is_err());
        assert!(decode(&json!({"messages": {}})).is_err());
    }
}
