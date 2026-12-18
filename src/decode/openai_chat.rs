// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified by Phantom: from Switchyard's
// crates/switchyard-translation/src/codecs/openai_chat/buffered.rs, kept the
// request half of `decode_request` and its helpers `role_from_openai`,
// `decode_openai_content`, `decode_openai_tool_call`, `parse_arguments`,
// `prepend_openai_reasoning_blocks` and `is_empty_text_only`. Sampling, output,
// reasoning settings, tools and preservation are not read. System and
// developer messages are dropped instead of kept as instructions. Images,
// audio and files become `ContentBlock::Media` with no payload, and reasoning
// becomes `ContentBlock::Reasoning` with no text.

//! Reads an OpenAI Chat Completions body (`{"messages": [...]}`).

use serde_json::{Map, Value, json};

use super::{
    DecodeError, generated_id, invalid_type, is_known_role_name, object, string_value,
    unsupported_role,
};
use crate::conversation::{
    ContentBlock, Conversation, Format, Message, Role, ToolCall, ToolResult, ToolResultOrigin,
};

#[derive(PartialEq)]
enum ChatRole {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

pub(super) fn decode(body: &Value) -> Result<Conversation, DecodeError> {
    let body = object(body, "$")?;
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
        let role = role_from_openai(
            message.get("role").and_then(Value::as_str),
            &format!("$.messages[{index}].role"),
        )?;
        let mut content = decode_openai_content(message.get("content").unwrap_or(&Value::Null));
        prepend_reasoning(&mut content, message);
        if role == ChatRole::Assistant
            && let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array)
        {
            if is_empty_text_only(&content) {
                content.clear();
            }
            for tool_call in tool_calls {
                generated += 1;
                if let Some(call) = decode_openai_tool_call(tool_call, generated) {
                    content.push(ContentBlock::ToolCall(call));
                }
            }
        }
        match role {
            ChatRole::Tool => {
                // Text parts only: a refusal part stays out of the tool result.
                let text = content
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let tool_call_id = message
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                conversation.messages.push(Message {
                    role: Role::User,
                    content: vec![ContentBlock::ToolResult(ToolResult {
                        tool_call_id,
                        content: vec![ContentBlock::Text { text }],
                        is_error: message.get("is_error").and_then(Value::as_bool),
                        origin: ToolResultOrigin::AgentDefinedTool,
                    })],
                });
            }
            ChatRole::System | ChatRole::Developer => {}
            ChatRole::User => conversation.messages.push(Message {
                role: Role::User,
                content,
            }),
            ChatRole::Assistant => conversation.messages.push(Message {
                role: Role::Assistant,
                content,
            }),
        }
    }
    Ok(conversation)
}

fn role_from_openai(role: Option<&str>, path: &str) -> Result<ChatRole, DecodeError> {
    match role {
        Some("system") => Ok(ChatRole::System),
        Some("developer") => Ok(ChatRole::Developer),
        Some("assistant") => Ok(ChatRole::Assistant),
        Some("tool") => Ok(ChatRole::Tool),
        None => Ok(ChatRole::User),
        Some(other) if is_known_role_name(other) => Ok(ChatRole::User),
        Some(other) => Err(unsupported_role(path, other)),
    }
}

fn decode_openai_content(content: &Value) -> Vec<ContentBlock> {
    match content {
        Value::Null => vec![ContentBlock::Text {
            text: String::new(),
        }],
        Value::String(text) => vec![ContentBlock::Text { text: text.clone() }],
        Value::Array(blocks) => {
            let mut content = Vec::new();
            for block in blocks {
                let Some(block) = block.as_object() else {
                    continue;
                };
                match block.get("type").and_then(Value::as_str) {
                    Some("text") | Some("input_text") | Some("output_text") => {
                        content.push(ContentBlock::Text {
                            text: block
                                .get("text")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                        });
                    }
                    Some("refusal") => {
                        content.push(ContentBlock::Refusal {
                            text: block
                                .get("refusal")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                        });
                    }
                    Some("image_url") | Some("input_image") | Some("input_audio")
                    | Some("file") | Some("input_file") => content.push(ContentBlock::Media),
                    _ => content.push(ContentBlock::Unknown {
                        format: Format::OpenAiChat,
                        raw: block.clone(),
                    }),
                }
            }
            if content.is_empty() {
                vec![ContentBlock::Text {
                    text: String::new(),
                }]
            } else {
                content
            }
        }
        other => vec![ContentBlock::Text {
            text: string_value(other).unwrap_or_default(),
        }],
    }
}

fn prepend_reasoning(content: &mut Vec<ContentBlock>, message: &Map<String, Value>) {
    let has_details = message
        .get("reasoning_details")
        .and_then(Value::as_array)
        .is_some_and(|details| !details.is_empty());
    let has_text = ["reasoning_content", "reasoning"].iter().any(|key| {
        message
            .get(*key)
            .and_then(Value::as_str)
            .is_some_and(|text| !text.is_empty())
    });
    if has_details || has_text {
        content.insert(0, ContentBlock::Reasoning);
    }
}

fn is_empty_text_only(content: &[ContentBlock]) -> bool {
    matches!(content, [ContentBlock::Text { text }] if text.is_empty())
}

fn decode_openai_tool_call(tool_call: &Value, counter: usize) -> Option<ToolCall> {
    let tool_call = tool_call.as_object()?;
    let function = tool_call
        .get("function")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let id = tool_call
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| generated_id(counter));
    let custom = tool_call.get("custom").and_then(Value::as_object);
    let arguments = match custom {
        Some(custom) => json!({
            "input": custom.get("input").and_then(Value::as_str).unwrap_or_default()
        }),
        None => function
            .get("arguments")
            .map(parse_arguments)
            .unwrap_or_else(|| json!({})),
    };
    let name = custom
        .unwrap_or(&function)
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    Some(ToolCall {
        id,
        name,
        arguments,
    })
}

fn parse_arguments(value: &Value) -> Value {
    match value {
        Value::String(text) => serde_json::from_str(text).unwrap_or_else(|_| json!({"raw": text})),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tool_message_becomes_a_user_tool_result() {
        let body = json!({"messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "Fix the build"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
        ]});
        let conversation = decode(&body).unwrap();
        assert_eq!(conversation.messages.len(), 3);
        assert_eq!(
            conversation.messages[1].content,
            vec![ContentBlock::ToolCall(ToolCall {
                id: "c1".into(),
                name: "bash".into(),
                arguments: json!({"command": "ls"}),
            })]
        );
        assert_eq!(
            conversation.messages[2],
            Message {
                role: Role::User,
                content: vec![ContentBlock::ToolResult(ToolResult {
                    tool_call_id: "c1".into(),
                    content: vec![ContentBlock::Text {
                        text: "a\nb".into()
                    }],
                    is_error: None,
                    origin: ToolResultOrigin::AgentDefinedTool,
                })],
            }
        );
    }

    #[test]
    fn a_call_without_an_id_gets_a_generated_one() {
        let body = json!({"messages": [
            {"role": "assistant", "tool_calls": [{"function": {"name": "bash"}}, {"function": {"name": "read"}}]}
        ]});
        let conversation = decode(&body).unwrap();
        let ids: Vec<_> = conversation.messages[0]
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::ToolCall(call) => Some(call.id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(ids, ["sw_00000001", "sw_00000002"]);
    }

    #[test]
    fn an_unknown_role_is_rejected_and_a_bad_messages_field_too() {
        let robot = decode(&json!({"messages": [{"role": "robot", "content": "hi"}]})).unwrap_err();
        assert_eq!(
            robot.to_string(),
            "Invalid value: \"robot\". Supported message roles are system, developer, user, \
             assistant, tool, function. at $.messages[0].role"
        );
        assert!(decode(&json!({"messages": "hi"})).is_err());
        assert!(decode(&json!("hi")).is_err());
        assert!(decode(&json!({"messages": [{"role": "function", "content": "hi"}]})).is_ok());
    }
}
