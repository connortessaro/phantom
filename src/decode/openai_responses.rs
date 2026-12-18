// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified by Phantom: from Switchyard's
// crates/switchyard-translation/src/codecs/responses/buffered.rs, kept the
// request half of `decode_request`, `decode_responses_input` and its helpers
// (`push_responses_non_tool_message`, `flush_unattached_responses_reasoning`,
// `flush_responses_tool_block`, `decode_responses_content`,
// `request_role_from_responses`), and from `decode_responses_tools` only the
// part that records Codex tool namespaces (with `qualified_tool_name` and
// `record_tool_namespace` from codex_namespaces.rs, and
// `is_responses_native_input_item` from util.rs). The pending lists that
// `decode_responses_input` passed between its helpers are now one
// `InputReader` struct. Sampling, output, reasoning settings, tool definitions,
// custom-tool bookkeeping and preservation are not read. The outputs of the
// built-in shell and apply_patch tools become tool results here
// (`shell_call_output`, `apply_patch_call_output`), with the text and failure
// flag Switchyard's libsy/src/algorithms/util/tool_signals.rs read from the
// raw items; Switchyard kept them as unknown blocks. They sit in user messages
// and carry `ToolResultOrigin::ResponsesBuiltInTool`.

//! Reads an OpenAI Responses body (`{"input": [...]}` or `{"input": "text"}`).
//!
//! Responses sends tool calls and their outputs as separate input items. The
//! reader groups them the way Switchyard does: the calls of one turn become
//! one assistant message, each output becomes its own user message holding a
//! tool result, and other messages that arrive while calls wait for their
//! outputs are placed after those outputs.

use serde_json::{Map, Value, json};

use super::{
    DecodeError, generated_id, invalid_type, invalid_value, is_known_role_name, json_string,
    object, string_value, text_from_blocks, unsupported_role,
};
use crate::conversation::{
    ContentBlock, Conversation, Format, Message, Role, ToolCall, ToolResult, ToolResultOrigin,
};

pub(super) fn decode(body: &Value) -> Result<Conversation, DecodeError> {
    let body = object(body, "$")?;
    // With `previous_response_id`, the provider holds the earlier turns, so a
    // tool output may answer a call that is not in this body.
    let stored_state = body
        .get("previous_response_id")
        .and_then(Value::as_str)
        .is_some_and(|id| !id.is_empty());
    let messages = decode_input(
        body.get("input").unwrap_or(&Value::String(String::new())),
        stored_state,
    )?;
    let mut tool_namespaces = Map::new();
    record_tool_namespaces(body.get("tools"), &mut tool_namespaces);
    // Codex can list its tools inside `input`, in an `additional_tools` item.
    if let Some(items) = body.get("input").and_then(Value::as_array) {
        for item in items {
            if let Some(item) = item.as_object()
                && item.get("type").and_then(Value::as_str) == Some("additional_tools")
                && let Some(tools) = item.get("tools").and_then(Value::as_array)
            {
                record_tool_namespaces(Some(&Value::Array(tools.clone())), &mut tool_namespaces);
            }
        }
    }
    Ok(Conversation {
        messages,
        has_compaction: false,
        tool_namespaces,
    })
}

#[derive(Default)]
struct InputReader {
    messages: Vec<Message>,
    pending_tool_calls: Vec<ToolCall>,
    pending_tool_outputs: Vec<ToolResult>,
    deferred_messages: Vec<Message>,
    pending_reasoning: Vec<ContentBlock>,
}

impl InputReader {
    fn push_non_tool_message(&mut self, message: Message) {
        if !self.pending_tool_calls.is_empty() && self.pending_tool_outputs.is_empty() {
            self.deferred_messages.push(message);
            return;
        }
        if !self.pending_tool_calls.is_empty() || !self.pending_tool_outputs.is_empty() {
            self.flush_tool_block();
        }
        self.messages.push(message);
    }

    fn flush_unattached_reasoning(&mut self) {
        if self.pending_reasoning.is_empty() || !self.pending_tool_calls.is_empty() {
            return;
        }
        let message = Message {
            role: Role::Assistant,
            content: std::mem::take(&mut self.pending_reasoning),
        };
        self.push_non_tool_message(message);
    }

    fn flush_tool_block(&mut self) {
        if !self.pending_tool_calls.is_empty() {
            let mut content = std::mem::take(&mut self.pending_reasoning);
            content.extend(
                std::mem::take(&mut self.pending_tool_calls)
                    .into_iter()
                    .map(ContentBlock::ToolCall),
            );
            self.messages.push(Message {
                role: Role::Assistant,
                content,
            });
        }
        for output in std::mem::take(&mut self.pending_tool_outputs) {
            self.messages.push(Message {
                role: Role::User,
                content: vec![ContentBlock::ToolResult(output)],
            });
        }
        self.messages.append(&mut self.deferred_messages);
    }
}

fn decode_input(value: &Value, stored_state: bool) -> Result<Vec<Message>, DecodeError> {
    let items = match value {
        Value::String(text) => return Ok(vec![Message::text(Role::User, text.as_str())]),
        Value::Array(items) => items,
        _ => return Err(invalid_type("$.input", "string or array")),
    };
    let mut reader = InputReader::default();
    for (index, item) in items.iter().enumerate() {
        let Some(item) = item.as_object() else {
            continue;
        };
        let item_type = match item.get("type") {
            Some(Value::String(item_type)) => Some(item_type.as_str()),
            Some(_) => return Err(invalid_type(format!("$.input[{index}].type"), "a string")),
            None => None,
        };
        let is_message = item_type == Some("message")
            || (item_type.is_none() && item.contains_key("role") && item.contains_key("content"));
        match item_type {
            _ if is_message => {
                let Some(role) = message_role(item, index)? else {
                    continue;
                };
                let mut content =
                    decode_responses_content(item.get("content").unwrap_or(&Value::Null));
                if role == Role::Assistant
                    && reader.pending_tool_calls.is_empty()
                    && !reader.pending_reasoning.is_empty()
                {
                    let mut merged = std::mem::take(&mut reader.pending_reasoning);
                    merged.append(&mut content);
                    content = merged;
                }
                if role != Role::Assistant {
                    reader.flush_unattached_reasoning();
                }
                reader.push_non_tool_message(Message { role, content });
            }
            Some("reasoning") => {
                if !reader.pending_tool_outputs.is_empty() {
                    reader.flush_tool_block();
                }
                reader.pending_reasoning.push(ContentBlock::Reasoning);
            }
            Some("function_call") => {
                if !reader.pending_tool_outputs.is_empty() {
                    reader.flush_tool_block();
                }
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let name = match item
                    .get("namespace")
                    .and_then(Value::as_str)
                    .filter(|namespace| !namespace.is_empty())
                {
                    Some(namespace) => qualified_tool_name(namespace, &name),
                    None => name,
                };
                reader.pending_tool_calls.push(ToolCall {
                    id: call_id(item, index),
                    name,
                    arguments: item.get("arguments").cloned().unwrap_or_else(|| json!({})),
                });
            }
            Some("function_call_output") | Some("custom_tool_call_output") => {
                let tool_call_id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let content = match item.get("output") {
                    Some(output @ Value::Array(_)) => decode_responses_content(output),
                    output => vec![ContentBlock::Text {
                        text: output.map(json_string).unwrap_or_default(),
                    }],
                };
                let answers_pending_call = reader
                    .pending_tool_calls
                    .iter()
                    .any(|call| call.id == tool_call_id);
                if !answers_pending_call && !stored_state {
                    let text = format!(
                        "Tool result {tool_call_id}: {}",
                        text_from_blocks(&content, " ")
                    );
                    reader.push_non_tool_message(Message::text(Role::User, text));
                    continue;
                }
                reader.pending_tool_outputs.push(ToolResult {
                    tool_call_id,
                    content,
                    is_error: None,
                    origin: ToolResultOrigin::AgentDefinedTool,
                });
            }
            Some("custom_tool_call") => {
                if !reader.pending_tool_outputs.is_empty() {
                    reader.flush_tool_block();
                }
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let input = item
                    .get("input")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                reader.pending_tool_calls.push(ToolCall {
                    id: call_id(item, index),
                    name,
                    arguments: json!({"input": input}),
                });
            }
            None => {
                return Err(invalid_value(
                    format!("$.input[{index}].type"),
                    "missing type discriminator on a non-message input item",
                ));
            }
            Some("additional_tools") => {}
            Some(kind @ ("shell_call_output" | "apply_patch_call_output")) => {
                let output = if kind == "shell_call_output" {
                    shell_call_output(item)
                } else {
                    apply_patch_call_output(item)
                };
                reader.flush_unattached_reasoning();
                reader.push_non_tool_message(Message {
                    role: Role::User,
                    content: vec![ContentBlock::ToolResult(output)],
                });
            }
            Some(other) => {
                let role = match other {
                    "shell_call"
                    | "apply_patch_call"
                    | "computer_call"
                    | "image_generation_call" => Role::Assistant,
                    _ => Role::User,
                };
                let message = Message {
                    role,
                    content: vec![ContentBlock::Unknown {
                        format: Format::OpenAiResponses,
                        raw: Value::Object(item.clone()),
                    }],
                };
                reader.flush_unattached_reasoning();
                reader.push_non_tool_message(message);
            }
        }
    }
    if !reader.pending_tool_calls.is_empty() || !reader.pending_tool_outputs.is_empty() {
        reader.flush_tool_block();
    }
    if !reader.pending_reasoning.is_empty() {
        reader.messages.push(Message {
            role: Role::Assistant,
            content: reader.pending_reasoning,
        });
    }
    Ok(reader.messages)
}

fn message_role(item: &Map<String, Value>, index: usize) -> Result<Option<Role>, DecodeError> {
    let role = match item.get("role").and_then(Value::as_str) {
        Some("assistant") => Some(Role::Assistant),
        Some("system") | Some("developer") => None,
        None => Some(Role::User),
        Some(other) if is_known_role_name(other) => Some(Role::User),
        Some(other) => return Err(unsupported_role(format!("$.input[{index}].role"), other)),
    };
    let content = item.get("content").unwrap_or(&Value::Null);
    let native_message = "native Responses items must be top-level input items";
    if is_native_input_item(content) {
        return Err(invalid_value(
            format!("$.input[{index}].content.type"),
            native_message,
        ));
    }
    if let Some(position) = content
        .as_array()
        .and_then(|blocks| blocks.iter().position(is_native_input_item))
    {
        return Err(invalid_value(
            format!("$.input[{index}].content[{position}].type"),
            native_message,
        ));
    }
    Ok(role)
}

fn shell_call_output(item: &Map<String, Value>) -> ToolResult {
    let mut texts = Vec::new();
    let mut is_error = false;
    for output in item
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        for field in ["stdout", "stderr"] {
            if let Some(text) = output.get(field).and_then(Value::as_str)
                && !text.is_empty()
            {
                texts.push(text);
            }
        }
        let Some(outcome) = output.get("outcome") else {
            continue;
        };
        match outcome.get("type").and_then(Value::as_str) {
            Some("timeout") => is_error = true,
            Some("exit")
                if outcome
                    .get("exit_code")
                    .and_then(Value::as_i64)
                    .is_some_and(|code| code != 0) =>
            {
                texts.push("returned non-zero");
                is_error |= output
                    .get("stderr")
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.trim().is_empty());
            }
            _ => {}
        }
    }
    ToolResult {
        tool_call_id: string_field(item, "call_id"),
        content: vec![ContentBlock::Text {
            text: texts.join("\n"),
        }],
        is_error: Some(is_error),
        origin: ToolResultOrigin::ResponsesBuiltInTool,
    }
}

fn apply_patch_call_output(item: &Map<String, Value>) -> ToolResult {
    ToolResult {
        tool_call_id: string_field(item, "call_id"),
        content: vec![ContentBlock::Text {
            text: string_field(item, "output"),
        }],
        is_error: Some(item.get("status").and_then(Value::as_str) == Some("failed")),
        origin: ToolResultOrigin::ResponsesBuiltInTool,
    }
}

fn string_field(item: &Map<String, Value>, key: &str) -> String {
    item.get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

fn call_id(item: &Map<String, Value>, index: usize) -> String {
    item.get("call_id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| generated_id(index + 1))
}

fn is_native_input_item(item: &Value) -> bool {
    matches!(
        item.get("type").and_then(Value::as_str),
        Some(
            "apply_patch_call"
                | "apply_patch_call_output"
                | "shell_call"
                | "shell_call_output"
                | "computer_call"
                | "computer_call_output"
                | "image_generation_call"
                | "compaction_trigger"
        )
    )
}

fn decode_responses_content(value: &Value) -> Vec<ContentBlock> {
    match value {
        Value::String(text) => vec![ContentBlock::Text { text: text.clone() }],
        Value::Array(blocks) => {
            let mut out = Vec::new();
            for block in blocks {
                let Some(block) = block.as_object() else {
                    continue;
                };
                out.push(match block.get("type").and_then(Value::as_str) {
                    Some("input_text") | Some("output_text") | Some("text") => ContentBlock::Text {
                        text: block
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                    },
                    Some("refusal") => ContentBlock::Refusal {
                        text: block
                            .get("refusal")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                    },
                    Some("reasoning_text") | Some("summary_text") => ContentBlock::Reasoning,
                    Some("input_image") | Some("input_audio") | Some("input_file") => {
                        ContentBlock::Media
                    }
                    _ => ContentBlock::Unknown {
                        format: Format::OpenAiResponses,
                        raw: Value::Object(block.clone()),
                    },
                });
            }
            if out.is_empty() {
                out.push(ContentBlock::Text {
                    text: String::new(),
                });
            }
            out
        }
        Value::Null => vec![ContentBlock::Text {
            text: String::new(),
        }],
        other => vec![ContentBlock::Text {
            text: string_value(other).unwrap_or_default(),
        }],
    }
}

fn qualified_tool_name(namespace: &str, tool: &str) -> String {
    format!("{namespace}__{tool}")
}

fn record_tool_namespaces(
    value: Option<&Value>,
    namespaces: &mut Map<String, Value>,
) -> Vec<String> {
    let Some(tools) = value.and_then(Value::as_array) else {
        return Vec::new();
    };
    let non_empty = |name: Option<&Value>| {
        name.and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .map(ToOwned::to_owned)
    };
    let mut names = Vec::new();
    for tool in tools {
        let Some(tool) = tool.as_object() else {
            continue;
        };
        let kind = tool.get("type").and_then(Value::as_str);
        if kind == Some("namespace") {
            let container = non_empty(tool.get("name"));
            let description = tool.get("description").and_then(Value::as_str);
            for child in record_tool_namespaces(tool.get("tools"), namespaces) {
                let already_qualified = namespaces.contains_key(&child);
                match &container {
                    Some(container) if !already_qualified => {
                        let qualified = qualified_tool_name(container, &child);
                        let value = match description {
                            None => Value::String(container.clone()),
                            Some(description) => {
                                json!({"namespace": container, "description": description})
                            }
                        };
                        namespaces.insert(qualified.clone(), value);
                        names.push(qualified);
                    }
                    _ => names.push(child),
                }
            }
        } else if kind == Some("custom") {
            names.extend(non_empty(tool.get("name")));
        } else if kind == Some("function") {
            match tool.get("function").and_then(Value::as_object) {
                Some(function) => names.extend(non_empty(function.get("name"))),
                None => {
                    names.extend(non_empty(tool.get("name")).or_else(|| non_empty(tool.get("id"))))
                }
            }
        } else if tool.get("type").is_none() && tool.contains_key("name") {
            names.extend(non_empty(tool.get("name")));
        } else {
            names.extend(non_empty(tool.get("id")));
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_items(input: Value) -> Vec<Message> {
        decode(&json!({"input": input})).unwrap().messages
    }

    #[test]
    fn calls_and_outputs_group_into_one_assistant_message_and_one_result_each() {
        let messages = decode_items(json!([
            {"role": "user", "content": "Fix the build"},
            {"type": "reasoning", "summary": []},
            {"type": "function_call", "call_id": "a", "name": "shell", "arguments": "{}"},
            {"role": "user", "content": "while you work"},
            {"type": "function_call", "call_id": "b", "name": "shell", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "a", "output": "one"},
            {"type": "function_call_output", "call_id": "b", "output": "two"}
        ]));
        let roles: Vec<_> = messages.iter().map(|message| message.role).collect();
        assert_eq!(
            roles,
            [
                Role::User,
                Role::Assistant,
                Role::User,
                Role::User,
                Role::User
            ]
        );
        assert_eq!(messages[1].content.len(), 3);
        assert_eq!(messages[1].content[0], ContentBlock::Reasoning);
        assert_eq!(messages[4], Message::text(Role::User, "while you work"));
    }

    #[test]
    fn an_output_without_its_call_becomes_user_text() {
        let messages = decode_items(json!([
            {"type": "function_call_output", "call_id": "x", "output": [{"type": "input_text", "text": "hi"}]}
        ]));
        assert_eq!(messages, [Message::text(Role::User, "Tool result x: hi")]);
        let stored = decode(&json!({"previous_response_id": "r1", "input": [
            {"type": "function_call_output", "call_id": "x", "output": null}
        ]}))
        .unwrap();
        assert!(matches!(
            &stored.messages[0].content[0],
            ContentBlock::ToolResult(result) if result.content == [ContentBlock::Text { text: "null".into() }]
        ));
    }

    #[test]
    fn built_in_tool_outputs_become_user_messages_marked_as_built_in() {
        let messages = decode_items(json!([
            {"type": "shell_call", "call_id": "s", "action": {"commands": ["make"]}},
            {"type": "shell_call_output", "call_id": "s", "output": [
                {"stdout": "", "stderr": "boom", "outcome": {"type": "exit", "exit_code": 1}}
            ]},
            {"type": "apply_patch_call_output", "call_id": "p", "status": "completed", "output": "Done"},
            {"type": "computer_call_output", "call_id": "c", "output": {"type": "input_image"}}
        ]));
        let built_in = |tool_call_id: &str, text: &str, is_error: bool| Message {
            role: Role::User,
            content: vec![ContentBlock::ToolResult(ToolResult {
                tool_call_id: tool_call_id.into(),
                content: vec![ContentBlock::Text { text: text.into() }],
                is_error: Some(is_error),
                origin: ToolResultOrigin::ResponsesBuiltInTool,
            })],
        };
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0].role, Role::Assistant);
        assert_eq!(messages[1], built_in("s", "boom\nreturned non-zero", true));
        assert_eq!(messages[2], built_in("p", "Done", false));
        assert_eq!(messages[3].role, Role::User);
    }

    #[test]
    fn namespaced_tools_are_recorded_from_additional_tools() {
        let conversation = decode(&json!({"input": [
            {"type": "additional_tools", "tools": [
                {"type": "namespace", "name": "mcp__docs", "tools": [{"type": "function", "name": "search"}]}
            ]},
            {"type": "function_call", "call_id": "a", "name": "search", "namespace": "mcp__docs", "arguments": "{}"}
        ]}))
        .unwrap();
        assert_eq!(
            conversation.tool_namespaces.get("mcp__docs__search"),
            Some(&json!("mcp__docs"))
        );
        assert!(matches!(
            &conversation.messages[0].content[0],
            ContentBlock::ToolCall(call) if call.name == "mcp__docs__search"
        ));
    }

    #[test]
    fn bodies_switchyard_rejects_are_rejected() {
        assert!(decode(&json!({"input": 5})).is_err());
        assert!(decode(&json!({"input": [{"type": 5}]})).is_err());
        assert!(decode(&json!({"input": [{"call_id": "x"}]})).is_err());
        assert!(decode(&json!({"input": [{"role": "robot", "content": "hi"}]})).is_err());
        assert!(
            decode(&json!({"input": [{"role": "user", "content": {"type": "shell_call"}}]}))
                .is_err()
        );
    }
}
