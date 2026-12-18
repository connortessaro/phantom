// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified by Phantom: moved out of tool_signals.rs, which Phantom adapted from
// Switchyard's crates/libsy/src/algorithms/util/tool_signals.rs; its header
// says what changed.
// This part holds the tool-name lists, `code_mode_has_patch`, and
// `read_tool_call` and `call_kind`, which decide a call's kind.
// `split_qualified_name` comes from crates/protocol/src/codex_namespaces.rs.

//! What kind of work a tool call did: write, edit, read, plan, or none of these.
//!
//! [`read_tool_call`] decides from the tool's name and, for a shell tool, its
//! command (`shell_commands.rs`). It also says whether the call only retrieves
//! content, such as a file read or a fetched page: tool_signals.rs skips such
//! output unless the call itself failed.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};

use super::shell_commands::{
    BASH_EDIT_PATTERNS, BASH_READ_PATTERNS, BASH_WRITE_PATTERNS, JAVASCRIPT_WRITE_PATTERNS,
    PYTHON_WRITE_PATTERNS, command_is_retrieval, shell_command_is_edit, shell_command_is_read,
    shell_command_is_write, shell_invokes_program,
};
use crate::conversation::ToolCall;

static EDIT_TOOL_NAMES: &[&str] = &[
    "edit",
    "multiedit",
    "notebookedit",
    "str_replace",
    "str_replace_based_edit_tool",
    "apply_patch",
    "text_editor",
    "patch",
];

static EDITOR_TOOL_NAMES: &[&str] = &["str_replace_based_edit_tool", "text_editor"];

static WRITE_TOOL_NAMES: &[&str] = &["write", "create_file", "new_file", "write_file"];

static READ_TOOL_NAMES: &[&str] = &[
    "read",
    "view",
    "read_file",
    "search_files",
    "glob",
    "grep",
    "find",
    "ls",
];

static FETCH_TOOL_NAMES: &[&str] = &[
    "web_fetch",
    "webfetch",
    "web_search",
    "websearch",
    "web_extract",
    "codesearch",
    "fetch",
    "browse",
    "browser",
];

static PLAN_TOOL_NAMES: &[&str] = &[
    "todowrite",
    "todo_write",
    "todo",
    "update_plan",
    "todo_list",
];

static BASH_TOOL_NAMES: &[&str] = &[
    "bash",
    "shell_command",
    "shell",
    "local_shell_call",
    "terminal",
    "exec_command",
    "exec",
    "powershell",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolKind {
    Write,
    Edit,
    Read,
    Plan,
    Unknown,
}

pub(super) fn read_tool_call(call: &ToolCall, namespaces: &Map<String, Value>) -> (ToolKind, bool) {
    let bare_name = split_qualified_name(namespaces, &call.name)
        .map(|(tool, _)| tool)
        .or_else(|| mcp_tool_name(&call.name));
    // The Responses wire format sends arguments as a JSON string.
    let decoded = call
        .arguments
        .as_str()
        .and_then(|raw| serde_json::from_str::<Value>(raw).ok());
    let arguments = decoded.as_ref().unwrap_or(&call.arguments);
    let command_field = command_of(arguments);
    let command = command_field.and_then(command_text);

    // Codex's code mode: `exec` with JavaScript in `input`. It edits when it
    // applies a patch, and is never a read. OpenClaw's `exec` with a `command`
    // stays a shell call.
    if bare_name.unwrap_or(&call.name) == "exec"
        && arguments.get("command").is_none()
        && arguments.get("cmd").is_none()
        && let Some(script) = arguments.get("input").and_then(Value::as_str)
    {
        let kind = if code_mode_has_patch(script) {
            ToolKind::Edit
        } else {
            ToolKind::Unknown
        };
        return (kind, false);
    }

    let by_joined_name = call_kind(&call.name, command.as_deref());
    let name = match (by_joined_name, bare_name) {
        (ToolKind::Unknown | ToolKind::Read, Some(bare_name)) => bare_name,
        _ => call.name.as_str(),
    };
    if is_retrieval_tool(name, command_field) {
        return (ToolKind::Read, true);
    }
    if FETCH_TOOL_NAMES.contains(&name.to_lowercase().as_str()) {
        return (ToolKind::Unknown, true);
    }
    let kind = match (by_joined_name, bare_name) {
        (ToolKind::Unknown, Some(bare_name)) => call_kind(bare_name, command.as_deref()),
        _ => by_joined_name,
    };
    (kind, false)
}

fn code_mode_has_patch(mut input: &str) -> bool {
    static STATEMENT: LazyLock<Regex> = LazyLock::new(|| {
        let identifier = r"[a-zA-Z_$][a-zA-Z0-9_$]*";
        let literal = r#"(?:"(?:[^"\\\r\n]|\\[^\r\n])*"|'(?:[^'\\\r\n]|\\[^\r\n])*'|`(?:[^`\\$]|\\[^\r\n])*`)"#;
        let argument = format!(r"(?:{literal}|{identifier})");
        let patch = format!(r"await\s+tools\s*\.\s*apply_patch\s*\(\s*{argument}\s*\)");
        Regex::new(&format!(
            r"(?x)\A(?://[^\r\n]*|(?s:/\*.*?\*/)|(?:
                (?:const|let)\s+(?P<binding>{identifier})\s*=\s*{literal}|
                (?P<patch>{patch}|text\s*\(\s*{patch}\s*\))|
                text\s*\(\s*{argument}\s*\)
            )[\t\x20]*(?:;|\r?\n|\z))"
        ))
        .expect("constant code-mode statement pattern")
    });
    let mut has_patch = false;
    while !input.trim_start().is_empty() {
        input = input.trim_start();
        let Some(statement) = STATEMENT.captures(input) else {
            return false;
        };
        if statement
            .name("binding")
            .is_some_and(|binding| matches!(binding.as_str(), "tools" | "text"))
        {
            return false;
        }
        has_patch |= statement.name("patch").is_some();
        input = &input[statement[0].len()..];
    }
    has_patch
}

pub(super) fn call_kind(name: &str, command: Option<&str>) -> ToolKind {
    let lower = name.to_lowercase();
    if WRITE_TOOL_NAMES.contains(&lower.as_str()) {
        return ToolKind::Write;
    }
    if EDITOR_TOOL_NAMES.contains(&lower.as_str()) && command == Some("view") {
        return ToolKind::Read;
    }
    if EDIT_TOOL_NAMES.contains(&lower.as_str()) {
        return ToolKind::Edit;
    }
    if READ_TOOL_NAMES.contains(&lower.as_str()) {
        return ToolKind::Read;
    }
    if PLAN_TOOL_NAMES.contains(&lower.as_str()) {
        return ToolKind::Plan;
    }
    if BASH_TOOL_NAMES.contains(&lower.as_str())
        && let Some(cmd) = command
    {
        if BASH_WRITE_PATTERNS.iter().any(|p| cmd.contains(p)) || shell_command_is_write(cmd) {
            return ToolKind::Write;
        }
        if cmd.contains("python") && PYTHON_WRITE_PATTERNS.iter().any(|p| cmd.contains(p)) {
            return ToolKind::Write;
        }
        if shell_invokes_program(cmd, "node")
            && JAVASCRIPT_WRITE_PATTERNS
                .iter()
                .any(|pattern| cmd.contains(pattern))
        {
            return ToolKind::Write;
        }
        if BASH_EDIT_PATTERNS.iter().any(|p| cmd.contains(p)) || shell_command_is_edit(cmd) {
            return ToolKind::Edit;
        }
        if BASH_READ_PATTERNS.iter().any(|p| cmd.contains(p)) || shell_command_is_read(cmd) {
            return ToolKind::Read;
        }
    }
    ToolKind::Unknown
}

fn is_retrieval_tool(name: &str, command: Option<&Value>) -> bool {
    let lower = name.to_lowercase();
    READ_TOOL_NAMES.contains(&lower.as_str())
        || (EDITOR_TOOL_NAMES.contains(&lower.as_str())
            && command
                .and_then(Value::as_str)
                .is_some_and(|command| command.eq_ignore_ascii_case("view")))
        // PowerShell quoting and escapes do not follow the POSIX rules below.
        || (lower != "powershell"
            && BASH_TOOL_NAMES.contains(&lower.as_str())
            && command.is_some_and(command_is_retrieval))
}

pub(super) fn split_qualified_name<'a>(
    namespaces: &'a Map<String, Value>,
    qualified: &'a str,
) -> Option<(&'a str, &'a str)> {
    let value = namespaces.get(qualified)?;
    let namespace = value
        .as_str()
        .or_else(|| value.get("namespace").and_then(Value::as_str))?;
    let tool = qualified.strip_prefix(namespace)?.strip_prefix("__")?;
    Some((tool, namespace))
}

/// The tool part of an `mcp__<server>__<tool>` name, the form Claude Code uses
/// for MCP tools. The server name is assumed not to contain `__` or end in `_`;
/// the tool name may contain `__`.
pub(super) fn mcp_tool_name(name: &str) -> Option<&str> {
    let (_server, tool) = name.strip_prefix("mcp__")?.split_once("__")?;
    (!tool.is_empty()).then_some(tool)
}

fn command_of(arguments: &Value) -> Option<&Value> {
    ["command", "cmd", "input"]
        .iter()
        .find_map(|key| arguments.get(*key))
}

fn command_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.to_lowercase()),
        Value::Array(parts) => {
            let joined = parts
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(" ");
            (!joined.is_empty()).then(|| joined.to_lowercase())
        }
        _ => None,
    }
}
