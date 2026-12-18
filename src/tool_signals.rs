// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified by Phantom: from Switchyard's crates/libsy/src/algorithms/util/tool_signals.rs.
// Kept the error table, the tool-name and shell-command vocabulary, the
// retrieval check and the windowed counts. Removed what the stage router's
// score never reads: the configurable `ToolSemantics` (Phantom configures
// none), the `new` tool category, the whole-history counts, the no-error
// streak, the tests-passed and pure-bash-streak signals, the user-turn
// variant, and the `Processor` wrapper. It reads a `Conversation` instead
// of Switchyard's `Request`. Switchyard's `extract_tool_signals` and
// `build_signal` became `ToolSignals::from_conversation` and three functions it
// calls (`read_tool_call`, `read_output_is_ignored`, `recent_failures`); each
// call's kind is decided once, when it is read, instead of twice. Reading the
// Responses built-in tools' outputs moved to decode/openai_responses.rs. What a
// web fetch or search tool returns (`FETCH_TOOL_NAMES`) goes through the same
// check as a read's output (`read_output_is_ignored`): a fetched page that
// quotes an error is skipped, but one that also names a nonzero exit status,
// such as "exit code 2", counts in full. The error table names each kind of
// error with an `ErrorKind` and each severity with a `Severity`, where
// Switchyard used strings and floats.
// The code is split by job: this file walks the conversation and keeps the
// windowed counts, tool_signals/call_kinds.rs decides what each call did,
// tool_signals/shell_commands.rs reads shell commands, and
// tool_signals/failures.rs holds the error table.

//! Tool-result signals read from the conversation history.
//!
//! `ToolSignals::from_conversation` walks the messages, decides what each tool
//! call did (write, edit, read, plan), and keeps each tool result's text. Then
//! it looks at the newest few: how badly their results failed (the error table
//! in `failures.rs`), and how many calls of each kind. `scoring.rs` turns these
//! signals into a tier.

mod call_kinds;
mod failures;
mod shell_commands;

use std::collections::HashSet;
use std::num::NonZeroUsize;

use serde_json::Value;

use crate::conversation::{ContentBlock, Conversation, Message, ToolResultOrigin};
use call_kinds::{ToolKind, read_tool_call};
pub use failures::Severity;
use failures::{
    error_kinds_in, failure_fingerprint, has_nonzero_exit_status, is_missing_file, worst_severity,
};

#[derive(Clone, Debug, Default)]
pub(crate) struct ToolSignals {
    pub(crate) severity: Severity,
    pub(crate) repeated_failure: bool,
    pub(crate) recent_edit_count: u32,
    pub(crate) recent_write_count: u32,
    pub(crate) recent_read_count: u32,
    pub(crate) recent_plan_count: u32,
    /// Turns in the conversation, from [`count_turns`].
    pub(crate) turn_depth: u32,
    pub(crate) compacted: bool,
}

impl ToolSignals {
    pub(crate) fn from_conversation(
        conversation: &Conversation,
        recent_window: NonZeroUsize,
    ) -> Self {
        let mut call_kinds: Vec<ToolKind> = Vec::new();
        let mut results: Vec<(String, bool)> = Vec::new();
        let mut read_only_calls: HashSet<&str> = HashSet::new();

        for message in &conversation.messages {
            for block in &message.content {
                match block {
                    ContentBlock::ToolCall(call) => {
                        let (kind, only_reads) =
                            read_tool_call(call, &conversation.tool_namespaces);
                        call_kinds.push(kind);
                        if !call.id.is_empty() {
                            if only_reads {
                                read_only_calls.insert(call.id.as_str());
                            } else {
                                read_only_calls.remove(call.id.as_str());
                            }
                        }
                    }
                    ContentBlock::ToolResult(result) => {
                        let text = result
                            .content
                            .iter()
                            .filter_map(ContentBlock::text)
                            .collect::<Vec<_>>()
                            .join("\n");
                        let is_error = result.is_error == Some(true);
                        match result.origin {
                            // A built-in call stays an unknown block, so no read
                            // check applies. Each output takes a window slot, even
                            // an empty one, so clean runs push older failures out.
                            ToolResultOrigin::ResponsesBuiltInTool => {
                                results.push((text, is_error));
                            }
                            ToolResultOrigin::AgentDefinedTool => {
                                if read_only_calls.contains(result.tool_call_id.as_str())
                                    && read_output_is_ignored(&text, is_error)
                                {
                                    if !text.is_empty() {
                                        results.push((String::new(), false));
                                    }
                                } else if !text.is_empty() || is_error {
                                    results.push((text, is_error));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let (severity, repeated_failure) = recent_failures(&results, recent_window);
        let recent_calls = &call_kinds[call_kinds.len().saturating_sub(recent_window.get())..];
        let count = |kind| {
            recent_calls
                .iter()
                .filter(|&&recent| recent == kind)
                .count() as u32
        };
        ToolSignals {
            severity,
            repeated_failure,
            recent_edit_count: count(ToolKind::Edit),
            recent_write_count: count(ToolKind::Write),
            recent_read_count: count(ToolKind::Read),
            recent_plan_count: count(ToolKind::Plan),
            turn_depth: count_turns(&conversation.messages),
            compacted: conversation.has_compaction,
        }
    }
}

/// Counts turns: each run of consecutive messages with the same role is one
/// turn. Each request format splits a turn into messages its own way: Chat and
/// Responses give each parallel tool result its own message, Anthropic packs
/// them into one, and Responses sends the agent's text apart from its calls.
/// A message count would give one history a different depth in each format.
fn count_turns(messages: &[Message]) -> u32 {
    messages
        .chunk_by(|earlier, later| earlier.role == later.role)
        .count() as u32
}

fn read_output_is_ignored(text: &str, is_error: bool) -> bool {
    if is_missing_file(text) {
        return true;
    }
    if is_error {
        return false;
    }
    // Hermes wraps a shell's output as JSON with `output` and `exit_code`
    // fields; then the fields say whether it failed, and the output is not
    // scanned. A plain read can also return bare JSON from a file.
    let hermes_result = serde_json::Deserializer::from_str(text)
        .into_iter::<Value>()
        .next()
        .and_then(|result| result.ok())
        .filter(|value| value["output"].is_string() && value.get("exit_code").is_some());
    let failed = match hermes_result {
        Some(value) => {
            value["exit_code"].as_i64().is_some_and(|code| code != 0)
                || value["success"].as_bool() == Some(false)
                || value["error"]
                    .as_str()
                    .is_some_and(|error| !error.trim().is_empty())
        }
        // Codex reports the exit status in a header before `Output:`. An exit
        // line after it is part of what was read.
        None => {
            let header = text
                .split_once("\nOutput:\n")
                .map_or(text, |(header, _)| header);
            has_nonzero_exit_status(&header.to_lowercase())
        }
    };
    !failed
}

fn recent_failures(results: &[(String, bool)], recent_window: NonZeroUsize) -> (Severity, bool) {
    let newest = &results[results.len().saturating_sub(recent_window.get())..];
    let mut severity = Severity::NoFailure;
    let mut fingerprints = Vec::new();
    let mut repeated_failure = false;
    for (text, is_error) in newest {
        let text_severity = worst_severity(&error_kinds_in(text));
        let result_severity = if *is_error {
            text_severity.max(Severity::Hard)
        } else {
            text_severity
        };
        severity = severity.max(result_severity);
        if let Some(fingerprint) = failure_fingerprint(text, *is_error) {
            repeated_failure |= fingerprints.contains(&fingerprint);
            fingerprints.push(fingerprint);
        }
    }
    (severity, repeated_failure)
}

#[cfg(test)]
mod tests;
