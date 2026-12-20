// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified by Phantom: the unit tests of Switchyard's
// crates/libsy/src/algorithms/util/tool_signals.rs that cover what
// tool_signals.rs kept, moved to their own file. Short helper names were
// spelled out, and the built-in tool test reads its items through the
// Responses decoder.

use super::call_kinds::{ToolKind, call_kind, mcp_tool_name, split_qualified_name};
use super::failures::{ErrorKind, error_kinds_in, worst_severity};
use super::shell_commands::{MAX_RETRIEVAL_COMMAND_BYTES, command_is_retrieval, looks_like_a_read};
use super::*;
use crate::conversation::{Format, Message, Role, ToolCall, ToolResult};
use proptest::prelude::*;
use serde_json::json;

use crate::scoring::{PickOutcome, Signals, Tier, pick_tier};

const WINDOW: NonZeroUsize = NonZeroUsize::new(3).unwrap();

fn window(size: usize) -> NonZeroUsize {
    NonZeroUsize::new(size).expect("a window of at least one")
}

fn with_messages(messages: Vec<Message>) -> Conversation {
    let mut conversation = Conversation {
        messages,
        ..Conversation::default()
    };
    conversation.has_compaction = crate::compaction::has_compaction(&conversation);
    conversation
}

fn call_named(name: &str) -> Message {
    Message {
        role: Role::Assistant,
        content: vec![ContentBlock::ToolCall(ToolCall {
            id: String::new(),
            name: name.to_string(),
            arguments: json!({}),
        })],
    }
}

fn bash(command: &str) -> Message {
    Message {
        role: Role::Assistant,
        content: vec![ContentBlock::ToolCall(ToolCall {
            id: String::new(),
            name: "Bash".to_string(),
            arguments: json!({"command": command}),
        })],
    }
}

fn result_text(text: &str) -> Message {
    Message {
        role: Role::User,
        content: vec![ContentBlock::ToolResult(ToolResult {
            tool_call_id: String::new(),
            content: vec![ContentBlock::Text {
                text: text.to_string(),
            }],
            is_error: None,
            origin: ToolResultOrigin::AgentDefinedTool,
        })],
    }
}

#[test]
fn clean_text_has_zero_severity() {
    let kinds = error_kinds_in("everything went fine");
    assert_eq!(worst_severity(&kinds), Severity::NoFailure);
    assert!(kinds.is_empty());
}

#[test]
fn structured_tool_failures_affect_recovery_signals() {
    for (text, severity) in [
        (
            r#"{"output":"","exit_code":7,"error":null}"#,
            Severity::Soft,
        ),
        (
            r#"{"output":"","exit_code":-1,"error":null}"#,
            Severity::Soft,
        ),
        (
            r#"{"success":false,"error":"No matching text"}"#,
            Severity::Hard,
        ),
        (r#"{"success":false,"error":null}"#, Severity::Hard),
        (
            r#"{"error":"Overwrite refused","stale_write_blocked":true}"#,
            Severity::Hard,
        ),
        (
            r#"{"output":"out of memory","exit_code":1}"#,
            Severity::Critical,
        ),
        (
            r#"{"output":"done","exit_code":0,"error":null}"#,
            Severity::NoFailure,
        ),
        (r#"{"success":true,"error":"  "}"#, Severity::NoFailure),
        (
            r#"{"output":"running","exit_code":null,"error":null}"#,
            Severity::NoFailure,
        ),
        (
            r#"{"output":{"success":false},"exit_code":0}"#,
            Severity::NoFailure,
        ),
    ] {
        let warned = format!("{text}\n\n[Tool loop warning: repeated identical call]");
        let request = with_messages(vec![
            result_text("5 passed in 0.12s"),
            result_text(text),
            result_text(&warned),
        ]);
        let signal = ToolSignals::from_conversation(&request, WINDOW);

        assert_eq!(signal.severity, severity, "{text}");
        assert_eq!(
            signal.repeated_failure,
            severity >= Severity::Hard,
            "{text}"
        );
    }
}

#[test]
fn traceback_is_hard() {
    let kinds = error_kinds_in("Traceback (most recent call last):\n  ValueError");
    assert_eq!(worst_severity(&kinds), Severity::Hard);
    assert!(kinds.contains(&ErrorKind::Traceback));
}

#[test]
fn oom_is_critical() {
    let kinds = error_kinds_in("Out of memory: kill process 1234");
    assert_eq!(worst_severity(&kinds), Severity::Critical);
}

#[test]
fn connection_refused_is_hard() {
    let kinds = error_kinds_in("Connection refused on port 8000");
    assert_eq!(worst_severity(&kinds), Severity::Hard);
}

#[test]
fn repeated_failure_ignores_volatile_paths_and_numbers() {
    let request = with_messages(vec![
        result_text("error[E0308]: mismatched types at /tmp/a/src/lib.rs:12"),
        result_text("error[E0308]: mismatched types at /tmp/b/src/lib.rs:47"),
    ]);
    assert!(ToolSignals::from_conversation(&request, WINDOW).repeated_failure);
}

#[test]
fn different_failures_are_not_repeated() {
    let request = with_messages(vec![
        result_text("error[E0308]: mismatched types"),
        result_text("error[E0509]: cannot move out"),
    ]);
    assert!(!ToolSignals::from_conversation(&request, WINDOW).repeated_failure);
}

#[test]
fn one_material_failure_is_not_repeated() {
    let request = with_messages(vec![result_text("Connection refused on port 8000")]);
    assert!(!ToolSignals::from_conversation(&request, WINDOW).repeated_failure);
}

#[test]
fn structured_tool_failures_feed_error_and_recovery_signals() {
    for text in ["Dependency unavailable", "", "5 passed in 0.12s"] {
        let mut failed = result_text(text);
        let ContentBlock::ToolResult(result) = &mut failed.content[0] else {
            panic!("expected tool result");
        };
        result.is_error = Some(true);
        let mut request = with_messages(vec![result_text("5 passed in 0.12s"), failed.clone()]);
        let signals = ToolSignals::from_conversation(&request, window(3));
        assert_eq!(signals.severity, Severity::Hard);
        assert!(!signals.repeated_failure);

        request.messages.push(failed);
        assert!(ToolSignals::from_conversation(&request, window(3)).repeated_failure);
        request.messages.push(result_text("5 passed in 0.12s"));
        let recovered = ToolSignals::from_conversation(&request, window(1));
        assert_eq!(recovered.severity, Severity::NoFailure);
        assert!(!recovered.repeated_failure);
    }
}

#[test]
fn a_worse_severity_weighs_more() {
    let severities = [
        Severity::NoFailure,
        Severity::Soft,
        Severity::Hard,
        Severity::Critical,
    ];
    for worse in severities {
        for other in severities {
            assert_eq!(
                worse.cmp(&other),
                worse.weight().total_cmp(&other.weight()),
                "{worse:?} against {other:?}"
            );
        }
    }
}

#[test]
fn severity_is_max_across_kinds() {
    let kinds = error_kinds_in("exit code 1\nTraceback (most recent call last):");
    assert_eq!(kinds, [ErrorKind::Traceback, ErrorKind::NonzeroExit]);
    assert_eq!(worst_severity(&kinds), Severity::Hard);
}

#[test]
fn codex_process_exit_zero_stays_clean() {
    let kinds = error_kinds_in("Chunk ID: abc\nProcess exited with code 0\nOutput:\nok");
    assert_eq!(worst_severity(&kinds), Severity::NoFailure);
    assert!(!kinds.contains(&ErrorKind::NonzeroExit));
}

#[test]
fn nonzero_exit_codes_are_soft_errors() {
    let cases = [
        "Process exited with code 1",
        "Process exited with code 127",
        "exit code: 2",
        "exit status 3",
        "exited with status 9",
    ];
    for case in cases {
        let kinds = error_kinds_in(case);
        assert_eq!(
            worst_severity(&kinds),
            Severity::Soft,
            "expected soft severity for {case}"
        );
        assert!(kinds.contains(&ErrorKind::NonzeroExit));
    }
}

#[test]
fn partial_process_failures_are_hard_errors() {
    let cases = [
        (
            "Process running with session ID 12\nOutput:\nerror[E0509]: cannot move out",
            ErrorKind::CompileError,
        ),
        (
            "Process exited with code 0\nOutput:\nTypeError: value is undefined\n    at main.js:1:2",
            ErrorKind::RuntimeException,
        ),
        (
            "Process running with session ID 13\nOutput:\npanic: runtime error: index out of range\n\ngoroutine 6 [running]:",
            ErrorKind::RuntimePanic,
        ),
        (
            "Process exited with code 0\nOutput:\nerror: patch failed: src/lib.rs:4\nerror: src/lib.rs: patch does not apply",
            ErrorKind::PatchError,
        ),
    ];
    for (text, expected_kind) in cases {
        let kinds = error_kinds_in(text);
        assert_eq!(
            worst_severity(&kinds),
            Severity::Hard,
            "expected hard severity for {text}"
        );
        assert!(kinds.contains(&expected_kind));
    }
}

#[test]
fn trimmed_command_not_found_is_still_hard() {
    let cases = [
        "git: not found",
        "sh: 1: git: not found",
        "/bin/sh: 1: git: not found",
    ];
    for text in cases {
        let kinds = error_kinds_in(text);
        assert_eq!(
            worst_severity(&kinds),
            Severity::Hard,
            "expected hard severity for {text}"
        );
        assert!(kinds.contains(&ErrorKind::CommandNotFound));
    }
}

#[test]
fn not_found_mid_sentence_stays_clean() {
    let kinds = error_kinds_in("Looking for config key, not found in environment, using default.");
    assert_eq!(worst_severity(&kinds), Severity::NoFailure);
}

#[test]
fn not_found_without_shell_separator_stays_clean() {
    for text in [
        "HTTP/1.1 404 Not Found",
        "lookup finished, key not found",
        "GET /healthz -> 404 Not Found",
    ] {
        let kinds = error_kinds_in(text);
        assert_eq!(
            worst_severity(&kinds),
            Severity::NoFailure,
            "expected clean classification for {text}"
        );
        assert!(!kinds.contains(&ErrorKind::CommandNotFound));
    }
}

#[test]
fn source_text_that_names_exceptions_stays_clean() {
    let text = "pub enum TypeError: this is documentation\nlet sample = 'panic: runtime error:';";
    assert_eq!(error_kinds_in(text), []);
}

#[test]
fn file_does_not_exist_is_hard() {
    let kinds =
        error_kinds_in("Error: File does not exist. Note: current working directory is /app.");
    assert_eq!(worst_severity(&kinds), Severity::Hard);
    assert!(kinds.contains(&ErrorKind::NoSuchFile));
}

#[test]
fn bare_does_not_exist_stays_clean() {
    let kinds = error_kinds_in("The directory does not exist yet, creating it now.");
    assert_eq!(worst_severity(&kinds), Severity::NoFailure);
}

#[test]
fn retrieved_file_contents_are_ignored() {
    let call = |id: &str, name: &str, arguments: Value| Message {
        role: Role::Assistant,
        content: vec![ContentBlock::ToolCall(ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments,
        })],
    };
    let result = |id: &str, text: &str| Message {
        role: Role::User,
        content: vec![ContentBlock::ToolResult(ToolResult {
            tool_call_id: id.to_string(),
            content: vec![ContentBlock::Text {
                text: text.to_string(),
            }],
            is_error: None,
            origin: ToolResultOrigin::AgentDefinedTool,
        })],
    };
    let signal = ToolSignals::from_conversation(
        &with_messages(vec![
            call("a", "Bash", json!({"command": "pytest"})),
            result("a", "Traceback (most recent call last):\nValueError"),
            call("b", "Read", json!({"file_path": "notes.md"})),
            result(
                "b",
                r#"{"success":false,"error":"out of memory","exit_code":7}"#,
            ),
            call("c", "Grep", json!({"pattern": "passed"})),
            result("c", "CHANGELOG.md: all tests passed"),
        ]),
        WINDOW,
    );
    assert_eq!(signal.severity, Severity::Hard);

    for (command, text, severity) in [
        (
            "cat config.json",
            r#"{"error":"fixture data"}"#,
            Severity::NoFailure,
        ),
        (
            "cat missing.json",
            r#"{"output":"","exit_code":7,"error":null}"#,
            Severity::Soft,
        ),
        (
            "cat config.json && python check.py",
            r#"{"error":"check rejected"}"#,
            Severity::Hard,
        ),
    ] {
        let request = with_messages(vec![
            call("shell", "Bash", json!({"command": command})),
            result("shell", text),
        ]);
        assert_eq!(
            ToolSignals::from_conversation(&request, WINDOW).severity,
            severity,
            "{text}"
        );
    }
}

fn call_with_result(mut call: Message, mut result: Message) -> Conversation {
    if let ContentBlock::ToolCall(call) = &mut call.content[0] {
        call.id = "call-1".into();
    }
    if let ContentBlock::ToolResult(result) = &mut result.content[0] {
        result.tool_call_id = "call-1".into();
    }
    with_messages(vec![call, result])
}

#[test]
fn shell_reads_are_ignored_but_keep_their_window_slot() {
    for command in [
        "/usr/bin/cat logfile.txt",
        "cd /repo && tail -n 100 logfile.txt | grep MemoryError",
        "env MODE=debug timeout 5s rg 'MemoryError' .",
    ] {
        let mut request =
            call_with_result(bash(command), result_text("MemoryError\nall tests passed"));
        request.messages.splice(
            0..0,
            [
                bash("pytest"),
                result_text("Traceback (most recent call last):"),
            ],
        );
        let signal = ToolSignals::from_conversation(&request, window(2));
        assert_eq!(signal.severity, Severity::Hard, "{command}");
        let signal = ToolSignals::from_conversation(&request, window(1));
        assert_eq!(signal.severity, Severity::NoFailure, "{command}");
    }
}

#[test]
fn a_command_can_look_like_a_read_without_only_reading() {
    // The loose check counts kinds; the strict one decides whether output may
    // be skipped. They disagree here, so neither can stand in for the other.
    for (command, looks_like_one, only_reads) in [
        ("pytest | grep fail", true, false),
        ("sed 's/a/b/' notes.txt", true, false),
        ("command -v git", true, false),
        ("git tag v1.0", true, false),
        ("echo done", false, true),
    ] {
        assert_eq!(looks_like_a_read(command), looks_like_one, "{command}");
        assert_eq!(
            command_is_retrieval(&json!(command)),
            only_reads,
            "{command}"
        );
    }
}

#[test]
fn shell_commands_that_run_code_keep_signals() {
    let oversized = format!("cat {}", "a".repeat(MAX_RETRIEVAL_COMMAND_BYTES));
    for command in [
        "cat logfile.txt; pytest",
        "echo $(pytest)",
        "find . -name '*.py' -exec pytest ';'",
        oversized.as_str(),
    ] {
        let request = call_with_result(bash(command), result_text("MemoryError"));
        let signal = ToolSignals::from_conversation(&request, WINDOW);
        assert_eq!(signal.severity, Severity::Critical, "{command}");
    }
}

#[test]
fn failed_reads_signal_unless_the_file_is_missing() {
    let failed = |text: &str| {
        let mut result = result_text(text);
        if let ContentBlock::ToolResult(result) = &mut result.content[0] {
            result.is_error = Some(true);
        }
        result
    };
    let missing = "missing.txt: No such file or directory";
    let severities = [
        call_with_result(bash("cat missing.txt"), failed(missing)),
        call_with_result(call_named("Read"), failed("File does not exist.")),
        call_with_result(bash("cat logfile.txt"), failed("MemoryError")),
        call_with_result(bash("python missing.txt"), failed(missing)),
    ]
    .map(|request| ToolSignals::from_conversation(&request, WINDOW).severity);
    assert_eq!(
        severities,
        [
            Severity::NoFailure,
            Severity::NoFailure,
            Severity::Critical,
            Severity::Hard
        ]
    );

    let request = call_with_result(
        bash("cat missing.json"),
        result_text(r#"{"output":"No such file or directory","exit_code":1}"#),
    );
    assert_eq!(
        ToolSignals::from_conversation(&request, WINDOW).severity,
        Severity::NoFailure
    );
}

#[test]
fn codex_read_status_comes_from_the_header() {
    let read = |header: &str| {
        let output = format!(
            "{header}\nOutput:\nTraceback (most recent call last):\nMemoryError\nProcess exited with code 1\n"
        );
        let call = exec_command(json!({"cmd": "cat run.log"}));
        ToolSignals::from_conversation(&call_with_result(call, result_text(&output)), WINDOW)
            .severity
    };
    assert_eq!(
        read("Chunk ID: abc\nProcess exited with code 0"),
        Severity::NoFailure
    );
    assert_eq!(
        read("Chunk ID: abc\nProcess exited with code 1"),
        Severity::Critical
    );
}

#[test]
fn hermes_read_status_comes_from_exit_code() {
    let read = |exit_code: i64| {
        let output = json!({
            "output": "Traceback (most recent call last):\nMemoryError\nProcess exited with code 1\n",
            "exit_code": exit_code,
            "error": null,
        });
        let call = Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolCall(ToolCall {
                id: String::new(),
                name: "terminal".to_string(),
                arguments: json!({"command": "cat run.log"}),
            })],
        };
        ToolSignals::from_conversation(
            &call_with_result(call, result_text(&output.to_string())),
            WINDOW,
        )
        .severity
    };
    assert_eq!(read(0), Severity::NoFailure);
    assert_eq!(read(1), Severity::Critical);
}

#[test]
fn argv_commands_keep_word_boundaries() {
    let signal = |argv: Value| {
        let call = exec_command(json!({"cmd": argv}));
        ToolSignals::from_conversation(&call_with_result(call, result_text("MemoryError")), WINDOW)
    };
    let mut many_args = vec![""; MAX_RETRIEVAL_COMMAND_BYTES];
    many_args[0] = "cat";
    let severities = [
        json!(["bash", "-lc", "cd repo && rg foo"]),
        json!(["bash", "-lc", "cat log; pytest"]),
        json!(["cat", "log; pytest"]),
        json!(["cat", "a".repeat(MAX_RETRIEVAL_COMMAND_BYTES)]),
        json!(many_args),
    ]
    .map(|argv| signal(argv).severity);
    assert_eq!(
        severities,
        [
            Severity::NoFailure,
            Severity::Critical,
            Severity::NoFailure,
            Severity::Critical,
            Severity::Critical
        ]
    );
    let read = signal(json!(["bash", "-lc", "sed -n 1,200p x"]));
    assert_eq!(read.recent_read_count, 1);
    let write = signal(json!(["bash", "-lc", "cd repo && mkdir x"]));
    assert_eq!(write.recent_write_count, 1);
}

#[test]
fn severity_is_windowed_over_recent_results() {
    let request = with_messages(vec![
        result_text("Traceback (most recent call last):\n  ValueError"),
        result_text("ok"),
        result_text("ok"),
    ]);
    assert_eq!(
        ToolSignals::from_conversation(&request, window(3)).severity,
        Severity::Hard
    );
    assert_eq!(
        ToolSignals::from_conversation(&request, window(1)).severity,
        Severity::NoFailure
    );
}

#[test]
fn extract_openai_chat_tool_results() {
    let request = with_messages(vec![
        Message::text(Role::User, "do something"),
        call_named("Edit"),
        result_text("Traceback (most recent call last):\n  ValueError"),
    ]);
    let signals = ToolSignals::from_conversation(&request, WINDOW);
    assert_eq!(signals.severity, Severity::Hard);
    assert_eq!(signals.recent_edit_count, 1);
    assert_eq!(signals.turn_depth, 3);
}

fn messages_with_roles(roles: &[Role]) -> Vec<Message> {
    roles.iter().map(|&role| Message::text(role, "")).collect()
}

#[test]
fn a_turn_is_a_run_of_messages_with_the_same_role() {
    let cases: [(&[Role], u32); 5] = [
        (&[], 0),
        (&[Role::User], 1),
        // A call and its result, in any format.
        (&[Role::User, Role::Assistant, Role::User], 3),
        // Chat and Responses: three parallel results, one message each.
        (
            &[
                Role::User,
                Role::Assistant,
                Role::User,
                Role::User,
                Role::User,
            ],
            3,
        ),
        // Responses: the agent's text and its calls arrive as two messages.
        (
            &[Role::User, Role::Assistant, Role::Assistant, Role::User],
            3,
        ),
    ];
    for (roles, turns) in cases {
        assert_eq!(count_turns(&messages_with_roles(roles)), turns, "{roles:?}");
    }
}

#[test]
fn splitting_a_message_in_two_keeps_the_turn_count() {
    // Every role sequence of up to eight messages. The formats differ in how
    // they split one side's turn into messages, so a split must keep the
    // count. When roles alternate at every message, each message is a turn,
    // as the message count had it.
    for length in 0..=8u32 {
        for pattern in 0..(1u32 << length) {
            let roles: Vec<Role> = (0..length)
                .map(|bit| {
                    if (pattern >> bit) & 1 == 1 {
                        Role::Assistant
                    } else {
                        Role::User
                    }
                })
                .collect();
            let messages = messages_with_roles(&roles);
            let turns = count_turns(&messages);
            for index in 0..messages.len() {
                let mut split = messages.clone();
                split.insert(index, messages[index].clone());
                assert_eq!(count_turns(&split), turns, "{roles:?} split at {index}");
            }
            if roles.windows(2).all(|pair| pair[0] != pair[1]) {
                assert_eq!(turns, length, "{roles:?}");
            }
        }
    }
}

#[test]
fn extract_anthropic_tool_results() {
    let request = with_messages(vec![result_text(
        "Traceback (most recent call last):\n  ValueError",
    )]);
    let signals = ToolSignals::from_conversation(&request, WINDOW);
    assert_eq!(signals.severity, Severity::Hard);
}

#[test]
fn extract_responses_api_tool_results() {
    let request = with_messages(vec![
        call_named("Write"),
        result_text("file written successfully"),
    ]);
    let signals = ToolSignals::from_conversation(&request, WINDOW);
    assert_eq!(signals.severity, Severity::NoFailure);
    assert_eq!(signals.recent_write_count, 1);
}

#[test]
fn responses_builtin_tool_failures_escalate() {
    let mut cases = Vec::new();
    for (status, output) in [
        (
            "failed",
            "Synthetic dependency unavailable; retry with the recovery path.",
        ),
        (
            "completed",
            "Synthetic dependency unavailable; retry with the recovery path.",
        ),
        ("failed", ""),
    ] {
        cases.push((
            json!({
                "type": "apply_patch_call_output",
                "status": status,
                "output": output,
            }),
            if status == "failed" {
                Severity::Hard
            } else {
                Severity::NoFailure
            },
        ));
    }
    for (outcome, stdout, stderr, severity) in [
        (
            json!({"type": "exit", "exit_code": 1}),
            "",
            "",
            Severity::Soft,
        ),
        (
            json!({"type": "exit", "exit_code": 1}),
            "",
            " \n",
            Severity::Soft,
        ),
        (
            json!({"type": "exit", "exit_code": 1}),
            "",
            "command failed",
            Severity::Hard,
        ),
        (json!({"type": "timeout"}), "", "", Severity::Hard),
        (
            json!({"type": "exit", "exit_code": 0}),
            "done",
            "",
            Severity::NoFailure,
        ),
        (
            json!({"type": "exit", "exit_code": 0}),
            "Traceback (most recent call last):",
            "",
            Severity::Hard,
        ),
        (
            json!({"type": "exit", "exit_code": 0}),
            "",
            "Traceback (most recent call last):",
            Severity::Hard,
        ),
    ] {
        cases.push((
            json!({
                "type": "shell_call_output",
                "output": [
                    {"stdout": stdout, "stderr": stderr, "outcome": outcome},
                    {"stdout": "", "stderr": "", "outcome": {"type": "exit", "exit_code": 0}}
                ],
            }),
            severity,
        ));
    }
    let responses_signals = |input: &[Value]| {
        let body = json!({ "input": input });
        let conversation = crate::decode::decode(Format::OpenAiResponses, &body).unwrap();
        ToolSignals::from_conversation(&conversation, window(3))
    };
    for (raw, severity) in cases {
        let is_error = severity >= Severity::Hard;
        let mut input: Vec<Value> = ["call_1", "call_2"]
            .into_iter()
            .map(|call_id| {
                let mut item = raw.clone();
                item["call_id"] = json!(call_id);
                item
            })
            .collect();
        let signal = responses_signals(&input);
        assert_eq!(signal.severity, severity, "{raw}");
        assert_eq!(signal.repeated_failure, is_error, "{raw}");
        assert_eq!(
            matches!(
                pick_tier(&signal, &Signals::from_tool_signals(&signal), 0.5),
                PickOutcome::Override(_)
                    | PickOutcome::Scored {
                        tier: Tier::Frontier,
                        ..
                    }
            ),
            is_error,
            "{raw}"
        );

        let mut success = match raw["type"].as_str() {
            Some("apply_patch_call_output") => json!({
                "type": "apply_patch_call_output", "status": "completed", "output": ""
            }),
            Some("shell_call_output") => json!({
                "type": "shell_call_output",
                "output": [{"stdout": "", "stderr": "", "outcome": {"type": "exit", "exit_code": 0}}]
            }),
            _ => unreachable!(),
        };
        for index in 0..3 {
            success["call_id"] = json!(format!("success_{index}"));
            input.push(success.clone());
        }
        let recovered = responses_signals(&input);
        assert_eq!(recovered.severity, Severity::NoFailure, "{raw}");
        assert!(!recovered.repeated_failure, "{raw}");
    }
}

#[test]
fn recent_window_counts_only_last_default_window_tool_calls() {
    let request = with_messages(vec![
        call_named("Write"),
        result_text("ok"),
        call_named("Write"),
        result_text("ok"),
        call_named("Write"),
        result_text("ok"),
        call_named("Write"),
        result_text("ok"),
        call_named("Write"),
        result_text("ok"),
        call_named("Edit"),
        result_text("ok"),
    ]);
    let signals = ToolSignals::from_conversation(&request, WINDOW);
    assert_eq!(signals.recent_write_count, 2);
    assert_eq!(signals.recent_edit_count, 1);
}

#[test]
fn codex_apply_patch_counts_as_an_edit() {
    let request = with_messages(vec![
        call_named("apply_patch"),
        result_text("Success. Updated the file"),
    ]);
    let signals = ToolSignals::from_conversation(&request, WINDOW);
    assert_eq!(signals.recent_edit_count, 1);
}

fn exec_command(cmd: Value) -> Message {
    Message {
        role: Role::Assistant,
        content: vec![ContentBlock::ToolCall(ToolCall {
            id: String::new(),
            name: "exec_command".to_string(),
            arguments: cmd,
        })],
    }
}

#[test]
fn codex_exec_command_is_classified() {
    let args = json!(r#"{"cmd":"sed -i s/a/b/ src/lib.rs","workdir":"/x"}"#);
    let request = with_messages(vec![exec_command(args), result_text("ok")]);
    assert_eq!(
        ToolSignals::from_conversation(&request, WINDOW).recent_edit_count,
        1
    );
}

#[test]
fn python_write_expressions_need_a_python_command() {
    let write = with_messages(vec![
        exec_command(json!({"cmd": "python3 - <<'PY'\np.write_text(s)\nPY"})),
        result_text("ok"),
    ]);
    assert_eq!(
        ToolSignals::from_conversation(&write, WINDOW).recent_write_count,
        1
    );

    let search = with_messages(vec![
        exec_command(json!({"cmd": "grep -R '.write(' src"})),
        result_text("ok"),
    ]);
    assert_eq!(
        ToolSignals::from_conversation(&search, WINDOW).recent_write_count,
        0
    );
}

#[test]
fn recent_window_size_is_caller_overridable() {
    let request = with_messages(vec![
        call_named("Write"),
        result_text("ok"),
        call_named("Write"),
        result_text("ok"),
        call_named("Write"),
        result_text("ok"),
        call_named("Write"),
        result_text("ok"),
        call_named("Write"),
        result_text("ok"),
        call_named("Edit"),
        result_text("ok"),
    ]);
    let narrow = ToolSignals::from_conversation(&request, window(3));
    assert_eq!(narrow.recent_write_count, 2);
    assert_eq!(narrow.recent_edit_count, 1);

    let wide = ToolSignals::from_conversation(&request, window(6));
    assert_eq!(wide.recent_write_count, 5);
    assert_eq!(wide.recent_edit_count, 1);
}

#[test]
fn compaction_marker_sets_compacted() {
    let request = with_messages(vec![
        Message::text(
            Role::User,
            "This session is being continued from a previous conversation that ran out of context.",
        ),
        Message::text(Role::User, "Continue with the next task"),
        bash("ls"),
    ]);
    assert!(ToolSignals::from_conversation(&request, WINDOW).compacted);
}

#[test]
fn hermes_compaction_headers_set_compacted() {
    for header in [
        "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below.",
        "[STILL IN PROGRESS \u{2014} this is the active request, restated after the compaction boundary because it was not finished yet. Continue it\u{3b} do not start over.]",
    ] {
        for role in [Role::User, Role::Assistant] {
            let request = with_messages(vec![
                Message::text(role, format!("{header}\nContinue the task.")),
                bash("ls"),
            ]);
            assert!(ToolSignals::from_conversation(&request, WINDOW).compacted);
        }
        let request = with_messages(vec![Message::text(
            Role::User,
            format!("Prior context.\n\n  {header}\nContinue the task."),
        )]);
        assert!(ToolSignals::from_conversation(&request, WINDOW).compacted);
        let request = with_messages(vec![result_text(header)]);
        assert!(!ToolSignals::from_conversation(&request, WINDOW).compacted);
    }
}

#[test]
fn ordinary_compaction_text_stays_uncompacted() {
    for text in [
        "The task is still in progress after the compaction boundary.",
        "Explain [CONTEXT COMPACTION \u{2014} REFERENCE ONLY] in the docs.",
        "[STILL IN PROGRESS] Continue the task.",
    ] {
        let request = with_messages(vec![Message::text(Role::User, text)]);
        assert!(!ToolSignals::from_conversation(&request, WINDOW).compacted);
    }
}

#[test]
fn no_compaction_marker_stays_uncompacted() {
    let request = with_messages(vec![
        Message::text(Role::User, "Write a script that parses the log file."),
        bash("ls"),
    ]);
    assert!(!ToolSignals::from_conversation(&request, WINDOW).compacted);
}

#[test]
fn bash_heredoc_counts_as_write() {
    let request = with_messages(vec![bash("cat > /tmp/test.py <<'EOF'\nprint(1)\nEOF")]);
    let signals = ToolSignals::from_conversation(&request, WINDOW);
    assert_eq!(
        signals.recent_write_count, 1,
        "Bash heredoc should bucket into write_count"
    );
    assert_eq!(signals.recent_edit_count, 0);
}

#[test]
fn bash_sed_inplace_counts_as_edit() {
    let request = with_messages(vec![bash("sed -i 's/foo/bar/g' /app/file.py")]);
    let signals = ToolSignals::from_conversation(&request, WINDOW);
    assert_eq!(
        signals.recent_edit_count, 1,
        "Bash sed -i should bucket into edit_count"
    );
    assert_eq!(signals.recent_write_count, 0);
}

#[test]
fn bash_non_mutating_does_not_count() {
    let request = with_messages(vec![bash("ls -la /app"), bash("cat /app/main.py")]);
    let signals = ToolSignals::from_conversation(&request, WINDOW);
    assert_eq!(signals.recent_write_count, 0);
    assert_eq!(signals.recent_edit_count, 0);
}

#[test]
fn anthropic_bash_heredoc_extracts_command() {
    let request = with_messages(vec![bash("cat > /tmp/foo.txt << 'EOF'\nhi\nEOF")]);
    let signals = ToolSignals::from_conversation(&request, WINDOW);
    assert_eq!(
        signals.recent_write_count, 1,
        "Anthropic Bash heredoc must also be detected"
    );
}

#[test]
fn recent_window_falls_back_to_full_history_when_short() {
    let request = with_messages(vec![call_named("Write")]);
    let signals = ToolSignals::from_conversation(&request, WINDOW);
    assert_eq!(signals.recent_write_count, 1);
    assert_eq!(signals.recent_edit_count, 0);
}

#[test]
fn clean_tool_results_have_zero_severity() {
    let request = with_messages(vec![result_text("output ok"), result_text("another ok")]);
    let signals = ToolSignals::from_conversation(&request, WINDOW);
    assert_eq!(signals.severity, Severity::NoFailure);
}

#[test]
fn todowrite_classifies_as_plan() {
    assert_eq!(call_kind("TodoWrite", None), ToolKind::Plan);
    assert_eq!(call_kind("todo_write", None), ToolKind::Plan);
}

#[test]
fn codex_update_plan_classifies_as_plan() {
    assert_eq!(call_kind("update_plan", None), ToolKind::Plan);
}

#[test]
fn codex_shell_command_runs_bash_pattern_match() {
    assert_eq!(
        call_kind("shell_command", Some("cat > /app/foo.py <<'eof'\nx=1\neof")),
        ToolKind::Write,
    );
    assert_eq!(call_kind("shell_command", Some("ls /app")), ToolKind::Read,);
    assert_eq!(
        call_kind("shell_command", Some("./run_tests.sh")),
        ToolKind::Unknown,
    );
}

#[test]
fn text_editor_view_is_a_read() {
    for name in ["str_replace_based_edit_tool", "text_editor"] {
        assert_eq!(call_kind(name, Some("view")), ToolKind::Read);
        for command in [
            Some("create"),
            Some("insert"),
            Some("str_replace"),
            Some("undo_edit"),
            None,
        ] {
            assert_eq!(call_kind(name, command), ToolKind::Edit,);
        }
    }

    let arguments = [
        json!({"command": "view", "path": "/app/main.py"}),
        json!(r#"{"command":"view","path":"/app/main.py"}"#),
    ];
    for arguments in arguments {
        let call = Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolCall(ToolCall {
                id: String::new(),
                name: "str_replace_based_edit_tool".to_string(),
                arguments,
            })],
        };
        let request = with_messages(vec![call, result_text("print('hi')")]);
        let signals = ToolSignals::from_conversation(&request, WINDOW);
        assert_eq!(signals.recent_read_count, 1);
        assert_eq!(signals.recent_edit_count, 0);
    }
}

#[test]
fn read_tool_classifies_as_read() {
    assert_eq!(call_kind("Read", None), ToolKind::Read);
    assert_eq!(call_kind("View", None), ToolKind::Read);
}

#[test]
fn hermes_tool_names_classify() {
    assert_eq!(call_kind("write_file", None), ToolKind::Write);
    assert_eq!(call_kind("patch", None), ToolKind::Edit);
    assert_eq!(call_kind("read_file", None), ToolKind::Read);
    assert_eq!(call_kind("search_files", None), ToolKind::Read);
    assert_eq!(
        call_kind("terminal", Some("sed -i 's/a/b/' /app/x.py")),
        ToolKind::Edit,
    );
    assert_eq!(call_kind("terminal", Some("grep foo /app")), ToolKind::Read,);
    assert_eq!(
        call_kind("terminal", Some("./run_tests.sh")),
        ToolKind::Unknown,
    );
}

#[test]
fn bash_read_patterns_classify_as_read() {
    let cases = [
        "cat /etc/passwd",
        "grep foo bar.txt",
        "ls /app",
        "find . -name '*.py'",
    ];
    for cmd in cases {
        assert_eq!(
            call_kind("Bash", Some(cmd)),
            ToolKind::Read,
            "expected Read for {cmd}"
        );
    }
}

#[test]
fn codex_inspection_commands_classify_as_read() {
    let cases = [
        "sed -n '1,80p' src/lib.rs",
        "rg -n 'needle' src",
        "nl -ba src/lib.rs",
        "cat package.json",
        "jq '.scripts' package.json",
        "git status --short",
        "git log --oneline -5",
        "git show HEAD:src/lib.rs",
        "git branch --show-current",
        "git remote -v",
        "git config --get remote.origin.url",
    ];
    for command in cases {
        assert_eq!(
            call_kind("exec_command", Some(command)),
            ToolKind::Read,
            "expected Read for {command}"
        );
    }
}

#[test]
fn quoted_shell_separators_do_not_create_commands() {
    for command in ["rg 'foo|rm obsolete.rs'", "rg \"foo; rm obsolete.rs\""] {
        assert_eq!(
            call_kind("exec_command", Some(command)),
            ToolKind::Read,
            "quoted text must not be parsed as a command: {command}"
        );
    }
}

#[test]
fn codex_shell_mutations_classify_as_production() {
    let writes = [
        "cp source.rs destination.rs",
        "mkdir -p src/generated",
        "touch src/generated/mod.rs",
        "git show HEAD:file.rs > file.rs",
        "node <<'node'\nfs.writefilesync('file.js', text)\nnode",
    ];
    for command in writes {
        assert_eq!(
            call_kind("exec_command", Some(command)),
            ToolKind::Write,
            "expected Write for {command}"
        );
    }

    let edits = [
        "mv old.rs new.rs",
        "rm obsolete.rs",
        "gofmt -w main.go",
        "cargo fmt",
        "ruff check --fix src",
        "perl -0pi -e 's/old/new/' src/lib.rs",
        "npx prettier --write src/lib.ts",
        "uv run ruff format src",
        "git apply fix.patch",
    ];
    for command in edits {
        assert_eq!(
            call_kind("exec_command", Some(command)),
            ToolKind::Edit,
            "expected Edit for {command}"
        );
    }
}

#[test]
fn formatter_checks_are_not_edits() {
    for command in [
        "cargo fmt --check",
        "ruff format --check src",
        "black --check src",
    ] {
        assert_ne!(
            call_kind("exec_command", Some(command)),
            ToolKind::Edit,
            "read-only formatter check must not be Edit: {command}"
        );
    }
}

#[test]
fn embedded_comparison_is_not_a_shell_write() {
    let command = "node <<'node'\nif (index > 0) console.log(index)\nnode";
    assert_eq!(call_kind("exec_command", Some(command)), ToolKind::Unknown);
}

#[test]
fn bash_write_precedence_over_read() {
    assert_eq!(
        call_kind("Bash", Some("cat /etc/hosts > /tmp/out")),
        ToolKind::Write,
    );
}

#[test]
fn recent_window_tracks_todowrite_and_read() {
    let request = with_messages(vec![
        bash("make"),
        result_text("ok"),
        call_named("TodoWrite"),
        result_text("ok"),
        call_named("Read"),
        result_text("ok"),
        call_named("TodoWrite"),
        result_text("ok"),
    ]);
    let signals = ToolSignals::from_conversation(&request, WINDOW);
    assert_eq!(signals.recent_plan_count, 2);
    assert_eq!(signals.recent_read_count, 1);
}

#[test]
fn a_namespaced_write_tool_counts_as_a_write() {
    let signals = ToolSignals::from_conversation(
        &call_with_result(call_named("mcp__fs__write_file"), result_text("ok")),
        WINDOW,
    );
    assert_eq!(signals.recent_write_count, 1);
}

#[test]
fn hermes_read_that_says_success_false_counts_its_output() {
    let output = json!({
        "output": "Traceback (most recent call last):\nMemoryError\n",
        "exit_code": 0,
        "success": false,
        "error": null,
    });
    let call = Message {
        role: Role::Assistant,
        content: vec![ContentBlock::ToolCall(ToolCall {
            id: String::new(),
            name: "terminal".to_string(),
            arguments: json!({"command": "cat run.log"}),
        })],
    };
    let signals = ToolSignals::from_conversation(
        &call_with_result(call, result_text(&output.to_string())),
        WINDOW,
    );
    assert_eq!(signals.severity, Severity::Critical);
}

#[test]
fn fetched_page_text_does_not_count_as_a_failure() {
    let page = "fatal runtime error: out of memory, raise the limit";
    for name in [
        "web_fetch",
        "WebFetch",
        "WebSearch",
        "webfetch",
        "mcp__fetch__fetch",
    ] {
        let request = call_with_result(call_named(name), result_text(page));
        let signal = ToolSignals::from_conversation(&request, WINDOW);
        assert_eq!(signal.severity, Severity::NoFailure, "{name}");
        assert_eq!(signal.recent_read_count, 0, "{name}");
    }
    let request = call_with_result(bash("node build.js"), result_text(page));
    assert_eq!(
        ToolSignals::from_conversation(&request, WINDOW).severity,
        Severity::Critical
    );
    let request = call_with_result(call_named("run_tests"), result_text(page));
    assert_eq!(
        ToolSignals::from_conversation(&request, WINDOW).severity,
        Severity::Critical
    );
}

#[test]
fn fetched_page_that_names_a_nonzero_exit_status_counts_in_full() {
    let page = "Traceback (most recent call last):\nError: command failed with exit code 2";
    let request = call_with_result(call_named("web_fetch"), result_text(page));
    assert_eq!(
        ToolSignals::from_conversation(&request, WINDOW).severity,
        Severity::Hard
    );
}

proptest! {
    #[test]
    fn typescript_fingerprints_preserve_codes_and_multiplicity_across_locations(
        code in 1000u32..9999,
        row in 1u32..=9999,
        column in 1u32..=9999,
    ) {
        let first = format!("file.ts({row},{column}): error TS{code}: incompatible types");
        let moved = format!("file.ts:1:1 - error TS{code}: incompatible types\nExit code: 2");
        let changed = format!("file.ts({row},{column}): error TS{}: incompatible types", code + 1);
        let fingerprint = |s: &str| failure_fingerprint(s, false).unwrap();
        prop_assert_eq!(fingerprint(&first), fingerprint(&moved));
        prop_assert_ne!(fingerprint(&first), fingerprint(&changed));
        prop_assert_ne!(fingerprint(&first), fingerprint(&format!("{first}\n{first}")));
    }

    #[test]
    fn a_namespaced_tool_name_splits_back_into_its_tool_and_namespace(
        namespace in "(?s).{1,16}",
        tool in "(?s).{1,16}",
        description in proptest::option::of("(?s).{0,16}"),
    ) {
        // The Responses decoder qualifies the call's name and records the
        // namespace from the tool definitions; splitting must undo both.
        let mut definition = json!({
            "type": "namespace",
            "name": namespace,
            "tools": [{"type": "function", "name": tool}],
        });
        if let Some(description) = &description {
            definition["description"] = json!(description);
        }
        let body = json!({
            "tools": [definition],
            "input": [{
                "type": "function_call",
                "call_id": "c",
                "name": tool,
                "namespace": namespace,
                "arguments": "{}",
            }],
        });
        let conversation = crate::decode::decode(Format::OpenAiResponses, &body).unwrap();
        let ContentBlock::ToolCall(call) = &conversation.messages[0].content[0] else {
            panic!("expected the call: {conversation:?}");
        };
        prop_assert_eq!(
            split_qualified_name(&conversation.tool_namespaces, &call.name),
            Some((tool.as_str(), namespace.as_str()))
        );
    }

    #[test]
    fn an_mcp_tool_name_gives_back_its_tool(
        // Every `_` is followed by another character: no `__`, no `_` at the end.
        server in "(?:[^_]|_[^_]){0,8}",
        tool in "(?s).{1,16}",
    ) {
        let qualified = format!("mcp__{server}__{tool}");
        prop_assert_eq!(mcp_tool_name(&qualified), Some(tool.as_str()));
    }
}
