// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified by Phantom: moved out of tool_signals.rs, which Phantom adapted from
// Switchyard's crates/libsy/src/algorithms/util/tool_signals.rs; its header
// says what changed.
// This part holds the error table and its checks.

//! How badly a tool result failed, read from its text.
//!
//! [`error_kinds_in`] matches the text against the error table and a few
//! line checks: compiler, runtime, patch and "not found" errors, and a
//! nonzero exit status. Each [`ErrorKind`] has one [`Severity`], and a result
//! is as severe as its worst kind ([`worst_severity`]).
//! [`failure_fingerprint`] reduces a failure to a form that matches when the
//! same failure comes back.

use regex::Regex;
use serde_json::Value;
use std::sync::LazyLock;

/// How badly a tool result failed. Each variant is worse than the one before,
/// and the worst result among the newest few sets a request's severity.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub enum Severity {
    #[default]
    NoFailure,
    Soft,
    Hard,
    Critical,
}

impl Severity {
    /// The weight the score gives this severity: 0, 0.3, 0.7 or 1. The weights
    /// are `f32`, so read as `f64` they keep the `f32` rounding: 0.7 reads as
    /// 0.699999988.
    pub fn weight(self) -> f32 {
        self.reported_weight() as f32
    }

    pub fn reported_weight(self) -> f64 {
        match self {
            Self::NoFailure => 0.0,
            Self::Soft => 0.3,
            Self::Hard => 0.7,
            Self::Critical => 1.0,
        }
    }
}

/// A kind of error that a tool result's text shows.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ErrorKind {
    OutOfMemory,
    ConnectionRefused,
    Traceback,
    ImportError,
    CommandNotFound,
    AssertionError,
    ValueError,
    SyntaxError,
    Timeout,
    NoSuchFile,
    NonzeroExit,
    /// A tool's JSON result says `"success": false` or holds an `error`.
    ToolError,
    CompileError,
    RuntimeException,
    RuntimePanic,
    PatchError,
}

impl ErrorKind {
    fn severity(self) -> Severity {
        match self {
            Self::OutOfMemory => Severity::Critical,
            Self::ConnectionRefused
            | Self::Traceback
            | Self::ImportError
            | Self::CommandNotFound
            | Self::AssertionError
            | Self::ValueError
            | Self::SyntaxError
            | Self::Timeout
            | Self::NoSuchFile
            | Self::ToolError
            | Self::CompileError
            | Self::RuntimeException
            | Self::RuntimePanic
            | Self::PatchError => Severity::Hard,
            Self::NonzeroExit => Severity::Soft,
        }
    }
}

/// The phrases that show each kind of error in lowercased text.
static ERROR_PATTERNS: &[(ErrorKind, &[&str])] = &[
    (
        ErrorKind::OutOfMemory,
        &["out of memory", "memoryerror", "cannot allocate memory"],
    ),
    (
        ErrorKind::ConnectionRefused,
        &[
            "connection refused",
            "connectionrefusederror",
            "econnrefused",
        ],
    ),
    (ErrorKind::Traceback, &["traceback (most recent call last)"]),
    (
        ErrorKind::ImportError,
        &["modulenotfounderror:", "importerror:", "no module named "],
    ),
    (
        ErrorKind::CommandNotFound,
        &["command not found", "/usr/bin/env: "],
    ),
    (ErrorKind::AssertionError, &["assertionerror"]),
    (ErrorKind::ValueError, &["valueerror:"]),
    (ErrorKind::SyntaxError, &["syntaxerror:"]),
    (
        ErrorKind::Timeout,
        &[
            "timed out",
            "timeouterror",
            "timeout expired",
            "deadline exceeded",
        ],
    ),
    (
        ErrorKind::NoSuchFile,
        &[
            "filenotfounderror:",
            "no such file or directory",
            "file does not exist",
        ],
    ),
    (ErrorKind::NonzeroExit, &["returned non-zero"]),
];

static NONZERO_EXIT_PHRASES: &[&str] = &[
    "exit code",
    "exit status",
    "exited with code",
    "exited with status",
];

pub(super) fn is_missing_file(text: &str) -> bool {
    let lower = text.to_lowercase();
    // The OS error from shell tools, and Claude Code's Read tool message.
    lower.contains("no such file or directory") || lower.contains("file does not exist")
}

/// The kinds of error the text shows, each once, in a fixed order: the
/// table's kinds first, then those the other checks find.
pub(super) fn error_kinds_in(text: &str) -> Vec<ErrorKind> {
    let lower = text.to_lowercase();
    let mut kinds: Vec<ErrorKind> = ERROR_PATTERNS
        .iter()
        .filter(|(_, phrases)| phrases.iter().any(|phrase| lower.contains(phrase)))
        .map(|&(kind, _)| kind)
        .collect();
    // Hermes can append a loop warning after the JSON result.
    let result = serde_json::Deserializer::from_str(text)
        .into_iter::<Value>()
        .next()
        .and_then(|result| result.ok())
        .unwrap_or_default();
    let nonzero_exit = result["exit_code"].as_i64().is_some_and(|code| code != 0);
    let tool_error = result["success"].as_bool() == Some(false)
        || result["error"]
            .as_str()
            .is_some_and(|error| !error.trim().is_empty());
    for (kind, matched) in [
        (
            ErrorKind::NonzeroExit,
            nonzero_exit || has_nonzero_exit_status(&lower),
        ),
        (ErrorKind::ToolError, tool_error),
        (ErrorKind::CompileError, has_compiler_diagnostic(&lower)),
        (ErrorKind::RuntimeException, has_runtime_exception(&lower)),
        (ErrorKind::RuntimePanic, has_runtime_panic(&lower)),
        (ErrorKind::PatchError, has_patch_failure(&lower)),
        (ErrorKind::CommandNotFound, ends_with_not_found(&lower)),
    ] {
        if matched && !kinds.contains(&kind) {
            kinds.push(kind);
        }
    }
    kinds
}

/// How badly a result that shows these kinds of error failed: the severity of
/// its worst kind, or no failure when it shows none.
pub(super) fn worst_severity(kinds: &[ErrorKind]) -> Severity {
    kinds
        .iter()
        .map(|kind| kind.severity())
        .max()
        .unwrap_or_default()
}

#[derive(Debug, Eq, PartialEq)]
pub(super) struct FailureFingerprint {
    kinds: Vec<ErrorKind>,
    diagnostic: String,
}

/// The fingerprint of a hard failure, or of any result the tool marked as an
/// error. Other results have none.
pub(super) fn failure_fingerprint(text: &str, is_error: bool) -> Option<FailureFingerprint> {
    let mut kinds = error_kinds_in(text);
    if worst_severity(&kinds) < Severity::Hard && !is_error {
        return None;
    }

    let lower = text.to_lowercase();
    if kinds.contains(&ErrorKind::CompileError) {
        let mut errors: Vec<_> = lower.lines().filter_map(typescript_diagnostic).collect();
        if !errors.is_empty() {
            errors.sort_unstable();
            kinds.retain(|kind| !matches!(kind, ErrorKind::NonzeroExit | ErrorKind::ToolError));
            return Some(FailureFingerprint {
                kinds,
                diagnostic: errors.join("\n"),
            });
        }
    }
    let diagnostic = lower
        .lines()
        .find(|line| is_failure_diagnostic(line))
        .or_else(|| lower.lines().find(|line| !line.trim().is_empty()))
        .unwrap_or_default();
    Some(FailureFingerprint {
        kinds,
        diagnostic: normalize_failure_text(diagnostic),
    })
}

fn is_failure_diagnostic(line: &str) -> bool {
    let line = line.trim();
    [
        "error",
        "exception",
        "panic",
        "failed",
        "timed out",
        "timeout",
        "connection refused",
        "cannot allocate memory",
        "out of memory",
        "not found",
    ]
    .iter()
    .any(|marker| line.contains(marker))
}

fn normalize_failure_text(text: &str) -> String {
    let mut normalized = String::new();
    for word in text.split_whitespace() {
        if !normalized.is_empty() {
            normalized.push(' ');
        }
        let mut in_digits = false;
        if word.starts_with('/') || word.contains("/src/") || word.contains("/tmp/") {
            normalized.push_str("<path>");
            continue;
        }
        for character in word.chars() {
            if character.is_ascii_digit() {
                if !in_digits {
                    normalized.push('#');
                    in_digits = true;
                }
            } else {
                normalized.push(character);
                in_digits = false;
            }
        }
    }
    normalized.chars().take(240).collect()
}

fn typescript_diagnostic(line: &str) -> Option<String> {
    if !line.contains("error ts") {
        return None;
    }
    static DIAGNOSTIC: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(.+?\.[cm]?[jt]sx?)(?:\([0-9]+,[0-9]+\):|:[0-9]+:[0-9]+\s+-)\s*error (ts[0-9]{4,5}:.+)$")
            .expect("valid TypeScript diagnostic pattern")
    });
    let parts = DIAGNOSTIC.captures(line.trim())?;
    Some(format!("{} {}", &parts[1], &parts[2]))
}

fn has_compiler_diagnostic(lower: &str) -> bool {
    lower.lines().any(|line| {
        let line = line.trim_start();
        if matches!(
            line,
            "compilation failed" | "error: compilation failed" | "error: could not compile"
        ) || line.starts_with("error: could not compile ")
        {
            return true;
        }

        if typescript_diagnostic(line).is_some() {
            return true;
        }
        let Some(rest) = line.strip_prefix("error[e") else {
            return false;
        };
        let Some((code, _)) = rest.split_once("]:") else {
            return false;
        };
        !code.is_empty() && code.chars().all(|character| character.is_ascii_digit())
    })
}

fn has_runtime_exception(lower: &str) -> bool {
    let has_exception_line = lower.lines().any(|line| {
        let line = line.trim_start();
        [
            "typeerror:",
            "referenceerror:",
            "rangeerror:",
            "runtimeerror:",
            "keyerror:",
            "attributeerror:",
        ]
        .iter()
        .any(|prefix| line.starts_with(prefix))
    });
    has_exception_line && (lower.contains("\n    at ") || lower.contains("\n  at "))
}

fn has_runtime_panic(lower: &str) -> bool {
    lower
        .lines()
        .any(|line| line.trim_start().starts_with("panic: runtime error:"))
        && (lower.contains("\ngoroutine ") || lower.contains("[signal sig"))
}

fn has_patch_failure(lower: &str) -> bool {
    lower.lines().any(|line| {
        let line = line.trim_start();
        line.starts_with("error: patch failed:")
            || line.starts_with("patch failed:")
            || line.contains(": patch does not apply")
            || line.starts_with("invalid context")
    })
}

fn ends_with_not_found(lower: &str) -> bool {
    lower
        .lines()
        .any(|line| line.trim_end().ends_with(": not found"))
}

/// Codex includes "Process exited with code 0" on clean tool results, so exit
/// phrases must parse their numeric status instead of matching the phrase alone.
pub(super) fn has_nonzero_exit_status(lower: &str) -> bool {
    NONZERO_EXIT_PHRASES
        .iter()
        .any(|phrase| phrase_followed_by_nonzero_integer(lower, phrase))
}

fn phrase_followed_by_nonzero_integer(lower: &str, phrase: &str) -> bool {
    let mut cursor = 0usize;
    while let Some(rel) = lower[cursor..].find(phrase) {
        let value_start = cursor + rel + phrase.len();
        let rest = lower[value_start..].trim_start_matches(|c: char| {
            c.is_ascii_whitespace() || matches!(c, ':' | '=' | '\'' | '"' | '`')
        });
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() && digits.chars().any(|d| d != '0') {
            return true;
        }
        cursor = value_start;
    }
    false
}
