// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified by Phantom: written from three Switchyard files, keeping their
// rules and order.
// - crates/libsy/src/algorithms/stage.rs: `StageRouterConfig::new` defaults,
//   the threshold and hold checks in `build_stage_route`, and `FallOpen`.
// - crates/libsy/src/algorithms/util/stage.rs: `StageClassifier`'s hold rules
//   (`consume_hold`, `set_hold`, and its `process` and `score` methods).
// - crates/libsy/src/algorithms/fall_through.rs: one state per session id and
//   the one-hour expiry (`session_state`).
// Switchyard runs these as an async cascade of processors and classifiers
// over a string-keyed state map, with model calls, judges, notes and metrics.
// Here they are one plain function over one number per session (the requests
// left on hold), with no tokio. The sessions live in a moka cache instead of
// Switchyard's map and hourly sweep (`remove_inactive_sessions`): a session
// unused for an hour is gone at its next request, and the cache keeps at most
// `MAX_SESSIONS`. Switchyard also remembered each session's last tier to clear
// or rearm the hold on a switch; with Phantom's settings that never changed an
// answer, so it is gone.

//! The router: one request in, one tier out.
//!
//! For each request it:
//! 1. looks up how many more requests the session holds on Frontier,
//! 2. if any, uses one up and answers Frontier,
//! 3. otherwise reads the tool signals and scores them (`scoring.rs`),
//! 4. falls back to Standard when nothing decided,
//! 5. and starts a new hold when the request moved up.

use std::num::NonZeroUsize;
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use moka::sync::Cache;
use serde_json::Value;

use crate::conversation::{Conversation, Format};
use crate::decode::{DecodeError, decode};
use crate::scoring::{OverrideReason, PickOutcome, Signals, Tier, pick_tier};
use crate::tool_signals::ToolSignals;

/// Matches Switchyard's `SESSION_STATE_TTL`.
const SESSION_TTL: Duration = Duration::from_secs(60 * 60);
const MAX_SESSIONS: u64 = 10_000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub confidence_threshold: f64,
    /// How many of the newest tool calls, and of the newest tool results, the
    /// signals read.
    pub recent_window: NonZeroUsize,
    pub capable_hold_turns: u32,
}

/// The router's answer for one request, and why. Each kind of answer carries
/// what it was decided on, and nothing else.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decision {
    /// Frontier, because an earlier move up still holds the session there. No
    /// signals were read.
    HeldOnFrontier,
    /// Frontier, because one signal settles it alone.
    Override {
        reason: OverrideReason,
        signals: Signals,
    },
    /// The tier the score points to, because its confidence passed the
    /// threshold.
    Scored {
        tier: Tier,
        confidence: f64,
        threshold: f64,
        signals: Signals,
    },
    /// Standard, because nothing decided.
    FallOpen { signals: Signals },
}

impl Decision {
    /// The tier this answer sends the request to.
    pub fn tier(self) -> Tier {
        match self {
            Self::HeldOnFrontier | Self::Override { .. } => Tier::Frontier,
            Self::Scored { tier, .. } => tier,
            Self::FallOpen { .. } => Tier::Standard,
        }
    }

    /// What the Node add-on calls this kind of answer, in its `source` field.
    pub fn source_name(self) -> &'static str {
        match self {
            Self::HeldOnFrontier => "capable_hold",
            Self::Override { .. } => "override",
            Self::Scored { .. } => "dimensions",
            Self::FallOpen { .. } => "fall_open",
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum RouteError {
    Decode(DecodeError),
    InvalidSessionId,
}

impl std::fmt::Display for RouteError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(error) => write!(formatter, "{error}"),
            Self::InvalidSessionId => {
                formatter.write_str("the session id holds a control character")
            }
        }
    }
}

impl std::error::Error for RouteError {}

/// [`Router::new`] refuses a `confidence_threshold` outside 0 to 1, and NaN.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConfidenceThresholdOutOfRange {
    pub confidence_threshold: f64,
}

impl std::fmt::Display for ConfidenceThresholdOutOfRange {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "confidence_threshold must be between 0 and 1, got {}",
            self.confidence_threshold
        )
    }
}

impl std::error::Error for ConfidenceThresholdOutOfRange {}

pub struct Router {
    settings: Settings,
    #[cfg(not(target_arch = "wasm32"))]
    held_requests_by_session: Cache<String, u32>,
}

impl Router {
    pub fn new(settings: Settings) -> Result<Self, ConfidenceThresholdOutOfRange> {
        Self::with_session_limits(settings, SESSION_TTL, MAX_SESSIONS)
    }

    fn with_session_limits(
        settings: Settings,
        session_ttl: Duration,
        max_sessions: u64,
    ) -> Result<Self, ConfidenceThresholdOutOfRange> {
        if !(0.0..=1.0).contains(&settings.confidence_threshold) {
            return Err(ConfidenceThresholdOutOfRange {
                confidence_threshold: settings.confidence_threshold,
            });
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (session_ttl, max_sessions);
        Ok(Self {
            settings,
            #[cfg(not(target_arch = "wasm32"))]
            held_requests_by_session: Cache::builder()
                .time_to_idle(session_ttl)
                .max_capacity(max_sessions)
                .build(),
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn route_request(
        &mut self,
        format: Format,
        body: &Value,
        session_id: Option<&str>,
    ) -> Result<Decision, RouteError> {
        let conversation = decode(format, body).map_err(RouteError::Decode)?;
        let session = session_key(session_id)?;
        Ok(self.route(&conversation, session))
    }

    pub fn route_with_hold(
        &self,
        format: Format,
        body: &Value,
        held_requests: u32,
    ) -> Result<(Decision, u32), RouteError> {
        let conversation = decode(format, body).map_err(RouteError::Decode)?;
        let mut held = held_requests;
        let decision = decide(&self.settings, &mut held, &conversation);
        Ok((decision, held))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn route(&mut self, conversation: &Conversation, session_id: Option<&str>) -> Decision {
        let Some(id) = session_id else {
            return decide(&self.settings, &mut 0, conversation);
        };
        let mut held_requests = self.held_requests_by_session.get(id).unwrap_or(0);
        let decision = decide(&self.settings, &mut held_requests, conversation);
        if held_requests > 0 {
            self.held_requests_by_session
                .insert(id.to_string(), held_requests);
        } else {
            self.held_requests_by_session.invalidate(id);
        }
        decision
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn session_key(raw: Option<&str>) -> Result<Option<&str>, RouteError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    if raw
        .bytes()
        .any(|byte| (byte < 0x20 && byte != b'\t') || byte == 0x7f)
    {
        return Err(RouteError::InvalidSessionId);
    }
    if !raw.is_ascii() {
        return Ok(None);
    }
    let trimmed = raw.trim();
    Ok((!trimmed.is_empty()).then_some(trimmed))
}

fn decide(settings: &Settings, held_requests: &mut u32, conversation: &Conversation) -> Decision {
    if *held_requests > 0 {
        *held_requests -= 1;
        return Decision::HeldOnFrontier;
    }
    let tool_signals = ToolSignals::from_conversation(conversation, settings.recent_window);
    let signals = Signals::from_tool_signals(&tool_signals);
    let threshold = settings.confidence_threshold;
    let decision = match pick_tier(&tool_signals, &signals, threshold) {
        PickOutcome::Override(reason) => Decision::Override { reason, signals },
        PickOutcome::Scored { tier, confidence } => Decision::Scored {
            tier,
            confidence,
            threshold,
            signals,
        },
        PickOutcome::Undecided => Decision::FallOpen { signals },
    };
    if decision.tier() == Tier::Frontier {
        *held_requests = settings.capable_hold_turns;
    }
    decision
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversation::{
        ContentBlock, Message, Role, ToolCall, ToolResult, ToolResultOrigin,
    };
    use crate::tool_signals::Severity;
    use proptest::collection::vec;
    use proptest::prelude::*;
    use serde_json::json;

    const BALANCED: Settings = Settings {
        confidence_threshold: 0.5,
        recent_window: NonZeroUsize::new(3).unwrap(),
        capable_hold_turns: 2,
    };

    fn call(id: &str) -> Message {
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolCall(ToolCall {
                id: id.to_string(),
                name: "bash".to_string(),
                arguments: json!({}),
            })],
        }
    }

    fn result(id: &str, text: &str) -> Message {
        Message {
            role: Role::User,
            content: vec![ContentBlock::ToolResult(ToolResult {
                tool_call_id: id.to_string(),
                content: vec![ContentBlock::Text {
                    text: text.to_string(),
                }],
                is_error: None,
                origin: ToolResultOrigin::AgentDefinedTool,
            })],
        }
    }

    fn conversation(messages: Vec<Message>) -> Conversation {
        Conversation {
            messages,
            ..Conversation::default()
        }
    }

    fn critical() -> Conversation {
        conversation(vec![
            Message::text(Role::User, "Fix the build"),
            call("c1"),
            result("c1", "out of memory"),
        ])
    }

    fn quiet() -> Conversation {
        conversation(vec![Message::text(Role::User, "Fix the build")])
    }

    fn sources(
        router: &mut Router,
        session: Option<&str>,
        requests: &[Conversation],
    ) -> Vec<&'static str> {
        requests
            .iter()
            .map(|request| router.route(request, session).source_name())
            .collect()
    }

    /// The signals a decision was made on. A held request reads none.
    fn signals_weighed(decision: Decision) -> Option<Signals> {
        match decision {
            Decision::HeldOnFrontier => None,
            Decision::Override { signals, .. }
            | Decision::Scored { signals, .. }
            | Decision::FallOpen { signals } => Some(signals),
        }
    }

    #[test]
    fn a_new_request_with_no_tool_activity_falls_open_to_standard() {
        let mut router = Router::new(BALANCED).unwrap();
        let decision = router.route(&quiet(), None);
        assert_eq!(decision.tier(), Tier::Standard);
        assert!(
            matches!(decision, Decision::FallOpen { .. }),
            "{decision:?}"
        );
    }

    #[test]
    fn a_move_up_holds_frontier_for_two_more_requests() {
        let mut router = Router::new(BALANCED).unwrap();
        let requests = [critical(), quiet(), quiet(), quiet()];
        assert_eq!(
            sources(&mut router, Some("s"), &requests),
            ["override", "capable_hold", "capable_hold", "fall_open"]
        );
    }

    #[test]
    fn a_hold_of_zero_holds_nothing() {
        let settings = Settings {
            capable_hold_turns: 0,
            ..BALANCED
        };
        let mut router = Router::new(settings).unwrap();
        assert_eq!(
            sources(&mut router, Some("s"), &[critical(), quiet()]),
            ["override", "fall_open"]
        );
    }

    #[test]
    fn without_a_session_nothing_is_held() {
        let mut router = Router::new(BALANCED).unwrap();
        assert_eq!(
            sources(&mut router, None, &[critical(), quiet()]),
            ["override", "fall_open"]
        );
    }

    #[test]
    fn sessions_do_not_share_state() {
        let mut router = Router::new(BALANCED).unwrap();
        sources(&mut router, Some("a"), &[critical()]);
        assert_eq!(sources(&mut router, Some("b"), &[quiet()]), ["fall_open"]);
        assert_eq!(
            sources(&mut router, Some("a"), &[quiet()]),
            ["capable_hold"]
        );
    }

    #[test]
    fn a_dimensions_decision_carries_its_confidence_and_threshold() {
        let settings = Settings {
            confidence_threshold: 0.2,
            ..BALANCED
        };
        let mut router = Router::new(settings).unwrap();
        let hard_error = conversation(vec![
            Message::text(Role::User, "Fix the build"),
            call("c1"),
            result("c1", "Traceback (most recent call last):\nError"),
        ]);
        let decision = router.route(&hard_error, None);
        let Decision::Scored {
            tier,
            confidence,
            threshold,
            ..
        } = decision
        else {
            panic!("expected a scored decision: {decision:?}");
        };
        assert_eq!(tier, Tier::Frontier);
        assert_eq!(threshold, 0.2);
        assert!(confidence > 0.2, "{confidence}");
    }

    #[test]
    fn a_decision_names_its_override_and_carries_the_signals_it_weighed() {
        let mut router = Router::new(BALANCED).unwrap();
        let moved = router.route(&critical(), Some("s"));
        let Decision::Override { reason, signals } = moved else {
            panic!("expected an override: {moved:?}");
        };
        assert_eq!(reason, OverrideReason::CriticalError);
        assert_eq!(signals.severity, Severity::Critical);
        let held = router.route(&quiet(), Some("s"));
        assert_eq!(held, Decision::HeldOnFrontier);
        assert_eq!(signals_weighed(held), None);
    }

    #[test]
    fn only_a_threshold_from_zero_to_one_is_accepted() {
        for threshold in [-0.1, 1.1, f64::NAN] {
            let settings = Settings {
                confidence_threshold: threshold,
                ..BALANCED
            };
            let error = Router::new(settings).err().expect("refused");
            assert_eq!(
                error.to_string(),
                format!("confidence_threshold must be between 0 and 1, got {threshold}")
            );
        }
        for threshold in [0.0, 1.0] {
            let settings = Settings {
                confidence_threshold: threshold,
                ..BALANCED
            };
            assert!(Router::new(settings).is_ok());
        }
    }

    fn sessions_kept(router: &Router) -> u64 {
        router.held_requests_by_session.run_pending_tasks();
        router.held_requests_by_session.entry_count()
    }

    #[test]
    fn a_session_left_idle_past_its_ttl_starts_over() {
        let ttl = Duration::from_millis(200);
        let mut router = Router::with_session_limits(BALANCED, ttl, 100).unwrap();
        router.route(&critical(), Some("s"));
        std::thread::sleep(ttl * 2);
        assert_eq!(sources(&mut router, Some("s"), &[quiet()]), ["fall_open"]);
    }

    #[test]
    fn a_session_in_use_keeps_its_hold_past_its_ttl() {
        let settings = Settings {
            capable_hold_turns: 8,
            ..BALANCED
        };
        let ttl = Duration::from_millis(500);
        let mut router = Router::with_session_limits(settings, ttl, 100).unwrap();
        router.route(&critical(), Some("s"));
        for _ in 0..8 {
            std::thread::sleep(ttl / 5);
            assert_eq!(
                sources(&mut router, Some("s"), &[quiet()]),
                ["capable_hold"]
            );
        }
    }

    #[test]
    fn the_router_keeps_no_more_sessions_than_its_capacity() {
        let mut router =
            Router::with_session_limits(BALANCED, Duration::from_secs(60), 10).unwrap();
        for session in 0..50 {
            router.route(&critical(), Some(&session.to_string()));
        }
        assert!((1..=10).contains(&sessions_kept(&router)));
    }

    #[test]
    fn a_session_with_no_hold_left_is_not_kept() {
        let mut router = Router::new(BALANCED).unwrap();
        sources(&mut router, Some("quiet"), &[quiet()]);
        assert_eq!(sessions_kept(&router), 0);
        sources(&mut router, Some("s"), &[critical()]);
        assert_eq!(sessions_kept(&router), 1);
        sources(&mut router, Some("s"), &[quiet(), quiet()]);
        assert_eq!(sessions_kept(&router), 0);
    }

    fn chat_body(messages: Value) -> Value {
        json!({ "model": "phantom", "messages": messages })
    }

    fn critical_body() -> Value {
        chat_body(json!([
            { "role": "user", "content": "Fix the build" },
            { "role": "assistant", "content": null, "tool_calls": [
                { "id": "c1", "type": "function", "function": { "name": "bash", "arguments": "{}" } }
            ] },
            { "role": "tool", "tool_call_id": "c1", "content": "out of memory" }
        ]))
    }

    fn quiet_body() -> Value {
        chat_body(json!([{ "role": "user", "content": "Fix the build" }]))
    }

    #[test]
    fn route_with_hold_starts_the_configured_hold_on_a_move_up() {
        let router = Router::new(BALANCED).unwrap();
        let (decision, held) = router
            .route_with_hold(Format::OpenAiChat, &critical_body(), 0)
            .unwrap();
        assert!(
            matches!(decision, Decision::Override { .. }),
            "{decision:?}"
        );
        assert_eq!(held, BALANCED.capable_hold_turns);
    }

    #[test]
    fn route_with_hold_keeps_a_held_request_on_frontier_and_uses_one_up() {
        let router = Router::new(BALANCED).unwrap();
        let (decision, held) = router
            .route_with_hold(Format::OpenAiChat, &quiet_body(), 2)
            .unwrap();
        assert_eq!(decision, Decision::HeldOnFrontier);
        assert_eq!(decision.tier(), Tier::Frontier);
        assert_eq!(held, 1);
    }

    #[test]
    fn route_with_hold_scores_normally_with_no_hold() {
        let router = Router::new(BALANCED).unwrap();
        let (decision, held) = router
            .route_with_hold(Format::OpenAiChat, &quiet_body(), 0)
            .unwrap();
        assert!(
            matches!(decision, Decision::FallOpen { .. }),
            "{decision:?}"
        );
        assert_eq!(held, 0);
    }

    #[test]
    fn route_with_hold_leaves_the_sessions_alone() {
        let mut router = Router::new(BALANCED).unwrap();
        router
            .route_with_hold(Format::OpenAiChat, &critical_body(), 0)
            .unwrap();
        assert_eq!(sessions_kept(&router), 0);
        assert_eq!(sources(&mut router, Some("s"), &[quiet()]), ["fall_open"]);
    }

    #[test]
    fn route_with_hold_refuses_a_body_it_cannot_read() {
        let router = Router::new(BALANCED).unwrap();
        let refused = router.route_with_hold(Format::OpenAiChat, &json!({ "messages": 3 }), 2);
        assert!(matches!(refused, Err(RouteError::Decode(_))));
    }

    #[test]
    fn session_ids_follow_the_header_rules() {
        assert_eq!(session_key(None), Ok(None));
        assert_eq!(session_key(Some("  abc ")), Ok(Some("abc")));
        assert_eq!(session_key(Some("   ")), Ok(None));
        assert_eq!(session_key(Some("caf\u{e9}")), Ok(None));
        assert_eq!(session_key(Some("a\nb")), Err(RouteError::InvalidSessionId));
    }

    const FORMATS: [Format; 3] = [
        Format::OpenAiChat,
        Format::OpenAiResponses,
        Format::AnthropicMessages,
    ];

    /// One step of a session, written once and rendered in each request format.
    enum Step {
        /// The person writes. In Anthropic Messages, text right after tool
        /// results joins their user message, as Claude Code sends it.
        Person(&'static str),
        /// One agent turn: optional text, then tool calls that run in parallel.
        Agent {
            says: Option<&'static str>,
            runs: Vec<ToolRun>,
        },
    }

    #[derive(Clone, Debug)]
    struct ToolRun {
        tool: &'static str,
        arguments: Value,
        output: &'static str,
    }

    fn run(tool: &'static str, arguments: Value, output: &'static str) -> ToolRun {
        ToolRun {
            tool,
            arguments,
            output,
        }
    }

    fn body_in(format: Format, steps: &[Step]) -> Value {
        let mut items: Vec<Value> = Vec::new();
        let mut calls_so_far = 0;
        let mut last_item_holds_tool_results = false;
        for step in steps {
            match step {
                Step::Person(text) => {
                    let joins_tool_results = match format {
                        Format::AnthropicMessages => last_item_holds_tool_results,
                        Format::OpenAiChat | Format::OpenAiResponses => false,
                    };
                    if joins_tool_results {
                        let results = items.last_mut().expect("tool results came first");
                        results["content"]
                            .as_array_mut()
                            .expect("tool results are a list")
                            .push(json!({"type": "text", "text": text}));
                    } else {
                        items.push(json!({"role": "user", "content": text}));
                    }
                    last_item_holds_tool_results = false;
                }
                Step::Agent { says, runs } => {
                    let calls: Vec<(String, &ToolRun)> = runs
                        .iter()
                        .map(|run| {
                            calls_so_far += 1;
                            (format!("call_{calls_so_far}"), run)
                        })
                        .collect();
                    match format {
                        Format::OpenAiChat => {
                            let mut message = json!({"role": "assistant", "content": says});
                            if !calls.is_empty() {
                                message["tool_calls"] = calls
                                    .iter()
                                    .map(|(id, run)| {
                                        json!({"id": id, "type": "function", "function": {
                                            "name": run.tool, "arguments": run.arguments.to_string()
                                        }})
                                    })
                                    .collect();
                            }
                            items.push(message);
                            items.extend(calls.iter().map(|(id, run)| {
                                json!({"role": "tool", "tool_call_id": id, "content": run.output})
                            }));
                        }
                        Format::OpenAiResponses => {
                            if let Some(text) = says {
                                items.push(json!({"type": "message", "role": "assistant",
                                    "content": [{"type": "output_text", "text": text}]}));
                            }
                            items.extend(calls.iter().map(|(id, run)| {
                                json!({"type": "function_call", "call_id": id, "name": run.tool,
                                    "arguments": run.arguments.to_string()})
                            }));
                            items.extend(calls.iter().map(|(id, run)| {
                                json!({"type": "function_call_output", "call_id": id, "output": run.output})
                            }));
                        }
                        Format::AnthropicMessages => {
                            let text = says.map(|text| json!({"type": "text", "text": text}));
                            let tool_uses = calls.iter().map(|(id, run)| {
                                json!({"type": "tool_use", "id": id, "name": run.tool, "input": run.arguments})
                            });
                            let content: Vec<Value> = text.into_iter().chain(tool_uses).collect();
                            items.push(json!({"role": "assistant", "content": content}));
                            if !calls.is_empty() {
                                let results: Vec<Value> = calls
                                    .iter()
                                    .map(|(id, run)| {
                                        json!({"type": "tool_result", "tool_use_id": id, "content": run.output})
                                    })
                                    .collect();
                                items.push(json!({"role": "user", "content": results}));
                            }
                        }
                    }
                    last_item_holds_tool_results = !calls.is_empty();
                }
            }
        }
        match format {
            Format::OpenAiResponses => json!({ "input": items }),
            Format::OpenAiChat | Format::AnthropicMessages => json!({ "messages": items }),
        }
    }

    fn six_parallel_calls() -> Vec<Step> {
        vec![
            Step::Person("Fix the build"),
            Step::Agent {
                says: None,
                runs: (0..6).map(|_| run("run_check", json!({}), "ok")).collect(),
            },
        ]
    }

    fn histories() -> Vec<(&'static str, Vec<Step>)> {
        let failing_test = || {
            let traceback = "Traceback (most recent call last):\nValueError: bad value";
            run("bash", json!({"command": "pytest"}), traceback)
        };
        let clean_check = || run("run_check", json!({}), "ok");
        let single = |run: ToolRun| Step::Agent {
            says: None,
            runs: vec![run],
        };
        vec![
            ("six parallel calls in one turn", six_parallel_calls()),
            (
                "the agent explains each turn and the person replies after tool results",
                vec![
                    Step::Person("Fix the build"),
                    Step::Agent {
                        says: Some("Running the tests."),
                        runs: vec![
                            failing_test(),
                            run("bash", json!({"command": "cat log.txt"}), "ok"),
                        ],
                    },
                    Step::Person("Keep going"),
                    Step::Agent {
                        says: Some("Reading the code."),
                        runs: vec![
                            run("Read", json!({"file_path": "a.py"}), "def f(): pass"),
                            run("Grep", json!({"pattern": "f"}), "a.py:1"),
                        ],
                    },
                    Step::Person("Any luck?"),
                    Step::Agent {
                        says: Some("Trying again."),
                        runs: vec![failing_test()],
                    },
                ],
            ),
            (
                "a long loop of single calls",
                vec![
                    Step::Person("Fix the build"),
                    single(run("bash", json!({"command": "ls"}), "src")),
                    single(run("Edit", json!({"file_path": "a.rs"}), "ok")),
                    single(failing_test()),
                    single(clean_check()),
                    single(clean_check()),
                    single(clean_check()),
                ],
            ),
        ]
    }

    #[test]
    fn one_history_gives_one_decision_in_every_request_format() {
        for (name, steps) in histories() {
            for end in 1..=steps.len() {
                for confidence_threshold in [0.5, 0.4, 0.2] {
                    let settings = Settings {
                        confidence_threshold,
                        ..BALANCED
                    };
                    let router = Router::new(settings).unwrap();
                    let decisions = FORMATS.map(|format| {
                        let body = body_in(format, &steps[..end]);
                        router.route_with_hold(format, &body, 0).unwrap().0
                    });
                    assert!(
                        decisions.iter().all(|decision| *decision == decisions[0]),
                        "{name}, first {end} steps, threshold {confidence_threshold}: {decisions:#?}"
                    );
                }
            }
        }
    }

    #[test]
    fn six_parallel_calls_in_one_turn_are_not_a_stall() {
        let conservative = Settings {
            confidence_threshold: 0.4,
            ..BALANCED
        };
        let router = Router::new(conservative).unwrap();
        for format in FORMATS {
            let body = body_in(format, &six_parallel_calls());
            let (decision, _) = router.route_with_hold(format, &body, 0).unwrap();
            assert_eq!(decision.tier(), Tier::Standard, "{format:?}");
            let spinning = signals_weighed(decision).map(|signals| signals.spinning);
            assert_eq!(spinning, Some(0.0), "{format:?}");
        }
    }

    /// Tool runs that between them reach every kind of decision: a critical
    /// error, hard and soft failures, writes, edits, reads, plans, a clean
    /// check, and a fetched page that quotes an error.
    fn any_tool_run() -> impl Strategy<Value = ToolRun> {
        prop::sample::select(vec![
            (
                "bash",
                json!({"command": "make"}),
                "fatal runtime error: out of memory",
            ),
            (
                "bash",
                json!({"command": "pytest"}),
                "Traceback (most recent call last):\nValueError: bad value",
            ),
            (
                "bash",
                json!({"command": "npm test"}),
                "Process exited with code 1",
            ),
            ("Write", json!({"file_path": "a.py"}), "ok"),
            ("Edit", json!({"file_path": "a.py"}), "ok"),
            ("Read", json!({"file_path": "a.py"}), "def f(): pass"),
            ("TodoWrite", json!({}), "ok"),
            ("run_check", json!({}), "ok"),
            (
                "web_fetch",
                json!({"url": "https://example.test"}),
                "out of memory: raise the limit",
            ),
        ])
        .prop_map(|(tool, arguments, output)| run(tool, arguments, output))
    }

    /// A request: the person's message, then up to twelve tool runs, sometimes
    /// after a compaction summary.
    fn any_request() -> impl Strategy<Value = Conversation> {
        (vec(any_tool_run(), 0..=12), prop::bool::weighted(0.1)).prop_map(
            |(runs, has_compaction)| {
                let mut messages = vec![Message::text(Role::User, "Fix the build")];
                for (index, tool_run) in runs.iter().enumerate() {
                    let id = format!("call_{index}");
                    messages.push(Message {
                        role: Role::Assistant,
                        content: vec![ContentBlock::ToolCall(ToolCall {
                            id: id.clone(),
                            name: tool_run.tool.to_string(),
                            arguments: tool_run.arguments.clone(),
                        })],
                    });
                    messages.push(result(&id, tool_run.output));
                }
                Conversation {
                    messages,
                    has_compaction,
                    ..Conversation::default()
                }
            },
        )
    }

    fn any_settings() -> impl Strategy<Value = Settings> {
        (0.0f64..=1.0, 1usize..=5, 0u32..=6).prop_map(
            |(confidence_threshold, recent_window, capable_hold_turns)| Settings {
                confidence_threshold,
                recent_window: NonZeroUsize::new(recent_window).expect("at least one"),
                capable_hold_turns,
            },
        )
    }

    proptest! {
        #[test]
        fn a_held_request_uses_one_slot_and_a_new_frontier_pick_starts_the_whole_hold(
            settings in any_settings(),
            held_before in 0u32..=10,
            request in any_request(),
        ) {
            let mut held = held_before;
            let decision = decide(&settings, &mut held, &request);
            if held_before > 0 {
                prop_assert_eq!(decision, Decision::HeldOnFrontier);
                prop_assert_eq!(held, held_before - 1);
            } else {
                prop_assert_ne!(decision, Decision::HeldOnFrontier);
                let hold_started = match decision.tier() {
                    Tier::Frontier => settings.capable_hold_turns,
                    Tier::Standard => 0,
                };
                prop_assert_eq!(held, hold_started);
            }
        }

        #[test]
        fn a_session_answers_as_if_the_caller_carried_the_hold(
            settings in any_settings(),
            requests in vec(any_request(), 1..=16),
        ) {
            let mut router = Router::new(settings).unwrap();
            let mut held = 0;
            for request in &requests {
                let expected = if held > 0 {
                    held -= 1;
                    Decision::HeldOnFrontier
                } else {
                    let scored = router.route(request, None);
                    if scored.tier() == Tier::Frontier {
                        held = settings.capable_hold_turns;
                    }
                    scored
                };
                prop_assert_eq!(router.route(request, Some("session")), expected);
            }
        }
    }
}
