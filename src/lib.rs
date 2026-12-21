// SPDX-License-Identifier: Apache-2.0

//! Phantom's router: picks Standard or Frontier for one coding-agent request.
//!
//! A request goes through four files, in this order:
//!
//! 1. `decode/` reads the request body (OpenAI Chat Completions, OpenAI
//!    Responses or Anthropic Messages) into a `Conversation`.
//! 2. `tool_signals.rs` reads what the recent tool calls did and how badly
//!    their results failed.
//! 3. `scoring.rs` turns those signals into a tier, or "undecided".
//! 4. `router.rs` adds the per-session hold on Frontier and the fallback to
//!    Standard, and returns a [`Decision`].
//!
//! The code comes from NVIDIA NeMo Switchyard's stage router; README.md says
//! which file came from where. Only what the Node add-on (node/) uses is public.

mod compaction;
mod conversation;
mod decode;
mod history_shadow;
mod recovery;
mod router;
mod scoring;
mod tool_signals;

pub use conversation::Format;
pub use decode::DecodeError;
pub use history_shadow::history_shadow;
pub use recovery::recommend_recovery;
pub use router::{ConfidenceThresholdOutOfRange, Decision, RouteError, Router, Settings};
pub use scoring::{OverrideReason, Signals, Tier};
pub use tool_signals::Severity;

#[cfg(target_arch = "wasm32")]
mod wasm;
