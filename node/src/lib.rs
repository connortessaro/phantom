// SPDX-License-Identifier: Apache-2.0

//! The Node.js add-on: exposes `phantom_router::Router` to JavaScript as the
//! class `Router`. `index.cjs` at the repository root is its only caller outside
//! the tests.
//!
//! Calls are synchronous. A route call reads the body, scores it and returns,
//! with no model call and no waiting, so a thread pool would add nothing.

use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};

use napi::{Error, Result};
use napi_derive::napi;
use phantom_router::{Decision, Format, Settings};

#[napi(object)]
pub struct RouterSettings {
    pub confidence_threshold: f64,
    pub recent_window: u32,
    pub capable_hold_turns: u32,
}

#[napi(object)]
pub struct RouteDecision {
    pub tier: String,
    pub source: String,
    pub confidence: Option<f64>,
    pub threshold: Option<f64>,
    pub signals: Option<RouteSignals>,
    #[napi(js_name = "override")]
    pub override_reason: Option<String>,
}

#[napi(object)]
pub struct RouteDecisionWithHold {
    pub decision: RouteDecision,
    pub held_requests: u32,
}

#[napi(object)]
pub struct RouteSignals {
    pub severity: f64,
    pub spinning: f64,
    pub exploring: f64,
    pub production_intensity: f64,
}

#[napi]
pub struct Router {
    inner: phantom_router::Router,
}

#[napi]
impl Router {
    #[napi(constructor)]
    pub fn new(settings: RouterSettings) -> Result<Self> {
        without_panics(|| {
            #[cfg(feature = "panic-for-tests")]
            if settings.recent_window == u32::MAX {
                panic!("a test panic");
            }
            let recent_window = NonZeroUsize::new(settings.recent_window as usize)
                .ok_or_else(|| Error::from_reason("recent_window must be 1 or more"))?;
            let inner = phantom_router::Router::new(Settings {
                confidence_threshold: settings.confidence_threshold,
                recent_window,
                capable_hold_turns: settings.capable_hold_turns,
            })
            .map_err(|error| Error::from_reason(error.to_string()))?;
            Ok(Self { inner })
        })
    }

    #[napi]
    pub fn route(
        &mut self,
        format: String,
        body_json: String,
        session_id: Option<String>,
    ) -> Result<RouteDecision> {
        without_panics(|| {
            let (format, body) = read_request(&format, &body_json)?;
            let decision = self
                .inner
                .route_request(format, &body, session_id.as_deref())
                .map_err(|error| Error::from_reason(error.to_string()))?;
            Ok(RouteDecision::from(decision))
        })
    }

    #[napi]
    pub fn route_with_hold(
        &self,
        format: String,
        body_json: String,
        held_requests: u32,
    ) -> Result<RouteDecisionWithHold> {
        without_panics(|| {
            let (format, body) = read_request(&format, &body_json)?;
            let (decision, held_requests) = self
                .inner
                .route_with_hold(format, &body, held_requests)
                .map_err(|error| Error::from_reason(error.to_string()))?;
            Ok(RouteDecisionWithHold {
                decision: RouteDecision::from(decision),
                held_requests,
            })
        })
    }
}

fn read_request(format: &str, body_json: &str) -> Result<(Format, serde_json::Value)> {
    #[cfg(feature = "panic-for-tests")]
    if format == "panic" {
        panic!("a test panic");
    }
    let format = Format::from_name(format)
        .ok_or_else(|| Error::from_reason(format!("Unknown request format {format:?}")))?;
    let body = serde_json::from_str(body_json).map_err(|error| Error::from_reason(error.to_string()))?;
    Ok((format, body))
}

/// JavaScript gets one object for every kind of decision: the fields a kind
/// does not have are left out.
impl From<Decision> for RouteDecision {
    fn from(decision: Decision) -> Self {
        let (confidence, threshold, signals, override_reason) = match decision {
            Decision::HeldOnFrontier => (None, None, None, None),
            Decision::Override { reason, signals } => (None, None, Some(signals), Some(reason)),
            Decision::Scored {
                confidence,
                threshold,
                signals,
                ..
            } => (Some(confidence), Some(threshold), Some(signals), None),
            Decision::FallOpen { signals } => (None, None, Some(signals), None),
        };
        RouteDecision {
            tier: decision.tier().as_str().to_string(),
            source: decision.source_name().to_string(),
            confidence,
            threshold,
            signals: signals.map(|signals| RouteSignals {
                severity: as_written(signals.severity.weight()),
                spinning: signals.spinning,
                exploring: signals.exploring,
                production_intensity: signals.production_intensity,
            }),
            override_reason: override_reason.map(|reason| reason.as_str().to_string()),
        }
    }
}

fn without_panics<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|panic| {
        let message = panic
            .downcast_ref::<&str>()
            .map(|text| text.to_string())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        Err(Error::from_reason(format!(
            "Phantom's router panicked: {message}"
        )))
    })
}

/// The shortest decimal that reads back as `value`: the `f32` 0.3 widens to
/// 0.30000001 as an `f64`, and JavaScript gets 0.3.
fn as_written(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}

#[napi]
pub fn recommend_recovery(observations_json: String) -> Result<String> {
    without_panics(|| {
        Ok(phantom_router::recommend_recovery(
            observations_json.as_bytes(),
        ))
    })
}
