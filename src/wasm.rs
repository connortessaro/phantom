// SPDX-License-Identifier: Apache-2.0
//! Stateless Chat Completions adapter. Each instance owns one bounded exchange
//! buffer. The host writes UTF-8 JSON and reads the answer before the next call.
use crate::{Decision, Format, Router, Settings};
use serde_json::{Value, json};
use std::sync::Mutex;

static BUFFER: Mutex<[u8; 262144]> = Mutex::new([0; 262144]);

#[unsafe(no_mangle)]
pub extern "C" fn buffer() -> *mut u8 {
    BUFFER.lock().unwrap().as_mut_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn route(
    size: usize,
    held: u32,
    threshold: f64,
    window: usize,
    turns: u32,
) -> usize {
    let mut buf = BUFFER.lock().unwrap();
    let Some(input) = buf.get(..size) else {
        return 0;
    };
    let Ok(body) = serde_json::from_slice::<Value>(input) else {
        return 0;
    };
    let Some(recent_window) = window.try_into().ok() else {
        return 0;
    };
    let Ok(router) = Router::new(Settings {
        confidence_threshold: threshold,
        recent_window,
        capable_hold_turns: turns,
    }) else {
        return 0;
    };
    let Ok((d, remaining)) =
        router.route_with_hold(Format::from_name("openai_chat").unwrap(), &body, held)
    else {
        return 0;
    };
    let (confidence, threshold, signals, override_reason) = match d {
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
    let output = json!({
        "tier": d.tier().as_str(), "source": d.source_name(), "heldRequests": remaining,
        "score": confidence, "threshold": threshold,
        "override": override_reason.map(|r| r.as_str()),
        "signals": signals.map(|s| json!({
            "severity": s.severity.reported_weight(), "spinning": s.spinning,
            "exploring": s.exploring, "productionIntensity": s.production_intensity
        }))
    })
    .to_string();
    buf[..output.len()].copy_from_slice(output.as_bytes());
    output.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn recommend_recovery(size: usize) -> usize {
    exchange(size, crate::recommend_recovery)
}

#[unsafe(no_mangle)]
pub extern "C" fn history_shadow(size: usize) -> usize {
    exchange(size, crate::history_shadow)
}

fn exchange(size: usize, advise: fn(&[u8]) -> String) -> usize {
    let mut buf = BUFFER.lock().unwrap();
    let Some(input) = buf.get(..size) else {
        return 0;
    };
    let output = advise(input);
    buf[..output.len()].copy_from_slice(output.as_bytes());
    output.len()
}
