// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified by Phantom: from Switchyard's crates/libsy/src/algorithms/util/stage.rs,
// kept the scoring constants, `Tier`, `DecisionSource`,
// `CodingAgentDimensions` and `dimensions_from_signal` (now `Signals`),
// `score_signal` (now `score_signals`), `OverrideReason`, `override_reason`,
// `pick_tier` and `ratio`. Removed the
// capable-first picker (Phantom only uses efficient-first, so an undecided
// turn always falls to Standard), the `new` tool category, handoff notes,
// per-tier prompts, metrics and the async classifier. `StageClassifier`'s
// hold logic moved to router.rs. `ScoreResult` and its Frontier probability
// are gone: `pick_tier` compares the score's size with the threshold
// directly, which decides the same requests.

//! Turns a request's tool signals into a tier, or into "undecided".
//!
//! Two axes:
//!
//! * **error**: did the recent tool results error? (`severity`)
//! * **production**: is the agent producing code? (`spinning` / `exploring`
//!   push toward Frontier; `production_intensity` pushes toward Standard)
//!
//! Signals are scored with fixed weights, summed, and `tanh`-squashed into
//! `(-1, +1)`; `confidence` is the magnitude. The `confidence_threshold` dials
//! how much corroboration a decisive pick needs (see [`score_signals`] and
//! [`pick_tier`]).

use crate::tool_signals::{Severity, ToolSignals};

const STALL_MIN_TURN_DEPTH: u32 = 8;
const SCORE_GAIN: f64 = 5.0;
/// The severity weight that counts as one signal: a hard failure's. This is
/// the `f64` 0.7 and [`Severity::weight`] gives the `f32` 0.7, so a hard
/// failure counts as 0.99999998 of a signal. Making the two the same type
/// would move every score that has a failure in it.
const HARD_SEVERITY: f64 = 0.7;
const SIGNAL_UNIT: f64 = 0.10;
const PRODUCTION_WEIGHT: f64 = 1.5;
const CLEAN_PRODUCTION_WEIGHT: f64 = 1.2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Tier {
    Standard,
    Frontier,
}

impl Tier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Frontier => "frontier",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecisionSource {
    Override,
    HeldOnFrontier,
    Dimensions,
    FallOpen,
}

impl DecisionSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Override => "override",
            Self::HeldOnFrontier => "capable_hold",
            Self::Dimensions => "dimensions",
            Self::FallOpen => "fall_open",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Signals {
    pub severity: Severity,
    pub spinning: f64,
    pub exploring: f64,
    pub production_intensity: f64,
}

impl Signals {
    pub(crate) fn from_tool_signals(signal: &ToolSignals) -> Self {
        let recent_ops = signal.recent_write_count
            + signal.recent_edit_count
            + signal.recent_read_count
            + signal.recent_plan_count;
        let deep_enough = signal.turn_depth >= STALL_MIN_TURN_DEPTH;
        let no_production = signal.recent_write_count == 0 && signal.recent_edit_count == 0;
        let investigating = signal.recent_read_count >= 1 || signal.recent_plan_count >= 1;
        let spinning = deep_enough && no_production && !investigating;
        let exploring = deep_enough && no_production && investigating;

        Signals {
            severity: signal.severity,
            spinning: if spinning { 1.0 } else { 0.0 },
            exploring: if exploring { 1.0 } else { 0.0 },
            production_intensity: ratio(
                signal.recent_write_count + signal.recent_edit_count,
                recent_ops,
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OverrideReason {
    RepeatedFailure,
    CriticalError,
    Compaction,
}

impl OverrideReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RepeatedFailure => "repeated_failure",
            Self::CriticalError => "critical_error",
            Self::Compaction => "compaction",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PickOutcome {
    Override(OverrideReason),
    Scored { tier: Tier, confidence: f64 },
    Undecided,
}

fn score_signals(signals: &Signals) -> f64 {
    let clean_production =
        if signals.production_intensity > 0.0 && signals.severity == Severity::NoFailure {
            CLEAN_PRODUCTION_WEIGHT
        } else {
            0.0
        };
    let raw = SIGNAL_UNIT
        * (f64::from(signals.severity.weight()) / HARD_SEVERITY
            + signals.spinning
            + signals.exploring
            - PRODUCTION_WEIGHT * signals.production_intensity
            - clean_production);
    (SCORE_GAIN * raw).tanh()
}

fn override_reason(signal: &ToolSignals) -> Option<OverrideReason> {
    if signal.compacted {
        return Some(OverrideReason::Compaction);
    }
    if signal.severity == Severity::Critical {
        return Some(OverrideReason::CriticalError);
    }
    signal
        .repeated_failure
        .then_some(OverrideReason::RepeatedFailure)
}

pub(crate) fn pick_tier(
    tool_signals: &ToolSignals,
    signals: &Signals,
    confidence_threshold: f64,
) -> PickOutcome {
    if let Some(reason) = override_reason(tool_signals) {
        return PickOutcome::Override(reason);
    }

    let score = score_signals(signals);
    let confidence = score.abs();
    if confidence > confidence_threshold {
        let tier = if score > 0.0 {
            Tier::Frontier
        } else {
            Tier::Standard
        };
        return PickOutcome::Scored { tier, confidence };
    }

    PickOutcome::Undecided
}

fn ratio(numerator: u32, denominator: u32) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        f64::from(numerator) / f64::from(denominator)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn pick(signal: &ToolSignals, threshold: f64) -> PickOutcome {
        pick_tier(signal, &Signals::from_tool_signals(signal), threshold)
    }

    fn score_signal(signal: &ToolSignals) -> f64 {
        score_signals(&Signals::from_tool_signals(signal))
    }

    fn scored_tier(signal: &ToolSignals, threshold: f64) -> Option<Tier> {
        match pick(signal, threshold) {
            PickOutcome::Scored { tier, .. } => Some(tier),
            _ => None,
        }
    }

    #[test]
    fn critical_severity_overrides_to_frontier() {
        let signal = ToolSignals {
            severity: Severity::Critical,
            turn_depth: 1,
            ..Default::default()
        };
        assert_eq!(
            pick(&signal, 0.5),
            PickOutcome::Override(OverrideReason::CriticalError)
        );
    }

    #[test]
    fn compaction_overrides_to_frontier_ahead_of_other_reasons() {
        let signal = ToolSignals {
            compacted: true,
            severity: Severity::Critical,
            turn_depth: 1,
            ..Default::default()
        };
        assert_eq!(
            pick(&signal, 0.5),
            PickOutcome::Override(OverrideReason::Compaction)
        );
    }

    #[test]
    fn repeated_failure_overrides_to_frontier() {
        let signal = ToolSignals {
            severity: Severity::Hard,
            repeated_failure: true,
            ..Default::default()
        };
        assert_eq!(
            pick(&signal, 0.5),
            PickOutcome::Override(OverrideReason::RepeatedFailure)
        );
    }

    #[test]
    fn one_signal_scores_below_half() {
        let signal = ToolSignals {
            severity: Severity::Hard,
            turn_depth: 1,
            ..Default::default()
        };
        let score = score_signal(&signal);
        assert!(score > 0.0);
        assert!(score < 0.5, "one signal should not clear 0.5: {score}");
    }

    #[test]
    fn scorer_ceilings_match_the_documented_values() {
        // Switchyard's stage-router guide quotes these four scores.
        let cases = [
            (
                "hard error alone",
                ToolSignals {
                    severity: Severity::Hard,
                    turn_depth: 1,
                    ..Default::default()
                },
                0.4621,
            ),
            (
                "hard error plus stall",
                ToolSignals {
                    severity: Severity::Hard,
                    turn_depth: STALL_MIN_TURN_DEPTH,
                    ..Default::default()
                },
                0.7616,
            ),
            (
                "one write among three operations, no error",
                ToolSignals {
                    recent_write_count: 1,
                    recent_read_count: 2,
                    turn_depth: 1,
                    ..Default::default()
                },
                -0.6911,
            ),
            (
                "full clean production",
                ToolSignals {
                    recent_write_count: 3,
                    turn_depth: 1,
                    ..Default::default()
                },
                -0.8741,
            ),
        ];
        for (name, signal, expected) in cases {
            let score = score_signal(&signal);
            assert!(
                (score - expected).abs() < 0.0005,
                "{name}: {score}, documented {expected}"
            );
        }
    }

    #[test]
    fn pick_tier_treats_the_exact_threshold_score_as_undecided() {
        let signal = ToolSignals {
            severity: Severity::Hard,
            turn_depth: 1,
            ..Default::default()
        };
        let threshold = score_signal(&signal).abs();
        assert_eq!(pick(&signal, threshold), PickOutcome::Undecided);
    }

    #[test]
    fn a_quiet_signal_is_undecided() {
        let signal = ToolSignals {
            turn_depth: 1,
            ..Default::default()
        };
        assert_eq!(pick(&signal, 0.5), PickOutcome::Undecided);
    }

    #[test]
    fn a_deep_turn_with_nothing_recognized_is_spinning() {
        let signal = ToolSignals {
            turn_depth: STALL_MIN_TURN_DEPTH,
            ..Default::default()
        };
        let signals = Signals::from_tool_signals(&signal);
        assert_eq!(signals.spinning, 1.0);
        assert_eq!(signals.exploring, 0.0);
        assert!(score_signal(&signal) > 0.0);
    }

    #[test]
    fn clean_production_resolves_to_standard() {
        let signal = ToolSignals {
            turn_depth: STALL_MIN_TURN_DEPTH,
            recent_write_count: 2,
            recent_read_count: 1,
            ..Default::default()
        };
        assert_eq!(scored_tier(&signal, 0.5), Some(Tier::Standard));
    }

    #[test]
    fn one_clean_write_among_many_reads_resolves_to_standard() {
        let signal = ToolSignals {
            turn_depth: STALL_MIN_TURN_DEPTH,
            recent_write_count: 1,
            recent_read_count: 15,
            ..Default::default()
        };
        assert_eq!(scored_tier(&signal, 0.5), Some(Tier::Standard));
    }

    #[test]
    fn production_after_a_recent_error_stays_undecided() {
        let signal = ToolSignals {
            turn_depth: STALL_MIN_TURN_DEPTH,
            severity: Severity::Soft,
            recent_write_count: 1,
            ..Default::default()
        };
        assert_eq!(pick(&signal, 0.5), PickOutcome::Undecided);
    }

    #[test]
    fn production_never_moves_up() {
        for severity in [Severity::NoFailure, Severity::Soft, Severity::Hard] {
            for writes in 1..=3 {
                for reads in 0..=3 {
                    let signal = ToolSignals {
                        turn_depth: STALL_MIN_TURN_DEPTH,
                        severity,
                        recent_write_count: writes,
                        recent_read_count: reads,
                        ..Default::default()
                    };
                    let score = score_signal(&signal);
                    assert!(
                        score < 0.5,
                        "severity {severity:?}, {writes} writes, {reads} reads: {score}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_lower_threshold_moves_up_on_one_hard_error() {
        let signal = ToolSignals {
            severity: Severity::Hard,
            turn_depth: 3,
            ..Default::default()
        };
        assert_eq!(pick(&signal, 0.5), PickOutcome::Undecided);
        for threshold in [0.4, 0.2] {
            assert_eq!(scored_tier(&signal, threshold), Some(Tier::Frontier));
        }
    }

    /// Every severity, from none to critical.
    const SEVERITIES_IN_ORDER: [Severity; 4] = [
        Severity::NoFailure,
        Severity::Soft,
        Severity::Hard,
        Severity::Critical,
    ];

    /// Any signals a tool history can produce. The counts go past the usual
    /// window of three, as a wider window allows.
    fn any_tool_signals() -> impl Strategy<Value = ToolSignals> {
        (
            prop::sample::select(SEVERITIES_IN_ORDER.to_vec()),
            any::<bool>(),
            prop::array::uniform4(0u32..=8),
            0u32..=2 * STALL_MIN_TURN_DEPTH,
            any::<bool>(),
        )
            .prop_map(
                |(
                    severity,
                    repeated_failure,
                    [edits, writes, reads, plans],
                    turn_depth,
                    compacted,
                )| {
                    ToolSignals {
                        severity,
                        repeated_failure,
                        recent_edit_count: edits,
                        recent_write_count: writes,
                        recent_read_count: reads,
                        recent_plan_count: plans,
                        turn_depth,
                        compacted,
                    }
                },
            )
    }

    /// Where the router sends a request: an undecided pick falls back to
    /// Standard, as router.rs does.
    fn picks_frontier(outcome: PickOutcome) -> bool {
        match outcome {
            PickOutcome::Override(_) => true,
            PickOutcome::Scored { tier, .. } => tier == Tier::Frontier,
            PickOutcome::Undecided => false,
        }
    }

    proptest! {
        #[test]
        fn every_score_lies_between_the_two_extreme_histories(signal in any_tool_signals()) {
            let score = score_signal(&signal);
            prop_assert!(score.is_finite() && -1.0 < score && score < 1.0, "{score}");
            let full_clean_production = ToolSignals {
                recent_write_count: 1,
                turn_depth: 1,
                ..Default::default()
            };
            let critical_failure_in_a_stall = ToolSignals {
                severity: Severity::Critical,
                turn_depth: STALL_MIN_TURN_DEPTH,
                ..Default::default()
            };
            let lowest = score_signal(&full_clean_production);
            let highest = score_signal(&critical_failure_in_a_stall);
            prop_assert!(
                (lowest..=highest).contains(&score),
                "{score} is outside {lowest}..={highest}"
            );
        }

        #[test]
        fn more_severity_never_lowers_the_score_or_the_tier(
            signal in any_tool_signals(),
            threshold in 0.0f64..=1.0,
        ) {
            let by_severity = SEVERITIES_IN_ORDER.map(|severity| {
                let signal = ToolSignals { severity, ..signal.clone() };
                (score_signal(&signal), picks_frontier(pick(&signal, threshold)))
            });
            for (lower, higher) in by_severity.iter().zip(&by_severity[1..]) {
                prop_assert!(lower.0 <= higher.0, "score fell: {by_severity:?}");
                prop_assert!(lower.1 <= higher.1, "tier fell: {by_severity:?}");
            }
        }
    }
}
