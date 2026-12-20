use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Advice {
    Unknown,
    Read,
    AwaitingValidation,
    ValidationPassed,
    ValidationFailed,
    Progress,
    ChangedFailure,
    StalledValidation,
    Truncated,
    Environment,
    Dependency,
    Ambiguous,
    ProviderFailure,
}

impl Advice {
    fn labels(self) -> (&'static str, &'static str) {
        match self {
            Self::Unknown => ("stay", "unknown"),
            Self::Read => ("stay", "read"),
            Self::AwaitingValidation => ("stay", "awaiting_validation"),
            Self::ValidationPassed => ("stay", "validation_passed"),
            Self::ValidationFailed => ("stay", "validation_failed"),
            Self::Progress => ("stay", "progress"),
            Self::ChangedFailure => ("stay", "changed_failure"),
            Self::StalledValidation => ("switch", "stalled_validation"),
            Self::Truncated => ("retry", "truncated"),
            Self::Environment => ("diagnose", "environment"),
            Self::Dependency => ("diagnose", "dependency"),
            Self::Ambiguous => ("ask", "ambiguous"),
            Self::ProviderFailure => ("retry", "provider_failure"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Failure<'a> {
    check: &'a str,
    problem: &'a str,
    count: Option<u32>,
}

enum Observation<'a> {
    Read,
    Edit,
    Failed(Failure<'a>),
    Reset(Advice),
}

fn identifier(value: &Value) -> Option<&str> {
    value
        .as_str()
        .filter(|id| !id.is_empty() && !id.contains(char::is_whitespace))
}

fn decode(event: &Value) -> Option<Observation<'_>> {
    let fields = event.as_object()?.len();
    let kind = event["kind"].as_str()?;
    if kind == "validation" {
        let check = identifier(&event["checkId"])?;
        return match event["result"].as_str()? {
            "pass" if fields == 4 => Some(Observation::Reset(Advice::ValidationPassed)),
            "unknown" if fields == 4 => Some(Observation::Reset(Advice::Unknown)),
            "fail" => {
                let problem = identifier(&event["failureId"])?;
                let count = match event.get("failureCount") {
                    None if fields == 5 => None,
                    Some(count) if fields == 6 => {
                        Some(u32::try_from(count.as_u64().filter(|v| *v > 0)?).ok()?)
                    }
                    _ => return None,
                };
                Some(Observation::Failed(Failure {
                    check,
                    problem,
                    count,
                }))
            }
            _ => None,
        };
    }
    if fields != 2 {
        return None;
    }
    Some(match kind {
        "read" => Observation::Read,
        "edit" => Observation::Edit,
        "truncated" => Observation::Reset(Advice::Truncated),
        "environment" => Observation::Reset(Advice::Environment),
        "dependency" => Observation::Reset(Advice::Dependency),
        "ambiguous" => Observation::Reset(Advice::Ambiguous),
        "provider_failure" => Observation::Reset(Advice::ProviderFailure),
        "unknown" => Observation::Reset(Advice::Unknown),
        _ => return None,
    })
}

fn diagnose(events: &[Value]) -> Option<Advice> {
    let mut seen = HashMap::new();
    let mut previous = None;
    let mut edited = false;
    let mut failed_fixes = 0;
    let mut latest = Advice::Unknown;
    for event in events {
        let id = identifier(&event["stepId"])?;
        if let Some(first) = seen.insert(id, event) {
            if first != event {
                return None;
            }
            continue;
        }
        latest = match decode(event)? {
            Observation::Read => Advice::Read,
            Observation::Edit => {
                edited = true;
                Advice::AwaitingValidation
            }
            Observation::Reset(reason) => {
                previous = None;
                edited = false;
                failed_fixes = 0;
                reason
            }
            Observation::Failed(failure) => {
                let prior = previous.replace(failure);
                let edited_between_checks = std::mem::take(&mut edited);
                if prior == Some(failure) && edited_between_checks {
                    failed_fixes += 1;
                    if failed_fixes >= 2 {
                        Advice::StalledValidation
                    } else {
                        Advice::ValidationFailed
                    }
                } else {
                    failed_fixes = 0;
                    match prior {
                        Some(old) if old.check == failure.check && old != failure => {
                            if matches!((old.count, failure.count), (Some(a), Some(b)) if a > b) {
                                Advice::Progress
                            } else {
                                Advice::ChangedFailure
                            }
                        }
                        _ => Advice::ValidationFailed,
                    }
                }
            }
        };
    }
    Some(latest)
}

pub fn recommend_recovery(input: &[u8]) -> String {
    let advice = serde_json::from_slice::<Vec<Value>>(input)
        .ok()
        .and_then(|events| diagnose(&events))
        .unwrap_or(Advice::Unknown);
    let (action, reason) = advice.labels();
    json!({"action": action, "reason": reason}).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn failed(id: &str, count: u32) -> Value {
        json!({
            "stepId": id, "kind": "validation", "checkId": "tests", "result": "fail",
            "failureId": "queue", "failureCount": count
        })
    }

    proptest! {
        #[test]
        fn only_unchanged_failures_after_two_distinct_edits_switch(
            [first, middle, last] in [1u32..=3, 1u32..=3, 1u32..=3],
            first_edit in any::<bool>(),
            second_edit in any::<bool>(),
            first_retry in 0usize..5,
            extra_retries in 1usize..5,
        ) {
            let change = |id: &str, edited| json!({"stepId":id, "kind": if edited {"edit"} else {"read"}});
            let mut events = vec![
                failed("one", first),
                change("a", first_edit),
                failed("two", middle),
                change("b", second_edit),
                failed("three", last),
            ];
            let advice = diagnose(&events).unwrap();
            prop_assert_eq!(advice == Advice::StalledValidation,
                first == middle && middle == last && first_edit && second_edit);
            prop_assert_eq!(advice == Advice::Progress, last < middle);
            for _ in 0..extra_retries {
                events.push(events[first_retry].clone());
            }
            prop_assert_eq!(diagnose(&events), Some(advice));
        }
    }
}
