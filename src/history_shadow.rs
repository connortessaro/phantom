use crate::Tier;
use serde_json::json;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Advice {
    Invalid,
    Restricted,
    Incomplete,
    Cold,
    Retain(Tier),
    Switch(Tier),
}

impl Advice {
    fn output(self) -> String {
        let (tier, reason) = match self {
            Self::Invalid => (None, "invalid"),
            Self::Restricted => (None, "restricted"),
            Self::Incomplete => (None, "incomplete"),
            Self::Cold => (None, "cold"),
            Self::Retain(tier) => (Some(tier.as_str()), "retain"),
            Self::Switch(tier) => (Some(tier.as_str()), "switch"),
        };
        json!({"tier": tier, "reason": reason}).to_string()
    }
}

fn decide(
    [
        version,
        eligible,
        graded,
        missing,
        latest_tier,
        latest_grade,
    ]: [u32; 6],
) -> Advice {
    if version != 1 || eligible > 2 || graded.checked_add(missing).is_none() {
        return Advice::Invalid;
    }
    let proposal = match (graded, latest_tier, latest_grade) {
        (0, 0, 0) => Advice::Cold,
        (0, _, _) => return Advice::Invalid,
        (_, 1, 1) => Advice::Retain(Tier::Standard),
        (_, 2, 1) => Advice::Retain(Tier::Frontier),
        (_, 1, 2) => Advice::Switch(Tier::Frontier),
        (_, 2, 2) => Advice::Switch(Tier::Standard),
        _ => return Advice::Invalid,
    };
    if eligible != 2 {
        Advice::Restricted
    } else if missing > 0 {
        Advice::Incomplete
    } else if graded < 3 {
        Advice::Cold
    } else {
        proposal
    }
}

pub fn history_shadow(input: &[u8]) -> String {
    serde_json::from_slice(input)
        .map(decide)
        .unwrap_or(Advice::Invalid)
        .output()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn rejects_inconsistent_counts_non_numeric_data_and_other_versions() {
        for raw in [
            "[]",
            "null",
            "true",
            "[1,2,3,0,1,0]",
            "[1,2,0,0,2,2]",
            "[1,2,3,0,0,0]",
            "[1,2,3,0,1,1,0]",
            "[1,2,3,0,1,1.5]",
            "[1,2,4294967295,1,1,1]",
            "[1,2,3,-1,1,1]",
            "[1,2,3,0,1,\"private\"]",
            "[1,2,3,0,3,1]",
            "[2,2,3,0,2,1]",
            "[1,3,3,0,2,1]",
        ] {
            assert_eq!(history_shadow(raw.as_bytes()), Advice::Invalid.output());
        }
    }

    proptest! {
        #[test]
        fn only_complete_comparable_choices_can_produce_advice(
            eligible in 0u32..=2, graded in 1u32..500, missing in 0u32..3, tier in 1u32..=2, grade in 1u32..=2,
        ) {
            let fields = [1, eligible, graded, missing, tier, grade];
            let answer = decide(fields);
            let proposed = matches!(answer, Advice::Retain(_) | Advice::Switch(_));
            prop_assert_eq!(proposed,eligible == 2 && missing == 0 && graded >= 3);
            let wire = serde_json::to_vec(&fields).unwrap();
            prop_assert_eq!(serde_json::from_slice::<[u32;6]>(&wire).unwrap(),fields);
            prop_assert_eq!(history_shadow(&wire),answer.output());
            prop_assert_eq!(history_shadow(&wire),history_shadow(&wire));
        }

        #[test]
        fn exchanging_tier_names_exchanges_the_answer(
            graded in 3u32..=u32::MAX, grade in 1u32..=2,
        ) {
            let left = decide([1,2,graded,0,1,grade]);
            let right = decide([1,2,graded,0,2,grade]);
            if grade == 1 {
                prop_assert_eq!(left, Advice::Retain(Tier::Standard));
                prop_assert_eq!(right, Advice::Retain(Tier::Frontier));
            } else {
                prop_assert_eq!(left, Advice::Switch(Tier::Frontier));
                prop_assert_eq!(right, Advice::Switch(Tier::Standard));
            }
        }
    }
}
