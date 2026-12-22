// Checks index.d.ts at compile time. `pnpm typecheck` runs tsc over this file;
// nothing in it runs, so each function only has to compile.
import type { Decision, DecisionWithHold, OverrideReason, Score, Signals, Tier } from "@phantomcodes/phantom-router";
import { scoreAuto, selectAuto, selectAutoWithHold } from "@phantomcodes/phantom-router";
import type { RecoveryObservation, recommendRecovery } from "./recovery.mjs";
import type { historyShadow, HistoryAdvice, ProjectEvidence } from "./history-shadow.mjs";

/** True when the two types are the same, not just assignable one way. */
type Equal<Left, Right> =
  (<Probe>() => Probe extends Left ? 1 : 2) extends <Probe>() => Probe extends Right ? 1 : 2 ? true : false;
type Expect<Condition extends true> = Condition;

export type EachCallAnswersWithItsUnion = [
  Expect<Equal<ReturnType<typeof historyShadow>, HistoryAdvice>>,
  Expect<Equal<Extract<HistoryAdvice, {reason:"retain" | "switch"}>["tier"], Tier>>,
  Expect<Equal<ProjectEvidence["length"], 6>>,
  Expect<Equal<Extract<ReturnType<typeof recommendRecovery>, { action: "switch" }>["reason"], "stalled_validation">>,
  Expect<Equal<Extract<RecoveryObservation, { result: "fail" }>["failureId"], string>>,
  Expect<Equal<Awaited<ReturnType<typeof selectAuto>>, Decision>>,
  Expect<Equal<Awaited<ReturnType<typeof selectAutoWithHold>>, DecisionWithHold>>,
  Expect<Equal<Awaited<ReturnType<typeof scoreAuto>>, Score>>,
  Expect<Equal<Decision["source"], "capable_hold" | "override" | "dimensions" | "fall_open">>,
  Expect<Equal<Extract<Decision, { source: "dimensions" }>["tier"], Tier>>,
  Expect<Equal<Score["source"], "override" | "dimensions" | "fall_open">>,
  Expect<Equal<Signals["severity"], 0 | 0.3 | 0.7 | 1>>,
];

// Each source brings its own fields, and a switch over the sources has to
// handle all four.
export function describe(decision: Decision): string {
  switch (decision.source) {
    case "capable_hold": {
      const tier: "frontier" = decision.tier;
      // @ts-expect-error A held request read no signals.
      decision.signals;
      return tier;
    }
    case "override": {
      const tier: "frontier" = decision.tier;
      const reason: OverrideReason = decision.override;
      // @ts-expect-error An override has no confidence.
      decision.confidence;
      return `${tier} ${reason} ${decision.signals.severity}`;
    }
    case "dimensions": {
      const tier: Tier = decision.tier;
      // @ts-expect-error Only an override has a reason.
      decision.override;
      return `${tier} ${decision.confidence} ${decision.threshold} ${decision.signals.productionIntensity}`;
    }
    case "fall_open": {
      const tier: "standard" = decision.tier;
      return `${tier} ${decision.signals.spinning}`;
    }
    default: {
      const unhandled: never = decision;
      return unhandled;
    }
  }
}

export async function callers(messages: unknown[]): Promise<number> {
  const held = await selectAutoWithHold(messages, "openai_responses", 2, "conservative");
  const score = await scoreAuto(messages, "anthropic_messages");
  if (score.source === "override") {
    const noScore: null = score.score;
    return noScore ?? held.heldRequests;
  }
  if (score.source === "fall_open") {
    const zero: 0 = score.score;
    return zero;
  }
  // @ts-expect-error scoreAuto never answers from a hold.
  if (score.source === "capable_hold") return 0;
  // @ts-expect-error The format is one of three names.
  await selectAuto(messages, "openai");
  // @ts-expect-error The sensitivity is one of three presets.
  await selectAuto(messages, "openai_chat", undefined, "loose");
  return score.score;
}
