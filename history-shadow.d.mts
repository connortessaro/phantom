type Availability = 0 | 1 | 2;
export type ProjectEvidence =
  | readonly [version: 1, eligibleTiers: Availability, graded: 0, missing: number, lastTier: 0, lastGrade: 0]
  | readonly [version: 1, eligibleTiers: Availability, graded: number, missing: number, lastTier: 1 | 2, lastGrade: 1 | 2];

export type HistoryAdvice =
  | { tier: null; reason: "cold" | "incomplete" | "restricted" | "invalid" }
  | { tier: "standard" | "frontier"; reason: "retain" | "switch" };

export function historyShadow(fields: ProjectEvidence): HistoryAdvice;
