/** The tier a request goes to. */
export type Tier = "standard" | "frontier";

/** The request format the messages come from. */
export type Format = "openai_chat" | "openai_responses" | "anthropic_messages";

/** How readily a request moves up to Frontier. Left out, it is `balanced`. */
export type Sensitivity = "balanced" | "conservative" | "strict";

/** The signals a decision was made on. */
export interface Signals {
  /** How badly the newest tool results failed: none, soft, hard or critical. */
  severity: 0 | 0.3 | 0.7 | 1;
  /** 1 when the conversation is 8 or more turns deep and its newest tool calls wrote, edited, read and planned nothing. */
  spinning: 0 | 1;
  /** 1 when the conversation is 8 or more turns deep and its newest tool calls read or planned, but wrote and edited nothing. */
  exploring: 0 | 1;
  /** The share of the newest tool calls that wrote or edited files, from 0 to 1. */
  productionIntensity: number;
}

export type OverrideReason = "repeated_failure" | "critical_error" | "compaction";

/**
 * The router's answer for one request. `source` says why, and which fields come with it:
 * - `capable_hold`: Frontier, because an earlier move up still holds the session there. No signals were read.
 * - `override`: Frontier, because one signal settles it alone.
 * - `dimensions`: the tier the score points to, because its confidence passed the threshold.
 * - `fall_open`: Standard, because nothing decided.
 */
export type Decision =
  | { tier: "frontier"; source: "capable_hold" }
  | { tier: "frontier"; source: "override"; signals: Signals; override: OverrideReason }
  | { tier: Tier; source: "dimensions"; confidence: number; threshold: number; signals: Signals }
  | { tier: "standard"; source: "fall_open"; signals: Signals };

/** A decision, and how many more requests the session holds on Frontier after it. */
export type DecisionWithHold = Decision & { heldRequests: number };

/**
 * The score behind a decision, from -1 (Standard) to 1 (Frontier). An override has no score,
 * and a score of exactly 0 falls open.
 */
export type Score =
  | { score: null; source: "override"; signals: Signals; override: OverrideReason }
  | { score: number; source: "dimensions"; signals: Signals }
  | { score: 0; source: "fall_open"; signals: Signals };

export function selectAuto(
  messages: unknown[],
  format?: Format,
  sessionId?: string,
  sensitivity?: Sensitivity,
): Promise<Decision>;

export function selectAutoWithHold(
  messages: unknown[],
  format?: Format,
  heldRequests?: number,
  sensitivity?: Sensitivity,
): Promise<DecisionWithHold>;

export function scoreAuto(messages: unknown[], format?: Format): Promise<Score>;

export function useAddon(addon: { Router: new (settings: object) => unknown }): void;

export function presets(): Record<"balanced" | "conservative" | "strict", {
  confidenceThreshold: number;
  recentWindow: number;
  capableHoldTurns: number;
}>;
