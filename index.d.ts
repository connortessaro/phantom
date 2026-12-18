export interface Signals {
  severity: number;
  spinning: number;
  exploring: number;
  productionIntensity: number;
}

export type OverrideReason = "repeated_failure" | "critical_error" | "compaction";

export function selectAuto(
  messages: unknown[],
  format?: "openai_chat" | "openai_responses" | "anthropic_messages",
  sessionId?: string,
  sensitivity?: "balanced" | "conservative" | "strict",
): Promise<{
  tier: "standard" | "frontier";
  source: string;
  confidence?: number;
  threshold?: number;
  signals?: Signals;
  override?: OverrideReason;
}>;

export function selectAutoWithHold(
  messages: unknown[],
  format?: "openai_chat" | "openai_responses" | "anthropic_messages",
  heldRequests?: number,
  sensitivity?: "balanced" | "conservative" | "strict",
): Promise<{
  tier: "standard" | "frontier";
  source: string;
  confidence?: number;
  threshold?: number;
  signals?: Signals;
  override?: OverrideReason;
  heldRequests: number;
}>;

export function scoreAuto(
  messages: unknown[],
  format?: "openai_chat" | "openai_responses" | "anthropic_messages",
): Promise<{
  score: number | null;
  source: string;
  signals?: Signals;
  override?: OverrideReason;
}>;

export function useAddon(addon: { Router: new (settings: object) => unknown }): void;

export function presets(): Record<"balanced" | "conservative" | "strict", {
  confidenceThreshold: number;
  recentWindow: number;
  capableHoldTurns: number;
}>;
