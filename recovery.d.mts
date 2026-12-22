export type RecoveryObservation = { stepId: string } & (
  | { kind: "edit" | "read" | "truncated" | "environment" | "dependency" | "ambiguous" | "provider_failure" | "unknown" }
  | { kind: "validation"; checkId: string; result: "pass" | "unknown" }
  | { kind: "validation"; checkId: string; result: "fail"; failureId: string; failureCount?: number }
);

export type RecoveryAdvice =
  | { action: "switch"; reason: "stalled_validation" }
  | { action: "retry"; reason: "truncated" | "provider_failure" }
  | { action: "diagnose"; reason: "environment" | "dependency" }
  | { action: "ask"; reason: "ambiguous" }
  | {
      action: "stay";
      reason: "unknown" | "read" | "awaiting_validation" | "validation_passed" | "validation_failed" | "progress" | "changed_failure";
    };

export function recommendRecovery(observations: readonly RecoveryObservation[]): RecoveryAdvice;
