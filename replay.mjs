import { createHash } from "node:crypto";
import { presets, selectAutoWithHold } from "./index.cjs";

function validId(value) {
  return typeof value === "string" && value.trim().length > 0 && value === value.trim();
}

function requestFingerprint(format, messages, index) {
  let serialized;
  try {
    serialized = JSON.stringify([format, messages]);
  } catch {
    throw new TypeError(`Step ${index + 1} requires JSON-serializable messages`);
  }
  return createHash("sha256").update(serialized).digest("hex");
}

export async function replayDecisions(steps, sensitivity = "balanced") {
  if (!Array.isArray(steps)) throw new TypeError("Expected an array of steps");
  if (typeof sensitivity !== "string" || !Object.hasOwn(presets(), sensitivity))
    throw new TypeError("Unknown sensitivity");

  const workers = new Map();
  const decisions = [];
  for (const [index, step] of steps.entries()) {
    const { workerId, stepId, messages, format = "openai_chat" } = step ?? {};
    if (!validId(workerId) || !validId(stepId) || !Array.isArray(messages) || typeof format !== "string")
      throw new TypeError(`Step ${index + 1} requires workerId, stepId, a messages array and an optional format string`);

    const worker = workers.get(workerId) ?? { remaining: 0, completed: new Map() };
    const prior = worker.completed.get(stepId);
    const fingerprint = requestFingerprint(format, messages, index);
    if (prior) {
      if (prior.fingerprint !== fingerprint)
        throw new Error(`Step ${index + 1} conflicts with an earlier request for this worker and step`);
      decisions.push({ ...prior.decision, reused: true });
      continue;
    }

    const heldBefore = worker.remaining;
    const { tier, source, override, heldRequests } = await selectAutoWithHold(messages, format, heldBefore, sensitivity)
      .catch(error => {
        if (error.code === "MODULE_NOT_FOUND") throw error;
        throw new Error(`Step ${index + 1} could not be routed. Check the format and messages.`);
      });
    const decision = {
      workerId, stepId, tier, source, reason: override ?? source, heldBefore, heldRequests, reused: false,
    };
    worker.completed.set(stepId, { fingerprint, decision });
    worker.remaining = heldRequests;
    workers.set(workerId, worker);
    decisions.push(decision);
  }
  return decisions;
}
