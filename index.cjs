const SENSITIVITY = {
  balanced: { confidenceThreshold: 0.5, recentWindow: 3, capableHoldTurns: 2 },
  conservative: { confidenceThreshold: 0.4, recentWindow: 3, capableHoldTurns: 4 },
  strict: { confidenceThreshold: 0.2, recentWindow: 3, capableHoldTurns: 8 },
};
const SCORE_ONLY = { confidenceThreshold: 0, recentWindow: 3, capableHoldTurns: 0 };

const routers = {};
let loadedAddon;
function addon() {
  loadedAddon ??= require("./dist/phantom-router.node");
  return loadedAddon;
}
function useAddon(given) {
  if (typeof given?.Router !== "function") throw TypeError("useAddon needs the router add-on, an object with a Router class");
  loadedAddon = given;
  for (const name of Object.keys(routers)) delete routers[name];
}
function router(name, settings) {
  const { Router } = addon();
  routers[name] ??= new Router(settings);
  return routers[name];
}

function requestBody(messages, format) {
  if (hasLoneSurrogate(messages)) messages = wellFormed(messages);
  return JSON.stringify({
    model: "phantom",
    ...(format === "openai_responses" ? { input: messages } : { messages }),
  });
}

function answerFrom(decision) {
  return {
    tier: decision.tier,
    source: decision.source,
    ...(typeof decision.confidence === "number" && { confidence: decision.confidence }),
    ...(typeof decision.threshold === "number" && { threshold: decision.threshold }),
    ...(decision.signals && { signals: decision.signals }),
    ...(decision.override && { override: decision.override }),
  };
}

async function pick(name, settings, messages, format, sessionId) {
  if (sessionId && typeof sessionId !== "string") throw TypeError("sessionId must be a string");
  const body = requestBody(messages, format);
  return answerFrom(router(name, settings).route(String(format), body, sessionId || undefined));
}

// A string cut in the middle of an emoji keeps half of it: a "lone surrogate",
// such as "\ud83d" without the "\ude00" that completes 😀. Tool output cut at a
// size limit does this. JSON.stringify writes the half as a \ud83d escape, and
// the router's JSON reader refuses the whole body. So such strings are repaired
// first: toWellFormed() turns the half into U+FFFD (�). The check is a quick
// walk (about 3 ms on a 46 MB conversation); the copy is made only when needed.

function hasLoneSurrogate(value) {
  if (typeof value === "string") return !value.isWellFormed();
  if (value === null || typeof value !== "object") return false;
  for (const key in value) if (!key.isWellFormed() || hasLoneSurrogate(value[key])) return true;
  return false;
}

function wellFormed(value) {
  if (typeof value === "string") return value.toWellFormed();
  if (Array.isArray(value)) return value.map(wellFormed);
  if (value === null || typeof value !== "object") return value;
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key.toWellFormed(), wellFormed(item)]));
}

// Own keys only: "toString" names a property every object inherits, not a preset.
function presetName(sensitivity = "balanced") {
  if (typeof sensitivity !== "string" || !Object.hasOwn(SENSITIVITY, sensitivity))
    throw TypeError(`sensitivity must be one of ${Object.keys(SENSITIVITY).join(", ")}, or left out`);
  return sensitivity;
}

async function selectAuto(messages, format = "openai_chat", sessionId, sensitivity) {
  const level = presetName(sensitivity);
  return pick(level, SENSITIVITY[level], messages, format, sessionId);
}

async function selectAutoWithHold(messages, format = "openai_chat", heldRequests = 0, sensitivity) {
  if (!Number.isInteger(heldRequests) || heldRequests < 0) throw TypeError("heldRequests must be a whole number, 0 or more");
  const level = presetName(sensitivity);
  const body = requestBody(messages, format);
  const routed = router(level, SENSITIVITY[level]).routeWithHold(String(format), body, heldRequests);
  return { ...answerFrom(routed.decision), heldRequests: routed.heldRequests };
}

async function scoreAuto(messages, format = "openai_chat") {
  const answer = await pick("score", SCORE_ONLY, messages, format, undefined);
  let score = null;
  if (answer.source === "fall_open") score = 0;
  else if (answer.source === "dimensions" && typeof answer.confidence === "number")
    score = answer.tier === "frontier" ? answer.confidence : -answer.confidence;
  return {
    score,
    source: answer.source,
    ...(answer.signals && { signals: answer.signals }),
    ...(answer.override && { override: answer.override }),
  };
}

exports.selectAuto = selectAuto;
exports.selectAutoWithHold = selectAutoWithHold;
exports.scoreAuto = scoreAuto;
exports.useAddon = useAddon;

// Use the same settings when embedding the stateless WebAssembly build.
exports.presets = () => structuredClone(SENSITIVITY);
