import assert from "node:assert/strict";
import { test } from "node:test";
import { selectAuto, selectAutoWithHold } from "./index.cjs";
import { recommendRecovery } from "./recovery.mjs";

const edit = { kind: "edit" };
const read = { kind: "read" };
const failed = { kind: "validation", checkId: "tests", result: "fail", failureId: "shipping" };
const passed = { kind: "validation", checkId: "tests", result: "pass" };
const events = (...steps) => steps.map((step, i) => ({ stepId: String(i), ...step }));
const stalled = events(failed, read, edit, failed, edit, read, failed);

test("only two completed edits with the same failing check support switching", () => {
  assert.deepEqual(recommendRecovery(stalled), { action: "switch", reason: "stalled_validation" });
  for (const steps of [
    [failed, read, failed, read, failed],
    [failed, edit, edit, failed],
    [failed, edit, passed, edit, failed],
    [failed, edit, { ...failed, checkId: "other" }, edit, failed],
    [failed, edit, { ...failed, failureId: "other" }, edit, failed],
    [failed, edit, { ...failed, failureCount: 2 }, edit, failed],
    [failed, edit, failed, { kind: "unknown" }, edit, failed],
  ]) assert.equal(recommendRecovery(events(...steps)).action, "stay");
});

test("a new result replaces a stale switch recommendation", () => {
  for (const [next, reason] of [
    [passed, "validation_passed"], [read, "read"], [edit, "awaiting_validation"],
    [{ ...failed, failureId: "another" }, "changed_failure"],
    [{ ...passed, result: "unknown" }, "unknown"],
  ]) assert.deepEqual(recommendRecovery([...stalled, { stepId: "last", ...next }]), { action: "stay", reason });

  const progress = [5, 3, 1].map(failureCount => ({ ...failed, failureCount }));
  assert.deepEqual(recommendRecovery(events(progress[0], edit, progress[1], edit, progress[2])),
    { action: "stay", reason: "progress" });
  const afterStall = [progress[0], edit, progress[0], edit, progress[0]];
  assert.equal(recommendRecovery(events(...afterStall)).action, "switch");
  assert.equal(recommendRecovery(events(...afterStall, edit, progress[1])).reason, "progress");
  assert.equal(recommendRecovery(events(...afterStall, edit, progress[1], edit, progress[1])).action, "stay");
  assert.equal(recommendRecovery(events(...afterStall, passed, edit, progress[0])).action, "stay");
});

test("the same observation can be replayed and a conflicting retry fails closed", () => {
  const original = [...stalled, { stepId: "verified", ...passed }];
  const expected = { action: "stay", reason: "validation_passed" };
  assert.deepEqual(recommendRecovery(original), expected);
  assert.deepEqual(recommendRecovery([...original, ...structuredClone(original)]), expected);
  assert.deepEqual(recommendRecovery([...original, { ...original[0], failureId: "another" }]),
    { action: "stay", reason: "unknown" });
});

test("explicit blockers take precedence over stale validation failures", () => {
  for (const [kind, action] of [
    ["truncated", "retry"], ["environment", "diagnose"], ["dependency", "diagnose"],
    ["ambiguous", "ask"], ["provider_failure", "retry"],
  ]) {
    assert.deepEqual(recommendRecovery([...stalled, { stepId: "block", kind }]), { action, reason: kind });
  }
});

test("incomplete or unsanitized observations cannot produce a recovery action", () => {
  const circular = [];
  circular.push(circular);
  for (const input of [
    null, circular, [], [{}], [null], events({ ...failed, failureCount: -1 }), events({ ...failed, failureId: "" }),
    events({ ...edit, success: false }), events({ ...failed, output: "private" }),
    [{ stepId: "1", kind: "private" }], [{ kind: "truncated" }],
  ]) assert.deepEqual(recommendRecovery(input), { action: "stay", reason: "unknown" });
});

test("diagnosis leaves critical overrides and both routing hold paths untouched", async () => {
  const start = [{ role: "user", content: "Fix the build" }];
  const critical = [...start,
    { role: "assistant", content: null, tool_calls: [{ id: "c", type: "function", function: { name: "bash", arguments: "{}" } }] },
    { role: "tool", tool_call_id: "c", content: "out of memory" },
  ];
  assert.equal((await selectAuto(critical, "openai_chat", "isolation")).override, "critical_error");
  const first = await selectAutoWithHold(critical);
  assert.equal(first.heldRequests, 2);
  for (let i = 0; i < 3; i++) assert.equal(recommendRecovery(stalled).action, "switch");
  assert.deepEqual(await selectAutoWithHold(critical), first);
  assert.equal((await selectAutoWithHold(start, "openai_chat", 2)).heldRequests, 1);
  assert.equal((await selectAuto(start, "openai_chat", "isolation")).source, "capable_hold");
  assert.equal((await selectAuto(start, "openai_chat", "other")).tier, "standard");
});
