import assert from "node:assert/strict";
import { test } from "node:test";
import { presets, selectAutoWithHold } from "./index.cjs";
import { replayDecisions } from "./replay.mjs";

const start = [{ role: "user", content: "Fix the build" }];
function failedCheck(id) {
  const tool = { id, type: "function", function: { name: "bash", arguments: '{"command":"cargo test"}' } };
  return [
    { role: "assistant", content: null, tool_calls: [tool] },
    { role: "tool", tool_call_id: id, content: "error[E0308]: mismatched types" },
  ];
}
const first = [...start, ...failedCheck("a")];
const second = [...first, ...failedCheck("b")];
const step = (stepId, messages = start, workerId = "main") => ({ workerId, stepId, messages });

test("a repeated failed check escalates only its worker, and a late retry leaves its hold alone", async () => {
  const steps = [
    step("one", first), step("two", second), step("two", start, "child"), step("three"),
    structuredClone(step("two", second)), step("four"), step("five"),
  ];
  const decisions = await replayDecisions(steps);
  assert.deepEqual(decisions.map(({ workerId, stepId, tier, reason, heldBefore, heldRequests, reused }) =>
    [workerId, stepId, tier, reason, heldBefore, heldRequests, reused]), [
    ["main", "one", "standard", "fall_open", 0, 0, false],
    ["main", "two", "frontier", "repeated_failure", 0, 2, false],
    ["child", "two", "standard", "fall_open", 0, 0, false],
    ["main", "three", "frontier", "capable_hold", 2, 1, false],
    ["main", "two", "frontier", "repeated_failure", 0, 2, true],
    ["main", "four", "frontier", "capable_hold", 1, 0, false],
    ["main", "five", "standard", "fall_open", 0, 0, false],
  ]);
  assert.deepEqual(await replayDecisions(steps), decisions);
  assert.deepEqual(decisions[1], {
    workerId: "main", stepId: "two", tier: "frontier", source: "override",
    reason: "repeated_failure", heldBefore: 0, heldRequests: 2, reused: false,
  });
  assert.doesNotMatch(JSON.stringify(decisions), /Fix the build|cargo test|mismatched types/);
});

test("every insertion of a retry preserves the original native decisions under each preset", async () => {
  const steps = [step("check", first), step("recheck", second), step("next"), step("last")];
  for (const sensitivity of Object.keys(presets())) {
    const expected = [];
    let heldBefore = 0;
    for (const { workerId, stepId, messages } of steps) {
      const { tier, source, override, heldRequests } = await selectAutoWithHold(messages, "openai_chat", heldBefore, sensitivity);
      expected.push({ workerId, stepId, tier, source, reason: override ?? source, heldBefore, heldRequests, reused: false });
      heldBefore = heldRequests;
    }
    for (const [i, original] of steps.entries()) {
      for (let at = i + 1; at <= steps.length; at++) {
        const retry = { ...structuredClone(original), format: "openai_chat" };
        const decisions = await replayDecisions(steps.toSpliced(at, 0, retry), sensitivity);
        assert.deepEqual(decisions, expected.toSpliced(at, 0, { ...expected[i], reused: true }));
      }
    }
  }
});

test("worker IDs scope step IDs, even when they share delimiters or object property names", async () => {
  const a = [step("b:c", second, "a"), step("d", start, "a")];
  const b = [step("c", start, "a:b"), step("d", second, "a:b")];
  const c = [step("constructor", start, "__proto__")];
  const combined = await replayDecisions([a[0], b[0], c[0], b[1], a[1]]);
  for (const steps of [a, b, c]) {
    assert.deepEqual(combined.filter(row => row.workerId === steps[0].workerId), await replayDecisions(steps));
  }
  const [held, fresh] = await Promise.all([replayDecisions(a), replayDecisions([a[1]])]);
  assert.equal(held[1].reason, "capable_hold");
  assert.equal(fresh[0].tier, "standard");
});

test("each supported format reaches the router, and step identity includes the format", async () => {
  const responses = [
    ...start,
    { type: "function_call", call_id: "c", name: "bash", arguments: "{}" },
    { type: "function_call_output", call_id: "c", output: "out of memory" },
  ];
  const anthropic = [
    ...start,
    { role: "assistant", content: [{ type: "tool_use", id: "c", name: "bash", input: {} }] },
    { role: "user", content: [{ type: "tool_result", tool_use_id: "c", content: "out of memory" }] },
  ];
  for (const [format, messages] of [["openai_responses", responses], ["anthropic_messages", anthropic]]) {
    const [decision] = await replayDecisions([{ ...step("x", messages), format }]);
    assert.equal(decision.reason, "critical_error");
    await assert.rejects(replayDecisions([step("x"), { ...step("x"), format }]), /conflict/i);
  }
  await assert.rejects(replayDecisions([step("x"), step("x", second)]), /conflict/i);
});

test("malformed steps fail without echoing request content", async () => {
  assert.deepEqual(await replayDecisions([]), []);
  await assert.rejects(replayDecisions(null), TypeError);
  await assert.rejects(replayDecisions([], "constructor"), TypeError);
  const circular = {};
  circular["private-string"] = circular;
  for (const invalid of [
    null, 1, {}, step(" "), step(23), step("x", null), step("x", [], ""),
    { ...step("x"), format: ["openai_chat"] }, { ...step("x"), format: "private-string" },
    step("x", [{ role: "private-string" }]), step("x", [circular]),
  ]) {
    await assert.rejects(replayDecisions([step("first", second), invalid]), error => {
      assert.doesNotMatch(error.message, /private-string/);
      assert.match(error.message, /step 2/i);
      return true;
    });
  }
});
