import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import router from "./index.cjs";
import { replayDecisions } from "./replay.mjs";

const wasm = readFileSync("target/wasm32-unknown-unknown/release/phantom_router.wasm");
const { instance } = await WebAssembly.instantiate(wasm);
const { buffer, memory, route } = instance.exports;

for (const [preset, settings] of Object.entries(router.presets())) {
  test("WebAssembly matches native decisions on " + preset, async () => {
    let held = 0;
    const messages = [{ role: "user", content: "Fix the build" }];
    const steps = [];
    const wasmDecisions = [];
    for (let i = 0; i < 14; i++) {
      if (i) {
        const id = String(i);
        const tool = { id, type: "function", function: { name: "bash", arguments: '{"command":"make"}' } };
        messages.push({ role: "assistant", content: null, tool_calls: [tool] },
          { role: "tool", tool_call_id: id, content: i === 1 ? "fatal runtime error: out of memory" : "build finished" });
      }
      const expected = await router.selectAutoWithHold(messages, "openai_chat", held, preset);
      const input = Buffer.from(JSON.stringify({ model: "phantom", messages }));
      new Uint8Array(memory.buffer, buffer(), input.length).set(input);
      const size = route(input.length, held, settings.confidenceThreshold, settings.recentWindow, settings.capableHoldTurns);
      const actual = JSON.parse(Buffer.from(memory.buffer, buffer(), size).toString());
      for (const field of ["tier", "source", "heldRequests", "override", "threshold"])
        assert.equal(actual[field], expected[field] ?? null);
      assert.ok(Math.abs((actual.score ?? 0) - (expected.confidence ?? 0)) < 1e-7);
      const ids = { workerId: "main", stepId: String(i) };
      steps.push({ ...ids, messages: [...messages] });
      wasmDecisions.push({
        ...ids, tier: actual.tier, source: actual.source, reason: actual.override ?? actual.source,
        heldBefore: held, heldRequests: actual.heldRequests, reused: false,
      });
      held = expected.heldRequests;
    }
    assert.deepEqual(await replayDecisions(steps, preset), wasmDecisions);
  });
}
