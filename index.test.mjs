import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import { test } from "node:test";

const require = createRequire(import.meta.url);

const phantom = require("./index.cjs");

const SETTINGS ={ confidenceThreshold: 0.5, recentWindow: 3, capableHoldTurns: 2 };
const body = (messages) => JSON.stringify({ model: "phantom", messages });

test("TypeScript failures agree across formats, locations, exit wrappers and error flags", async () => {
  const diagnostic = "quote.ts(3,28): error TS2322: Type 'string' is not assignable to type 'number'.";
  const moved = diagnostic.replace("(3,28):", ":4:5 -");
  const other = "rates.ts(1,7): error TS2304: Cannot find name 'fee'.";
  const formats = {
    openai_chat: (id, output, error, name) => [
      { role:"assistant", content:null, tool_calls:[{ id, type:"function", function:{ name, arguments:'{"command":"tsc"}' } }] },
      { role:"tool", tool_call_id:id, content:output, ...(error && { is_error:true }) },
    ],
    openai_responses: (id, output, error, name) => [
      { type:"function_call", name, call_id:id, arguments:'{"command":"tsc"}' },
      { type:"function_call_output", call_id:id, output },
    ],
    anthropic_messages: (id, output, error, name) => [
      { role:"assistant", content:[{ type:"tool_use", name, id, input:{command:"tsc"} }] },
      { role:"user", content:[{ type:"tool_result", tool_use_id:id, content:output, is_error:error }] },
    ],
  };
  for (const [format, call] of Object.entries(formats)) {
    const pick = (first, second, name = "bash") => phantom.selectAutoWithHold([
      ...call("one", first, false, name), ...(second ? call("two", second, true, name) : []),
    ], format, 0, "balanced");
    assert.equal((await pick(diagnostic)).signals.severity, 0.7, format);
    assert.equal((await pick(diagnostic, moved + "\nExit code: 2")).override, "repeated_failure", format);
    assert.equal((await pick(diagnostic + "\n" + other, other + "\n" + moved)).override, "repeated_failure", format);
    assert.equal((await pick(diagnostic + "\n" + other, moved)).tier, "standard", format);
    assert.equal((await pick(diagnostic, diagnostic.replace("2322","2304"))).tier, "standard", format);
    assert.equal((await pick(diagnostic, null, "read")).signals.severity, 0, format);
    assert.equal((await pick("See the error TS2322: Type mismatch")).signals.severity, 0, format);
  }
});

test("a panic in the router reaches JavaScript as an Error, and the process carries on", () => {
  const { Router } = require("./dist/panic-for-tests.node");
  const router = new Router(SETTINGS);
  assert.throws(() => router.route("panic", body([]), undefined), (error) => error instanceof Error && /test panic/.test(error.message));
  assert.equal(router.route("openai_chat", body([{ role: "user", content: "hi" }]), undefined).tier, "standard");
  assert.throws(() => new Router({ ...SETTINGS, recentWindow: 2 ** 32 - 1 }), /test panic/);
});

test("the add-on refuses a window of zero and a threshold outside 0 to 1", () => {
  const { Router } = require("./dist/phantom-router.node");
  assert.throws(() => new Router({ ...SETTINGS, recentWindow: 0 }), /recent_window must be 1 or more/);
  assert.throws(() => new Router({ ...SETTINGS, confidenceThreshold: 1.5 }), /confidence_threshold must be between 0 and 1, got 1.5/);
  const narrowest = new Router({ ...SETTINGS, recentWindow: 1 });
  assert.equal(narrowest.route("openai_chat", body([{ role: "user", content: "hi" }]), undefined).tier, "standard");
});

test("overlapping requests on one session apply in the order they were called", async () => {
  const { selectAuto } = phantom;
  const outOfMemory = [
    { role: "user", content: "Fix the build" },
    { role: "assistant", content: null, tool_calls: [{ id: "c1", type: "function", function: { name: "bash", arguments: '{"command":"make"}' } }] },
    { role: "tool", tool_call_id: "c1", content: "fatal runtime error: out of memory" },
  ];
  const quiet = [{ role: "user", content: "hi" }];
  for (let round = 0; round < 20; round++) {
    const answers = await Promise.all([outOfMemory, quiet, quiet, quiet, quiet].map((messages) => selectAuto(messages, "openai_chat", `overlap-${round}`)));
    assert.deepEqual(
      answers.map((answer) => answer.source),
      ["override", "capable_hold", "capable_hold", "fall_open", "fall_open"],
    );
  }
});

test("answers carry the four signals, and an override its reason", async () => {
  const { selectAuto, scoreAuto } = phantom;
  const call = (id, command) => ({ role: "assistant", content: null, tool_calls: [{ id, type: "function", function: { name: "bash", arguments: JSON.stringify({ command }) } }] });
  const result = (id, content) => ({ role: "tool", tool_call_id: id, content });
  const start = [{ role: "user", content: "Fix the build" }];
  const outOfMemory = [...start, call("c1", "make"), result("c1", "fatal runtime error: out of memory")];

  const moved = await selectAuto(outOfMemory, "openai_chat", "signals");
  assert.equal(moved.override, "critical_error");
  assert.deepEqual(moved.signals, { severity: 1, spinning: 0, exploring: 0, productionIntensity: 0 });
  const held = await selectAuto(start, "openai_chat", "signals");
  assert.deepEqual(held, { tier: "frontier", source: "capable_hold" });

  const edited = [...start, call("c1", "sed -i 's/a/b/' src/app.ts"), result("c1", "")];
  const scored = await selectAuto(edited, "openai_chat");
  assert.equal(scored.source, "dimensions");
  assert.deepEqual(scored.signals, { severity: 0, spinning: 0, exploring: 0, productionIntensity: 1 });
  assert.equal(scored.override, undefined);
  assert.deepEqual(await scoreAuto(edited, "openai_chat"), { score: -scored.confidence, source: "dimensions", signals: scored.signals });

  const compacted = [{ role: "user", content: "This session is being continued from a previous conversation that ran out of context." }];
  assert.equal((await scoreAuto(compacted, "openai_chat")).override, "compaction");
  assert.deepEqual((await selectAuto(start, "openai_chat")).signals, { severity: 0, spinning: 0, exploring: 0, productionIntensity: 0 });

  const soft = [...start, call("c1", "npm test"), result("c1", "Process exited with code 1")];
  assert.equal((await scoreAuto(soft, "openai_chat")).signals.severity, 0.3);
  const hard = [...start, call("c1", "python x.py"), result("c1", "Traceback (most recent call last):\nValueError: bad")];
  assert.equal((await scoreAuto(hard, "openai_chat")).signals.severity, 0.7);
});

test("each source's answer has the fields index.d.ts gives it, in order", async () => {
  const { selectAuto, selectAutoWithHold, scoreAuto } = phantom;
  const call = (id, command) => ({ role: "assistant", content: null, tool_calls: [{ id, type: "function", function: { name: "bash", arguments: JSON.stringify({ command }) } }] });
  const result = (id, content) => ({ role: "tool", tool_call_id: id, content });
  const quiet = [{ role: "user", content: "Fix the build" }];
  const outOfMemory = [...quiet, call("c1", "make"), result("c1", "fatal runtime error: out of memory")];
  const edited = [...quiet, call("c1", "sed -i 's/a/b/' src/app.ts"), result("c1", "")];
  const fields = (answer) => Object.keys(answer);

  const override = ["tier", "source", "signals", "override"];
  const held = ["tier", "source"];
  const dimensions = ["tier", "source", "confidence", "threshold", "signals"];
  const fallOpen = ["tier", "source", "signals"];
  assert.deepEqual(fields(await selectAuto(outOfMemory, "openai_chat", "fields")), override);
  assert.deepEqual(fields(await selectAuto(quiet, "openai_chat", "fields")), held);
  assert.deepEqual(fields(await selectAuto(edited, "openai_chat")), dimensions);
  assert.deepEqual(fields(await selectAuto(quiet, "openai_chat")), fallOpen);
  for (const [messages, heldRequests, expected] of [[outOfMemory, 0, override], [quiet, 1, held], [edited, 0, dimensions], [quiet, 0, fallOpen]])
    assert.deepEqual(fields(await selectAutoWithHold(messages, "openai_chat", heldRequests)), [...expected, "heldRequests"]);

  const overrideScore = await scoreAuto(outOfMemory, "openai_chat");
  assert.deepEqual(fields(overrideScore), ["score", "source", "signals", "override"]);
  assert.equal(overrideScore.score, null);
  assert.deepEqual(fields(await scoreAuto(edited, "openai_chat")), ["score", "source", "signals"]);
  assert.deepEqual(await scoreAuto(quiet, "openai_chat"), { score: 0, source: "fall_open", signals: { severity: 0, spinning: 0, exploring: 0, productionIntensity: 0 } });
});

test("selectAutoWithHold takes the hold in and gives the new one back", async () => {
  const { selectAutoWithHold } = phantom;
  const outOfMemory = [
    { role: "user", content: "Fix the build" },
    { role: "assistant", content: null, tool_calls: [{ id: "c1", type: "function", function: { name: "bash", arguments: '{"command":"make"}' } }] },
    { role: "tool", tool_call_id: "c1", content: "fatal runtime error: out of memory \ud83d" },
  ];
  const quiet = [{ role: "user", content: "hi" }];

  const moved = await selectAutoWithHold(outOfMemory, "openai_chat", 0);
  assert.deepEqual(
    { tier: moved.tier, source: moved.source, override: moved.override, heldRequests: moved.heldRequests },
    { tier: "frontier", source: "override", override: "critical_error", heldRequests: 2 },
  );
  assert.equal((await selectAutoWithHold(outOfMemory, "openai_chat", 0, "strict")).heldRequests, 8);

  assert.deepEqual(await selectAutoWithHold(quiet, "openai_chat", moved.heldRequests), { tier: "frontier", source: "capable_hold", heldRequests: 1 });
  assert.deepEqual(await selectAutoWithHold(quiet, "openai_chat", 1), { tier: "frontier", source: "capable_hold", heldRequests: 0 });
  const scored = await selectAutoWithHold(quiet, "openai_chat", 0);
  assert.equal(scored.source, "fall_open");
  assert.equal(scored.heldRequests, 0);

  await assert.rejects(selectAutoWithHold(quiet, "openai_chat", -1), /heldRequests/);
  await assert.rejects(selectAutoWithHold(quiet, "openai_chat", 1.5), /heldRequests/);
});

test("a preset must be one of the three by name, and leaving it out picks balanced", async () => {
  const { selectAuto, selectAutoWithHold } = phantom;
  const outOfMemory = [
    { role: "user", content: "Fix the build" },
    { role: "assistant", content: null, tool_calls: [{ id: "c1", type: "function", function: { name: "bash", arguments: '{"command":"make"}' } }] },
    { role: "tool", tool_call_id: "c1", content: "fatal runtime error: out of memory" },
  ];
  for (const [sensitivity, heldRequests] of [[undefined, 2], ["balanced", 2], ["conservative", 4], ["strict", 8]]) {
    assert.equal((await selectAutoWithHold(outOfMemory, "openai_chat", 0, sensitivity)).heldRequests, heldRequests);
  }
  const refused = /sensitivity must be one of balanced, conservative, strict, or left out/;
  for (const sensitivity of ["stict", "BALANCED", "toString", "__proto__", "", null, 1]) {
    await assert.rejects(selectAuto(outOfMemory, "openai_chat", undefined, sensitivity), refused);
    await assert.rejects(selectAutoWithHold(outOfMemory, "openai_chat", 0, sensitivity), refused);
  }
});

test("a message cut in the middle of an emoji still routes", async () => {
  const cut = [
    { role: "user", content: "Fix the build \ud83d" },
    { role: "assistant", content: null, tool_calls: [{ id: "c", type: "function", function: { name: "bash", arguments: '{"command":"make \\ud83d"}' } }] },
    { role: "tool", tool_call_id: "c", content: "fatal runtime error: out of memory \ud83d" },
  ];
  const { tier, source } = await phantom.selectAuto(cut, "openai_chat", "cut");
  assert.deepEqual({ tier, source }, { tier: "frontier", source: "override" });
  const { score } = await phantom.scoreAuto(cut, "openai_chat");
  assert.equal(score, null);
  const anthropic = [{ role: "user", content: [{ type: "text", text: "\udc00 half" }] }];
  assert.equal((await phantom.selectAuto(anthropic, "anthropic_messages")).tier, "standard");
});

test("useAddon takes the add-on from the caller, and refuses anything that is not one", async () => {
  delete require.cache[require.resolve("./index.cjs")];
  const fresh = require("./index.cjs");
  assert.throws(() => fresh.useAddon({}), /needs the router add-on/);
  assert.throws(() => fresh.useAddon(undefined), /needs the router add-on/);

  const real = require("./dist/phantom-router.node");
  let built = 0;
  class Counting {
    constructor(settings) {
      built++;
      this.inner = new real.Router(settings);
    }
    route(...args) {
      return this.inner.route(...args);
    }
  }
  fresh.useAddon({ Router: Counting });
  const answer = await fresh.selectAuto([{ role: "user", content: "hi" }], "openai_chat");
  assert.equal(answer.tier, "standard");
  assert.equal(built, 1);
});

test("the offline example shows exactly when the default hold expires", () => {
  const run = (preset) => execFileSync(process.execPath, ["examples/routing.mjs", preset], { encoding: "utf8" })
    .trim().split("\n").slice(1).map(line => line.split(" | ").slice(1));
  assert.deepEqual(run("balanced"), [
    ["standard", "fall_open", "hold 0"],
    ["frontier", "critical_error", "hold 2"],
    ["frontier", "capable_hold", "hold 1"],
    ["frontier", "capable_hold", "hold 0"],
    ["standard", "dimensions", "hold 0"],
  ]);
  for (const [preset, left] of [["conservative", 1], ["strict", 5]]) {
    assert.deepEqual(run(preset).at(-1), ["frontier", "capable_hold", "hold " + left]);
  }
});
