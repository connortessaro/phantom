import assert from "node:assert/strict";
import { createRequire } from "node:module";

const { selectAuto } = createRequire(import.meta.url)("./index.cjs");
const user = { role: "user", content: "Fix the build" };
for (const format of ["openai_chat", "openai_responses", "anthropic_messages"])
  assert.equal((await selectAuto([user], format)).tier, "standard");
const histories = {
  openai_chat: [
    user,
    {
      role: "assistant",
      content: null,
      tool_calls: [
        {
          id: "f",
          type: "function",
          function: { name: "bash", arguments: "{}" },
        },
      ],
    },
    { role: "tool", tool_call_id: "f", content: "out of memory" },
  ],
  openai_responses: [
    user,
    { type: "function_call", call_id: "f", name: "bash", arguments: "{}" },
    { type: "function_call_output", call_id: "f", output: "out of memory" },
  ],
  anthropic_messages: [
    user,
    {
      role: "assistant",
      content: [{ type: "tool_use", id: "f", name: "bash", input: {} }],
    },
    {
      role: "user",
      content: [
        {
          type: "tool_result",
          tool_use_id: "f",
          is_error: true,
          content: "out of memory",
        },
      ],
    },
  ],
};
for (const [format, history] of Object.entries(histories))
  assert.equal((await selectAuto(history, format)).tier, "frontier", format);

const call = (i) => ({
  role: "assistant",
  content: null,
  tool_calls: [{ id: `c${i}`, type: "function", function: { name: "bash", arguments: "{}" } }],
});
const result = (i, content) => ({ role: "tool", tool_call_id: `c${i}`, content });
const failing = histories.openai_chat;
const recovered = [...failing, call(1), result(1, "ok")];
assert.equal((await selectAuto(failing, "openai_chat", "smoke-hold")).tier, "frontier");
assert.deepEqual(await selectAuto(recovered, "openai_chat", "smoke-hold"), { tier: "frontier", source: "capable_hold" });
assert.notEqual((await selectAuto(recovered, "openai_chat")).source, "capable_hold");
console.log(
  "Phantom's router: three request formats pass first-turn and tool-recovery checks, and a session keeps its hold",
);

const oneError = [
  user,
  call(7),
  result(7, "Traceback (most recent call last):\n  File x.py line 3\nError: command failed with exit code 1"),
];
assert.equal((await selectAuto(oneError, "openai_chat", "sens-balanced", "balanced")).tier, "standard");
assert.equal((await selectAuto(oneError, "openai_chat", "sens-default")).tier, "standard");
assert.equal((await selectAuto(oneError, "openai_chat", "sens-conservative", "conservative")).tier, "frontier");
assert.equal((await selectAuto(oneError, "openai_chat", "sens-strict", "strict")).tier, "frontier");
console.log("Phantom's router: sensitivity moves up on one hard error only when conservative or strict");
