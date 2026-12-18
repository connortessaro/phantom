import { createInterface } from "node:readline/promises";
import { stdin, stdout } from "node:process";
import { selectAutoWithHold } from "../index.cjs";

// Each tool result is synthetic. No shell commands or model requests run here.
const steps = [
  ["Start the build task"],
  ["Build runs out of memory", "bash", { command: "make" }, "fatal runtime error: out of memory"],
  ["Read the build settings", "read_file", { path: "Makefile" }, "JOBS=32"],
  ["Reduce parallelism", "write_file", { path: "Makefile", content: "JOBS=2" }, "file written"],
  ["Build succeeds", "bash", { command: "make" }, "build finished"],
];

const preset = process.argv[2] ?? "balanced";
const messages = [{ role: "user", content: "Fix the build on the small CI runner." }];
const terminal = stdin.isTTY && stdout.isTTY ? createInterface({ input: stdin, output: stdout }) : null;
let held = 0;
try {
  console.log("Synthetic build task · " + preset);
  for (const [index, [label, name, input, content]] of steps.entries()) {
    if (name) {
      if (terminal) await terminal.question("Press Enter to see the next step ");
      const id = String(index);
      const call = { id, type: "function", function: { name, arguments: JSON.stringify(input) } };
      messages.push({ role: "assistant", content: null, tool_calls: [call] }, { role: "tool", tool_call_id: id, content });
    }
    const pick = await selectAutoWithHold(messages, "openai_chat", held, preset);
    held = pick.heldRequests;
    console.log([label, pick.tier, pick.override ?? pick.source, "hold " + held].join(" | "));
  }
} finally {
  terminal?.close();
}
