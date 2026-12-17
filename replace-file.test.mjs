import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { replaceFile } from "./replace-file.mjs";

const targetDir = fileURLToPath(new URL("./.cache/phantom-router/target/", import.meta.url));
const firstBuild = join(targetDir, "release/libphantom_router_node.dylib");
const secondBuild = join(targetDir, "debug/libphantom_router_node.dylib");
const loadAddOn = "process.dlopen({ exports: {} }, process.argv[1]);";

test("a rebuilt add-on loads while a running process still holds the old one", { skip: process.platform !== "darwin" || !existsSync(firstBuild) || !existsSync(secondBuild) }, async (context) => {
  const dir = mkdtempSync(join(tmpdir(), "phantom-router-"));
  const addOn = join(dir, "phantom-router.node");
  replaceFile(firstBuild, addOn);
  const holder = spawn(process.execPath, ["-e", `${loadAddOn} console.log("loaded"); setInterval(() => {}, 1000);`, addOn]);
  context.after(() => {
    holder.kill();
    rmSync(dir, { recursive: true, force: true });
  });
  await new Promise((resolve) => holder.stdout.once("data", resolve));

  replaceFile(secondBuild, addOn);

  const load = spawnSync(process.execPath, ["-e", loadAddOn, addOn]);
  assert.deepEqual({ status: load.status, signal: load.signal }, { status: 0, signal: null });
});
