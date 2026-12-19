import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { homedir } from "node:os";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { replaceFile } from "./replace-file.mjs";
import { TOOLCHAIN, ensureToolchain } from "./rustup.mjs";

const here = fileURLToPath(new URL(".", import.meta.url));
const toolchainCache = process.env.VERCEL ? join(here, ".cache/rust") : join(homedir(), ".cache/phantom/rust");
const targetDir = join(here, ".cache/phantom-router/target");
const env = {
  ...process.env,
  RUSTUP_HOME: join(toolchainCache, "rustup"),
  CARGO_HOME: join(toolchainCache, "cargo"),
  RUSTUP_TOOLCHAIN: TOOLCHAIN,
  CARGO_TARGET_DIR: targetDir,
  PATH: `${join(toolchainCache, "cargo/bin")}:${process.env.PATH}`,
};
const cargo = (args) => execFileSync("cargo", args, { cwd: here, env, stdio: "inherit" });

function routerVersion() {
  const files = [];
  const walk = (dir) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) walk(path);
      else files.push(path);
    }
  };
  walk(join(here, "src"));
  walk(join(here, "node/src"));
  files.push(...["Cargo.toml", "Cargo.lock", "node/Cargo.toml", "node/build.rs", "index.cjs"].map((name) => join(here, name)));
  const hash = createHash("sha256");
  for (const file of files.map((path) => relative(here, path)).sort()) {
    hash.update(`${file}\n`).update(readFileSync(join(here, file))).update("\n");
  }
  return hash.digest("hex").slice(0, 12);
}

const started = Date.now();
await ensureToolchain({ cache: toolchainCache, env });
if (process.argv.includes("--check")) {
  cargo(["check", "--locked", "--workspace", "--all-targets"]);
  process.exit(0);
}
// Cargo names the library by platform; Node loads any of them as `.node`.
const library = {
  darwin: "libphantom_router_node.dylib",
  win32: "phantom_router_node.dll",
}[process.platform] ?? "libphantom_router_node.so";
const dist = join(here, "dist");
mkdirSync(dist, { recursive: true });

if (process.argv.includes("--test")) {
  cargo(["test", "--locked", "--workspace"]);
  cargo(["build", "--locked", "-p", "phantom-router-node", "--features", "panic-for-tests"]);
  replaceFile(join(targetDir, "debug", library), join(dist, "panic-for-tests.node"));
}
cargo(["build", "--locked", "--release", "-p", "phantom-router-node"]);
const addOn = join(dist, "phantom-router.node");
replaceFile(join(targetDir, "release", library), addOn);
const licenses = ["LICENSE", "LICENSE-APACHE"].map((name) => readFileSync(join(here, name), "utf8"));
writeFileSync(join(dist, "LICENSE"), licenses.join("\n"));
copyFileSync(join(here, "NOTICE"), join(dist, "NOTICE"));
writeFileSync(
  join(dist, "source.json"),
  JSON.stringify({ version: routerVersion(), platform: process.platform, arch: process.arch }),
);

const { selectAuto } = createRequire(import.meta.url)("./index.cjs");
assert.equal((await selectAuto([{ role: "user", content: "Hello" }])).tier, "standard");
await import("./smoke.mjs");
const megabytes = (statSync(addOn).size / 1024 / 1024).toFixed(1);
console.log(
  `Phantom's router built and loaded on ${process.platform}/${process.arch}: ${megabytes} MB in ${((Date.now() - started) / 1000).toFixed(1)} s`,
);
