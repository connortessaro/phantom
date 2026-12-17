// Installs the pinned Rust toolchain for build.mjs: downloads
// rustup-init for this computer, checks it against the SHA-256 file Rust
// publishes next to it, and only then runs it.
//
// Rust's docs list the download and checksum URLs (the "Manual installation"
// section): https://rust-lang.github.io/rustup/installation/other.html
//   https://static.rust-lang.org/rustup/dist/<target-triple>/rustup-init
//   https://static.rust-lang.org/rustup/dist/<target-triple>/rustup-init.sha256
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export const TOOLCHAIN = "1.99";

const DOWNLOADS = "https://static.rust-lang.org/rustup/dist";

export function rustupTarget(platform, arch) {
  const cpu = { arm64: "aarch64", x64: "x86_64" }[arch];
  const system = { darwin: "apple-darwin", linux: "unknown-linux-gnu" }[platform];
  if (!cpu || !system) {
    throw new Error(
      `No rustup-init download for ${platform}/${arch}. Install Rust ${TOOLCHAIN} yourself and run cargo from the repository root.`,
    );
  }
  return `${cpu}-${system}`;
}

export function expectedSha256(text) {
  const hash = text.trim().split(/\s+/)[0]?.toLowerCase() ?? "";
  if (!/^[0-9a-f]{64}$/.test(hash)) {
    throw new Error("The rustup-init checksum file does not hold a SHA-256 hash.");
  }
  return hash;
}

export function verifyDownload(bytes, checksumText) {
  const expected = expectedSha256(checksumText);
  const actual = createHash("sha256").update(bytes).digest("hex");
  if (actual !== expected) {
    throw new Error(`rustup-init failed its checksum: expected ${expected}, got ${actual}. It was not run.`);
  }
}

async function download(url, fetchUrl) {
  const response = await fetchUrl(url);
  if (!response.ok) throw new Error(`Downloading ${url} failed: HTTP ${response.status}`);
  return Buffer.from(await response.arrayBuffer());
}

export async function fetchRustupInit(target, folder, fetchUrl = fetch) {
  const url = `${DOWNLOADS}/${target}/rustup-init`;
  const program = await download(url, fetchUrl);
  const checksum = (await download(`${url}.sha256`, fetchUrl)).toString("utf8");
  verifyDownload(program, checksum);
  mkdirSync(folder, { recursive: true });
  const path = join(folder, "rustup-init");
  writeFileSync(path, program);
  chmodSync(path, 0o755);
  return path;
}

/**
 * True when `rustup` lists the pinned toolchain as installed. `rustup toolchain
 * list` prints lines such as `1.99-aarch64-apple-darwin (active, default)`, and
 * `no installed toolchains` when there are none. Unlike `rustup which` or
 * `cargo`, it never installs a missing toolchain on its own: rustup does that
 * automatically but calls it deprecated, so the build installs it by name.
 */
export function toolchainInstalled(rustup, env, run = execFileSync) {
  try {
    const listing = String(run(rustup, ["toolchain", "list"], { env, encoding: "utf8" }));
    return listing.split("\n").some((line) => line.startsWith(`${TOOLCHAIN}-`));
  } catch {
    return false;
  }
}

export async function ensureToolchain({
  cache,
  env,
  platform = process.platform,
  arch = process.arch,
  fetchUrl = fetch,
  run = execFileSync,
}) {
  const rustup = join(env.CARGO_HOME, "bin/rustup");
  if (!existsSync(rustup)) {
    const installer = await fetchRustupInit(rustupTarget(platform, arch), cache, fetchUrl);
    run(
      installer,
      ["-y", "--no-modify-path", "--profile", "minimal", "--default-toolchain", TOOLCHAIN],
      { env, stdio: "inherit" },
    );
    return "installed rustup";
  }
  if (!toolchainInstalled(rustup, env, run)) {
    run(rustup, ["toolchain", "install", TOOLCHAIN, "--profile", "minimal"], { env, stdio: "inherit" });
    return "installed toolchain";
  }
  return "already installed";
}
