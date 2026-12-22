import { createRequire } from "node:module";

const addon = createRequire(import.meta.url)("./dist/phantom-router.node");

export function recommendRecovery(observations) {
  let input;
  try {
    input = JSON.stringify(observations);
  } catch {
    input = "null";
  }
  return JSON.parse(addon.recommendRecovery(input ?? "null"));
}
