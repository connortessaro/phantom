import { copyFileSync, renameSync } from "node:fs";

// macOS kills a process that loads signed code rewritten in place: https://developer.apple.com/documentation/security/updating-mac-software
export function replaceFile(source, target) {
  const next = `${target}.next`;
  copyFileSync(source, next);
  renameSync(next, target);
}
