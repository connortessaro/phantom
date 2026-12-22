import { createRequire } from "node:module";

const addon = createRequire(import.meta.url)("./dist/phantom-router.node");

export function historyShadow(fields) {
  let wire = "null";
  if (Array.isArray(fields) && fields.length === 6) {
    const values = Array.from({ length: 6 }, (_, i) => fields[i]);
    if (values.every(v => Number.isSafeInteger(v) && v >= 0 && v <= 0xffffffff)) wire = JSON.stringify(values);
  }
  return JSON.parse(addon.historyShadow(wire));
}
