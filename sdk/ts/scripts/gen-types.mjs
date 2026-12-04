// Generates src/generated/message.ts (SAI v0.1) and src/generated/message-v0.2.ts (SAI v0.2)
// from the SAI message schemas. `--check` fails if a committed file is out of date.
import { readFileSync, writeFileSync } from "node:fs";
import { compile } from "json-schema-to-typescript";

const targets = [
  { version: "v0.1", out: "message.ts", name: "SaiMessage" },
  { version: "v0.2", out: "message-v0.2.ts", name: "SaiMessageV02" },
];
let stale = false;
for (const t of targets) {
  const rel = `schemas/sai/${t.version}/message.schema.json`;
  const schemaPath = new URL(`../../../${rel}`, import.meta.url);
  const outPath = new URL(`../src/generated/${t.out}`, import.meta.url);
  const schema = JSON.parse(readFileSync(schemaPath, "utf8"));
  const banner = `/* Generated from ${rel} by scripts/gen-types.mjs. Do not edit. */`;
  const ts = await compile(schema, t.name, { bannerComment: banner, additionalProperties: false });
  if (process.argv.includes("--check")) {
    let current = "";
    try {
      current = readFileSync(outPath, "utf8");
    } catch {
      /* missing */
    }
    if (current !== ts) {
      console.error(`src/generated/${t.out} is out of date: run \`npm run gen:types\``);
      stale = true;
    }
  } else {
    writeFileSync(outPath, ts);
  }
}
if (stale) process.exit(1);
