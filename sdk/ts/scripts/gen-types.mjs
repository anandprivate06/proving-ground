// Generates src/generated/message.ts from the SAI v0.1 message schema.
// `--check` fails if the committed file is out of date.
import { readFileSync, writeFileSync } from "node:fs";
import { compile } from "json-schema-to-typescript";

const schemaPath = new URL("../../../schemas/sai/v0.1/message.schema.json", import.meta.url);
const outPath = new URL("../src/generated/message.ts", import.meta.url);
const schema = JSON.parse(readFileSync(schemaPath, "utf8"));
const banner =
  "/* Generated from schemas/sai/v0.1/message.schema.json by scripts/gen-types.mjs. Do not edit. */";
const ts = await compile(schema, "SaiMessage", { bannerComment: banner, additionalProperties: false });

if (process.argv.includes("--check")) {
  let current = "";
  try {
    current = readFileSync(outPath, "utf8");
  } catch {
    /* missing */
  }
  if (current !== ts) {
    console.error("src/generated/message.ts is out of date: run `npm run gen:types`");
    process.exit(1);
  }
} else {
  writeFileSync(outPath, ts);
}
