#!/usr/bin/env node
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const locales = ["ja", "en", "es", "de", "fr", "pt", "ko", "zh-Hans"];
const files = new Map(
  locales.map((locale) => [
    locale,
    JSON.parse(readFileSync(join(root, "src", "i18n", "locales", `${locale}.json`), "utf8")),
  ]),
);
const baseKeys = Object.keys(files.get("ja")).sort();
let failed = false;

for (const locale of locales) {
  const keys = Object.keys(files.get(locale)).sort();
  const missing = baseKeys.filter((key) => !keys.includes(key));
  const extra = keys.filter((key) => !baseKeys.includes(key));
  const empty = keys.filter((key) => typeof files.get(locale)[key] !== "string" || files.get(locale)[key].length === 0);
  const placeholderMismatch = baseKeys.filter((key) => {
    const placeholders = (value) => [...value.matchAll(/\{([A-Za-z0-9_]+)\}/g)].map((m) => m[1]).sort().join(",");
    return placeholders(files.get("ja")[key]) !== placeholders(files.get(locale)[key]);
  });
  if (missing.length || extra.length || empty.length || placeholderMismatch.length) {
    failed = true;
    console.error(`${locale}: missing=${missing.length} extra=${extra.length} empty=${empty.length} placeholderMismatch=${placeholderMismatch.length}`);
    if (missing.length) console.error(`  missing: ${missing.join(", ")}`);
    if (extra.length) console.error(`  extra: ${extra.join(", ")}`);
    if (empty.length) console.error(`  empty: ${empty.join(", ")}`);
    if (placeholderMismatch.length) console.error(`  placeholders: ${placeholderMismatch.join(", ")}`);
  } else {
    console.log(`${locale}: ${keys.length} keys match ja, placeholders match`);
  }
}

process.exit(failed ? 1 : 0);
