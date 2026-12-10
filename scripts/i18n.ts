// Localization table tools.
//   npm run i18n               coverage report: missing / probably-untranslated keys per locale (exit 1 if any missing)
//   npm run i18n:export        whole table → i18n-export.csv (namespace, key, en, ru, …) for a spreadsheet view
import fs from "node:fs";
import path from "node:path";
import { LOCALES } from "../src/i18n/locales";
import { missing, parseTable, type Table, type Text } from "../src/i18n/table";

const DIR = path.resolve(import.meta.dirname, "../src/i18n");
function walk(dir: string): string[] {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) =>
    e.isDirectory() ? walk(path.join(dir, e.name)) : e.name.endsWith(".yaml") ? [path.join(dir, e.name)] : []);
}
const tables: [string, Table][] = walk(DIR).sort().map((f) => {
  const ns = path.relative(DIR, f).replace(/\.yaml$/, "");
  return [ns, parseTable(fs.readFileSync(f, "utf8"), ns)];
});
const flat = (v: Text | undefined) => (v === undefined ? "" : Array.isArray(v) ? v.join("\n• ") : v);

const cmd = process.argv[2] ?? "check";
if (cmd === "export") {
  const esc = (s: string) => `"${s.replace(/"/g, '""')}"`;
  const rows = [["namespace", "key", ...LOCALES].map(esc).join(",")];
  for (const [ns, table] of tables)
    for (const [key, e] of Object.entries(table)) rows.push([ns, key, ...LOCALES.map((l) => flat(e[l]))].map(esc).join(","));
  const out = path.resolve(DIR, "../../i18n-export.csv");
  fs.writeFileSync(out, "﻿" + rows.join("\n") + "\n"); // BOM so Excel/Numbers read UTF-8 Cyrillic
  console.log(`wrote ${path.relative(process.cwd(), out)}: ${rows.length - 1} keys × ${LOCALES.length} languages`);
} else {
  let bad = 0;
  let total = 0;
  console.log(`namespace`.padEnd(32) + LOCALES.map((l) => l.padStart(12)).join(""));
  for (const [ns, table] of tables) {
    const n = Object.keys(table).length;
    total += n;
    const cells = LOCALES.map((l) => {
      const m = missing(table, l).length;
      bad += m;
      return `${n - m}/${n}`.padStart(12);
    });
    console.log(ns.padEnd(32) + cells.join(""));
    for (const l of LOCALES.filter((l) => l !== "en")) {
      for (const k of missing(table, l)) console.log(`   missing ${l}: ${k}`);
      // Long texts identical to English are probably untranslated (short ones like "LoRA" are fine).
      for (const [k, e] of Object.entries(table))
        if (e[l] !== undefined && flat(e[l]) === flat(e.en) && flat(e.en).length > 40) console.log(`   same as en (${l}): ${k}`);
    }
  }
  console.log(`${total} keys; ${bad === 0 ? "all translated" : `${bad} missing`}`);
  process.exit(bad === 0 ? 0 : 1);
}
