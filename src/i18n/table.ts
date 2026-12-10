// Localization tables: YAML maps of  key → { en: text, ru: text }.
// A text is a string (markdown allowed where the consumer renders markdown) or a list of strings.
// Shared by the site (src/i18n/index.ts) and scripts/i18n.ts.
import { load } from "js-yaml";
import { LOCALES, type Locale } from "./locales";

export type Text = string | string[];
export type Entry = { en: Text } & Partial<Record<Locale, Text>>;
export type Table = Record<string, Entry>;

export function parseTable(src: string, ns: string): Table {
  const data = load(src) as unknown;
  if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error(`[i18n] ${ns}: top level must be a map of keys`);
  const out: Table = {};
  for (const [key, val] of Object.entries(data as Record<string, unknown>)) {
    if (!val || typeof val !== "object" || Array.isArray(val)) throw new Error(`[i18n] ${ns}:${key}: expected {en: …, ru: …}`);
    const e = val as Record<string, unknown>;
    for (const l of Object.keys(e)) if (!LOCALES.includes(l as Locale)) throw new Error(`[i18n] ${ns}:${key}: unknown locale "${l}"`);
    if (e.en === undefined) throw new Error(`[i18n] ${ns}:${key}: missing en`);
    for (const l of LOCALES) {
      const v = e[l];
      if (v === undefined) continue;
      const ok = typeof v === "string" || (Array.isArray(v) && v.every((x) => typeof x === "string"));
      if (!ok) throw new Error(`[i18n] ${ns}:${key}.${l}: must be a string or a list of strings`);
      if (Array.isArray(v) !== Array.isArray(e.en)) throw new Error(`[i18n] ${ns}:${key}.${l}: string/list shape differs from en`);
    }
    out[key] = e as Entry;
  }
  return out;
}

/** Keys missing per locale, for the coverage report. */
export function missing(table: Table, lang: Locale): string[] {
  return Object.entries(table).filter(([, e]) => e[lang] === undefined || e[lang] === "").map(([k]) => k);
}
