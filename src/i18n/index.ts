// Build-time translation lookup. Every human-readable string on the site comes from here.
// Missing key in en → build error (catches typos). Missing translation → falls back to en with a warning.
import { fmt, type Locale } from "./locales";
import { parseTable, type Table, type Text } from "./table";

const raw = import.meta.glob("./**/*.yaml", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const tables = new Map<string, Table>();
for (const [path, src] of Object.entries(raw)) {
  const ns = path.replace(/^\.\//, "").replace(/\.yaml$/, "");
  tables.set(ns, parseTable(src, ns));
}
const warned = new Set<string>();

function entry(lang: Locale, ns: string, key: string): Text {
  const table = tables.get(ns);
  if (!table) throw new Error(`[i18n] unknown namespace "${ns}" (no src/i18n/${ns}.yaml)`);
  const e = table[key];
  if (!e) throw new Error(`[i18n] missing key ${ns}:${key}`);
  const v = e[lang];
  if (v === undefined || v === "") {
    const id = `${lang}:${ns}:${key}`;
    if (!warned.has(id)) { warned.add(id); console.warn(`[i18n] no ${lang} text for ${ns}:${key}, using en`); }
    return e.en;
  }
  return v;
}

export const hasKey = (ns: string, key: string) => !!tables.get(ns)?.[key];

export function t(lang: Locale, ns: string, key: string, vars?: Record<string, string | number>): string {
  const v = entry(lang, ns, key);
  if (Array.isArray(v)) throw new Error(`[i18n] ${ns}:${key} is a list; use tl()`);
  return fmt(v, vars);
}

export function tl(lang: Locale, ns: string, key: string): string[] {
  const v = entry(lang, ns, key);
  return Array.isArray(v) ? v : [v];
}

/** All string entries under a key prefix, prefix stripped — the props bundle for a React island. */
export function bundle(lang: Locale, ns: string, prefix = ""): Record<string, string> {
  const table = tables.get(ns);
  if (!table) throw new Error(`[i18n] unknown namespace "${ns}"`);
  const out: Record<string, string> = {};
  for (const key of Object.keys(table)) {
    if (!key.startsWith(prefix)) continue;
    const v = entry(lang, ns, key);
    if (typeof v === "string") out[key.slice(prefix.length)] = v;
  }
  return out;
}

/** Bound helpers for one page: const { t, tl } = useT(lang, "ui"). */
export function useT(lang: Locale, ns: string) {
  return {
    t: (key: string, vars?: Record<string, string | number>) => t(lang, ns, key, vars),
    tl: (key: string) => tl(lang, ns, key),
  };
}
