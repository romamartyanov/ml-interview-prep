// Build-time access to the vault index (never shipped to the browser).
import fs from "node:fs";
import path from "node:path";
import index from "../data/vault-index.json";

export interface VaultNote {
  title: string; path: string; kind: string; date: string; domain: string;
  tags: string[]; aliases: string[]; summary: string; hub: string;
  tg: string | null; url: string | null;
}
const notes = (index as { vault: string; notes: VaultNote[] }).notes;
const byTitle = new Map(notes.map((n) => [n.title.toLowerCase(), n]));
export const VAULT_NAME = (index as { vault: string }).vault;

/**
 * obsidian:// links only work on a machine that has the vault, so they are shown only when the
 * vault folder exists (your own build) and hidden otherwise (e.g. the public build on GitHub).
 * Override with VAULT_LINKS=show or VAULT_LINKS=hide. Same default path as scripts/build-vault-index.ts.
 */
export const SHOW_VAULT_LINKS: boolean = process.env.VAULT_LINKS
  ? process.env.VAULT_LINKS === "show"
  : fs.existsSync(path.resolve(process.env.VAULT_DIR ?? "../ML_Knowledge_Graph_Obsidian/ML Knowledge Graph"));

/** Where a note's title links to: the source, else the Telegram post, else the vault (if shown). */
export const mainHref = (n: VaultNote): string | null =>
  n.url ?? n.tg ?? (SHOW_VAULT_LINKS ? obsidianUri(n) : null);

export function obsidianUri(n: VaultNote): string {
  return `obsidian://open?vault=${encodeURIComponent(VAULT_NAME)}&file=${encodeURIComponent(n.path)}`;
}

/** Hand-picked notes by exact title. Throws on a missing title so the build catches renamed notes. */
export function pick(titles: string[], concept: string): VaultNote[] {
  return titles.map((t) => {
    const n = byTitle.get(t.toLowerCase());
    if (!n) throw new Error(`[vault] concept "${concept}": note "${t}" not found in vault index`);
    return n;
  });
}

/** Recent papers / releases / repos carrying any of the tags, newest first. */
export function trends(tags: string[], opts: { months?: number; limit?: number; now?: Date } = {}): VaultNote[] {
  const { months = 18, limit = 8, now = new Date() } = opts;
  const since = new Date(now);
  since.setMonth(since.getMonth() - months);
  const cut = since.toISOString().slice(0, 10);
  const want = new Set(tags);
  return notes
    .filter((n) => ["paper", "release", "repo", "tutorial"].includes(n.kind))
    .filter((n) => n.date >= cut && n.tags.some((t) => want.has(t)))
    .sort((a, b) => b.date.localeCompare(a.date))
    .slice(0, limit);
}
