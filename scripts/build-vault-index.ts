// Reads the ML Knowledge Graph vault (read-only) and writes src/data/vault-index.json:
// one compact record per leaf note, used by GoDeeper / TrendsBrief.
// If the vault is missing (e.g. another machine), the committed index is kept as is.
import fs from "node:fs";
import path from "node:path";
import matter from "gray-matter";

const ROOT = path.resolve(import.meta.dirname, "..");
const VAULT = path.resolve(
  ROOT,
  process.env.VAULT_DIR ?? "../ML_Knowledge_Graph_Obsidian/ML Knowledge Graph",
);
const OUT = path.join(ROOT, "src/data/vault-index.json");

export interface VaultNote {
  title: string;
  path: string; // relative to the vault root, without .md
  kind: string;
  date: string;
  domain: string;
  tags: string[];
  aliases: string[];
  summary: string;
  hub: string; // parent note title
  tg: string | null; // public Telegram post
  url: string | null; // first external link
}

function walk(dir: string, out: string[] = []): string[] {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    if (e.name.startsWith(".")) continue;
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, out);
    else if (e.name.endsWith(".md")) out.push(p);
  }
  return out;
}

function clip(s: string, max: number): string {
  if (s.length <= max) return s;
  const cut = s.slice(0, max);
  return cut.slice(0, Math.max(cut.lastIndexOf(" "), max - 40)).replace(/[\s,;:—-]+$/, "") + "…";
}

function parse(file: string): VaultNote | null {
  const { data, content } = matter(fs.readFileSync(file, "utf8"));
  if (!data.kind || data.type === "topic") return null; // hubs / groups are not resources
  const title = (content.match(/^# (.+)$/m)?.[1] ?? path.basename(file, ".md")).trim();
  // summary = bold headline + first plain paragraph after it
  const body = content.split("\n## ")[0];
  const bold = body.match(/^\*\*(.+)\*\*$/m)?.[1] ?? "";
  const para =
    body
      .split("\n\n")
      .map((s) => s.trim())
      .find((s) => s && !/^(#|↑|📣|\*\*|\*About|!\[)/.test(s)) ?? "";
  const links = content.split("\n## Links")[1] ?? "";
  const url = links.match(/\((https?:\/\/[^)\s]+)\)/)?.[1] ?? null;
  const d = data.date instanceof Date ? data.date.toISOString().slice(0, 10) : String(data.date ?? "");
  return {
    title,
    path: path.relative(VAULT, file).replace(/\.md$/, ""),
    kind: String(data.kind),
    date: d,
    domain: String(data.domain ?? ""),
    tags: (data.tags ?? []).map(String),
    aliases: (data.aliases ?? []).map(String),
    summary: clip([bold, para].filter(Boolean).join(" — "), 400),
    hub: String(data.parent_note ?? "").replace(/^\[\[|\]\]$/g, ""),
    tg: data.tg_post ? String(data.tg_post) : null,
    url,
  };
}

if (!fs.existsSync(VAULT)) {
  console.warn(`[vault-index] vault not found at ${VAULT}; keeping the committed index`);
  process.exit(0);
}
const notes = ["ML", "General"]
  .flatMap((d) => walk(path.join(VAULT, d)))
  .map(parse)
  .filter((n): n is VaultNote => n !== null)
  .sort((a, b) => a.path.localeCompare(b.path));
const json = JSON.stringify({ vault: path.basename(VAULT), notes });
const old = fs.existsSync(OUT) ? fs.readFileSync(OUT, "utf8") : "";
if (old !== json) fs.writeFileSync(OUT, json);
console.log(`[vault-index] ${notes.length} notes${old === json ? " (unchanged)" : " written"}`);
