// Build-time: every question as a review card in one language, with rendered HTML and its concept.
import fs from "node:fs";
import path from "node:path";
import { getCollection } from "astro:content";
import matter from "gray-matter";
import { hasKey, t, tl } from "../i18n";
import type { Locale } from "../i18n/locales";
import { md, mdInline } from "./markdown";
import type { Level, Track } from "./levels";

export interface ReviewCard {
  id: string; concept: string; conceptTitle: string; track: Track; level: Level; type: string;
  qHtml: string; kpHtml: string[]; answerHtml: string; followHtml: string[];
}

const cache = new Map<Locale, Promise<ReviewCard[]>>();
export function allCards(lang: Locale): Promise<ReviewCard[]> {
  if (!cache.has(lang)) cache.set(lang, build(lang));
  return cache.get(lang)!;
}

async function build(lang: Locale): Promise<ReviewCard[]> {
  const concepts = await getCollection("concepts");
  const byShort = new Map(concepts.map((c) => [c.id.split("/").pop()!, c]));
  const files = await getCollection("questions");
  const out: ReviewCard[] = [];
  const ids = new Set<string>();
  for (const f of files) {
    const c = byShort.get(f.data.concept);
    if (!c) throw new Error(`[cards] questions/${f.id}.yaml: unknown concept "${f.data.concept}"`);
    const ns = `questions/${f.data.concept}`;
    const cns = `concepts/${f.data.concept}`;
    for (const q of f.data.questions) {
      if (ids.has(q.id)) throw new Error(`[cards] duplicate question id ${q.id}`);
      ids.add(q.id);
      out.push({
        id: q.id, concept: c.id, conceptTitle: t(lang, cns, "title"), track: c.data.track, level: q.level, type: q.type,
        qHtml: await mdInline(t(lang, ns, `${q.id}.q`)),
        kpHtml: await Promise.all(tl(lang, ns, `${q.id}.key_points`).map(mdInline)),
        answerHtml: await md(t(lang, ns, `${q.id}.answer`)),
        followHtml: hasKey(ns, `${q.id}.follow_ups`) ? await Promise.all(tl(lang, ns, `${q.id}.follow_ups`).map(mdInline)) : [],
      });
    }
  }
  return out;
}

export interface MockSession { file: string; date: string; topic: string; level: string; score?: number; weak: string[] }

/** Mock-interview logs written by the /mock-interview skill (sessions/*.md, gitignored). */
export function mockSessions(): MockSession[] {
  const dir = path.resolve("sessions");
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir).filter((f) => f.endsWith(".md")).sort().reverse().map((f) => {
    const { data } = matter(fs.readFileSync(path.join(dir, f), "utf8"));
    const date = data.date instanceof Date ? data.date.toISOString().slice(0, 10) : String(data.date ?? "");
    return { file: f, date, topic: String(data.topic ?? ""), level: String(data.level ?? ""), score: data.score, weak: (data.weak ?? []).map(String) };
  });
}
