// Maths for the RAG visualisations. Everything is deterministic: no randomness, no network, no neural model.
//
// 1. RagPipelineLab: a toy RAG retrieval pipeline over an INVENTED internal wiki ("AcmeDrive", a made-up product).
//    - Chunking: fixed size with overlap over whitespace words ("one word = one token" in this toy).
//    - BM25 (Lucene-style IDF) over the chunks.
//    - A TOY "dense" retriever, not a neural model: each word is normalised, mapped to a hand-written synonym group
//      (a stand-in for what an embedding model learns), error codes all map to ONE shared feature, the features are
//      IDF-weighted and hashed into 64 dimensions, and the vector is L2-normalised. Score = cosine.
//    - Hybrid: reciprocal rank fusion (RRF, k = 60) of the two full rankings.
//    - Metrics over the 10 questions: recall@k (hit rate: a top-k chunk contains the WHOLE gold answer span) and MRR
//      within the top k.
// 2. RagCostCalc: the token budget of one RAG call and its cost with example prices and prompt caching.

// ---------------------------------------------------------------- corpus (invented)
export interface Page { id: string; title: string; paras: string[] }
export interface Question { id: string; text: string; page: string; answer: string; kind: "code" | "paraphrase" | "plain" }

export const PAGES: Page[] = [
  {
    id: "plans", title: "Plans and storage",
    paras: [
      "AcmeDrive has three plans: Personal, Team and Enterprise. Every plan includes the desktop app, the mobile app and the web app. You can change plans at any time from the Billing page, and the price difference is prorated to the day.",
      "The Personal plan includes 200 GB of storage for one user. The Team plan includes 2 TB per user, pooled across the whole team. Enterprise storage is set in the contract.",
      "Files in the trash do not count toward your storage. On the Personal plan, deleted files stay in the trash for 30 days. On the Team plan, deleted files stay in the trash for 90 days, and admins can restore them for any member.",
      "Invoices are emailed to the billing contact on the first day of each month. To close your account, contact support; your files are removed 30 days after the account closes.",
    ],
  },
  {
    id: "signin", title: "Sign-in and security",
    paras: [
      "AcmeDrive supports sign-in with email and password, with Google, and with single sign-on through SAML on the Enterprise plan.",
      "To reset a lost password, click Reset on the login screen and follow the emailed link. The link stays valid for 30 minutes.",
      "Two-step verification adds a code from an authenticator app to every login. Admins can require it for the whole team from the Security page.",
      "To connect single sign-on, open the Admin Console, choose Security and then SSO. Paste the metadata URL from your identity provider, map the email attribute, and press Test before you turn SSO on for everyone.",
      "Sessions end after 14 days without activity. An admin can sign out all devices of a member at once from the Members page.",
    ],
  },
  {
    id: "sync", title: "Sync and the desktop app",
    paras: [
      "The desktop app keeps a local copy of every folder you mark for sync. Changes upload in the background as soon as you save a file.",
      "Selective sync lets you keep large folders only in the cloud. Right-click a folder and choose Online only to free space on your disk.",
      "When two people edit the same file while offline, AcmeDrive keeps both versions. The second one is saved as a conflict copy with the editor's name and the date in the file name.",
      "If sync stops, check the status icon in the menu bar first. A yellow icon means sync is paused, and a red icon means the app cannot reach the server.",
      "To move your files to a new computer, install the desktop app there and sign in. Choose the same sync folder location, and the app downloads everything again; you do not need to copy files by hand.",
    ],
  },
  {
    id: "sharing", title: "Sharing",
    paras: [
      "You can share any file or folder by link or by inviting people by email. Links can be view-only or allow editing.",
      "Sharing with people outside your company is allowed on the Personal and Team plans. On Enterprise, an admin decides whether external sharing is on, and it is off by default.",
      "Shared links can have a password and an expiry date. Expired links show a message instead of the file.",
      "When you remove someone from a shared folder, they lose access at once, but copies they already downloaded stay on their devices.",
    ],
  },
  {
    id: "versions", title: "Versions and recovery",
    paras: [
      "AcmeDrive keeps earlier versions of every file. The Personal plan keeps versions for 30 days and the Team plan for 180 days.",
      "To restore an earlier version, right-click the file, choose Version history, pick the version you want and press Restore. The current version is kept as a new entry, so nothing is lost.",
      "Ransomware recovery can roll back a whole folder to a point in time. It is available on the Team and Enterprise plans.",
    ],
  },
  {
    id: "errors", title: "Error codes",
    paras: [
      "Error codes start with the letter E and a number. The first digit tells you the area: 3 for sign-in, 4 for uploads and 5 for the server.",
      "Error E3001 means the session has expired. Sign in again to continue.",
      "Error E3005 means two-step verification failed. Check the clock on your phone.",
      "Error E4102 means the upload was interrupted because the network connection dropped. The app retries automatically.",
      "Error E4105 means the folder is read-only for you. Ask the owner for edit access.",
      "Error E4130 means the file name contains characters that are not allowed, such as a colon or a question mark. Rename the file and try again.",
      "Error E5120 means the server is busy. Wait a few minutes; no action is needed on your side.",
      "Error E4127 means the upload was rejected because the file is larger than the size limit of your plan. Large videos and disk images are the usual cause. Split the file into parts, or ask an admin to move the team to a plan with a higher limit.",
      "Error E5003 means a maintenance window is in progress. The status page shows when it ends.",
      "Error E4140 means the folder has reached its item limit. Archive old items first.",
      "Error E5007 means the service is down. Retry later.",
    ],
  },
];

export const QUESTIONS: Question[] = [
  { id: "q1", kind: "code", page: "errors", text: "What does error E4127 mean?",
    answer: "Error E4127 means the upload was rejected because the file is larger than the size limit of your plan." },
  { id: "q2", kind: "paraphrase", page: "signin", text: "I can't remember my passcode. How do I get back into my account?",
    answer: "To reset a lost password, click Reset on the login screen and follow the emailed link. The link stays valid for 30 minutes." },
  { id: "q3", kind: "plain", page: "plans", text: "How long are deleted files kept on the Team plan?",
    answer: "On the Team plan, deleted files stay in the trash for 90 days," },
  { id: "q4", kind: "plain", page: "signin", text: "How do I set up single sign-on for my team?",
    answer: "To connect single sign-on, open the Admin Console, choose Security and then SSO. Paste the metadata URL from your identity provider, map the email attribute, and press Test before you turn SSO on for everyone." },
  { id: "q5", kind: "plain", page: "sync", text: "How do I move my files to a new computer?",
    answer: "To move your files to a new computer, install the desktop app there and sign in. Choose the same sync folder location, and the app downloads everything again; you do not need to copy files by hand." },
  { id: "q6", kind: "plain", page: "plans", text: "How much storage does the Personal plan include?",
    answer: "The Personal plan includes 200 GB of storage for one user." },
  { id: "q7", kind: "plain", page: "sharing", text: "Can I share a folder with someone outside my company?",
    answer: "Sharing with people outside your company is allowed on the Personal and Team plans. On Enterprise, an admin decides whether external sharing is on, and it is off by default." },
  { id: "q8", kind: "plain", page: "sync", text: "What happens when two people change the same file offline?",
    answer: "When two people edit the same file while offline, AcmeDrive keeps both versions. The second one is saved as a conflict copy with the editor's name and the date in the file name." },
  { id: "q9", kind: "plain", page: "sync", text: "Why is the sync icon red?",
    answer: "a red icon means the app cannot reach the server." },
  { id: "q10", kind: "plain", page: "versions", text: "How can I get an old version of a document back?",
    answer: "To restore an earlier version, right-click the file, choose Version history, pick the version you want and press Restore." },
];

// ---------------------------------------------------------------- text normalisation
const STOP = new Set(("a an the and or of to in on for with by at from is are be been it its this that these those as i you your my me we our " +
  "do does did how what why can t if so there they their them any all into get will has have was when which then also not no " +
  "much one long same there s about only").split(/\s+/));

/** Words → normalised terms: lowercase, split on non-alphanumerics, drop a plural "s", drop stop words. */
export function terms(text: string): string[] {
  const out: string[] = [];
  for (const raw of text.toLowerCase().match(/[a-z0-9]+/g) ?? []) {
    let w = raw;
    if (w.length > 3 && w.endsWith("s") && !w.endsWith("ss")) w = w.slice(0, -1);
    if (!STOP.has(w)) out.push(w);
  }
  return out;
}

/** Whitespace tokens: the toy's "tokens" for chunking and prompt size. */
export const words = (text: string) => text.split(/\s+/).filter(Boolean);

// ---------------------------------------------------------------- chunking
/**
 * Fixed-size chunking with overlap. Returns [start, end) pairs over n tokens.
 * Chunks start at 0, size − overlap, 2(size − overlap), …; each covers min(size, n − start) tokens.
 * The last chunk is the first one that reaches the end (it may be shorter). n = 0 → [].
 * Throws if size < 1, overlap < 0 or overlap ≥ size.
 */
export function chunkSpans(n: number, size: number, overlap: number): [number, number][] {
  if (!Number.isInteger(size) || size < 1) throw new Error("size must be a positive integer");
  if (!Number.isInteger(overlap) || overlap < 0 || overlap >= size) throw new Error("need 0 <= overlap < size");
  const out: [number, number][] = [];
  const step = size - overlap;
  for (let s = 0; s < n; s += step) {
    out.push([s, Math.min(s + size, n)]);
    if (s + size >= n) break;
  }
  return out;
}

/** Number of chunks: 1 + ceil((n − size) / (size − overlap)) for n > size; 1 for 0 < n ≤ size; 0 for n = 0. */
export const chunkCount = (n: number, size: number, overlap: number) =>
  n <= 0 ? 0 : n <= size ? 1 : 1 + Math.ceil((n - size) / (size - overlap));

export interface Chunk { i: number; page: string; title: string; start: number; end: number; text: string; terms: string[] }

/** Each page is chunked on its own (a chunk never spans two pages). Paragraph breaks are ignored: plain fixed-size chunking. */
export function buildChunks(size: number, overlap: number, pages: Page[] = PAGES): Chunk[] {
  const out: Chunk[] = [];
  for (const p of pages) {
    const w = words(p.paras.join(" "));
    for (const [s, e] of chunkSpans(w.length, size, overlap)) {
      const text = w.slice(s, e).join(" ");
      out.push({ i: out.length, page: p.id, title: p.title, start: s, end: e, text, terms: terms(text) });
    }
  }
  return out;
}

/** Token span [start, end) of a question's gold answer inside its page. Throws if the answer text is not found. */
export function goldSpan(q: Question, pages: Page[] = PAGES): [number, number] {
  const page = pages.find((p) => p.id === q.page);
  if (!page) throw new Error(`no page ${q.page}`);
  const w = words(page.paras.join(" ")), a = words(q.answer);
  for (let s = 0; s + a.length <= w.length; s++) {
    let ok = true;
    for (let j = 0; j < a.length && ok; j++) ok = w[s + j] === a[j];
    if (ok) return [s, s + a.length];
  }
  throw new Error(`answer of ${q.id} not found in page ${q.page}`);
}

/** A chunk "holds the answer" if it is on the right page and contains the whole gold span. */
export const holdsAnswer = (c: Chunk, page: string, [gs, ge]: [number, number]) => c.page === page && c.start <= gs && c.end >= ge;
/** How many gold tokens a chunk contains (for partial hits). */
export const goldOverlap = (c: Chunk, page: string, [gs, ge]: [number, number]) =>
  c.page === page ? Math.max(0, Math.min(c.end, ge) - Math.max(c.start, gs)) : 0;

// ---------------------------------------------------------------- BM25
export const bm25Idf = (N: number, n: number) => Math.log(1 + (N - n + 0.5) / (n + 0.5));

/**
 * BM25 with the (k1 + 1) factor and Lucene's IDF. docs = term lists. Repeated query terms count once per occurrence.
 * If every document is empty (avgdl = 0), all scores are 0.
 */
export function bm25Scores(query: string[], docs: string[][], k1 = 1.2, b = 0.75): number[] {
  const N = docs.length;
  const scores = new Array(N).fill(0);
  if (N === 0) return scores;
  const avgdl = docs.reduce((s, d) => s + d.length, 0) / N;
  if (avgdl === 0) return scores;
  const df = new Map<string, number>();
  for (const d of docs) for (const t of new Set(d)) df.set(t, (df.get(t) ?? 0) + 1);
  const tfs = docs.map((d) => { const m = new Map<string, number>(); for (const t of d) m.set(t, (m.get(t) ?? 0) + 1); return m; });
  for (const t of query) {
    const idf = bm25Idf(N, df.get(t) ?? 0);
    for (let i = 0; i < N; i++) {
      const f = tfs[i].get(t) ?? 0;
      if (f === 0) continue;
      scores[i] += (idf * f * (k1 + 1)) / (f + k1 * (1 - b + (b * docs[i].length) / avgdl));
    }
  }
  return scores;
}

// ---------------------------------------------------------------- the toy dense retriever
/**
 * Hand-written synonym groups: the toy's stand-in for what an embedding model learns from data. Each word maps to the
 * first word of its group. Words are already normalised by terms() (lowercase, no plural "s").
 */
export const SYNONYMS: string[][] = [
  ["password", "passcode", "passphrase", "credential"],
  ["forget", "forgot", "forgotten", "lost", "remember"],
  ["login", "signin", "sign", "account", "log"],
  ["restore", "recover", "reset", "back", "roll"],
  ["file", "document", "doc"],
  ["edit", "change", "modify", "editing"],
  ["earlier", "older", "old", "previou"],
  ["computer", "laptop", "machine", "device"],
  ["move", "transfer", "migrate"],
  ["company", "organisation", "organization"],
  ["outside", "external"],
  ["storage", "space", "quota"],
  ["delete", "deleted", "removed", "remove", "trash"],
  ["keep", "kept", "stay", "retain"],
];
const SYN = new Map<string, string>();
for (const g of SYNONYMS) for (const w of g) SYN.set(w, g[0]);
/** Error codes such as e4127: the toy maps ALL of them to one shared feature. */
export const isCode = (t: string) => /^e\d{3,}$/.test(t);
export const concept = (t: string) => (isCode(t) ? "<error-code>" : SYN.get(t) ?? t);

export const DENSE_DIM = 64;
/** FNV-1a 32-bit hash: deterministic, so the same word always lands in the same dimension. */
export function fnv1a(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
  return h >>> 0;
}

export interface DenseModel { idf: Map<string, number>; N: number }
/** "Fit" the toy model: document frequencies of the concepts over the chunks. */
export function fitDense(docs: string[][]): DenseModel {
  const df = new Map<string, number>();
  for (const d of docs) for (const c of new Set(d.map(concept))) df.set(c, (df.get(c) ?? 0) + 1);
  const N = docs.length, idf = new Map<string, number>();
  for (const [c, n] of df) idf.set(c, bm25Idf(N, n));
  return { idf, N };
}
/** Embed a term list: concepts with weight (1 + ln tf) · idf, hashed with a sign into 64 dims, then L2-normalised. */
export function embed(ts: string[], m: DenseModel): number[] {
  const v = new Array(DENSE_DIM).fill(0);
  const tf = new Map<string, number>();
  for (const t of ts) { const c = concept(t); tf.set(c, (tf.get(c) ?? 0) + 1); }
  for (const [c, f] of tf) {
    const idf = m.idf.get(c) ?? bm25Idf(m.N, 0);
    const h = fnv1a(c);
    v[h % DENSE_DIM] += ((h >>> 16) & 1 ? 1 : -1) * (1 + Math.log(f)) * idf;
  }
  const norm = Math.hypot(...v);
  return norm === 0 ? v : v.map((x) => x / norm);
}
export const dot = (a: number[], b: number[]) => a.reduce((s, x, i) => s + x * b[i], 0);

// ---------------------------------------------------------------- ranking, fusion, metrics
/** Indices sorted by score, best first; ties go to the lower index. */
export const rankBy = (scores: number[]) => scores.map((s, i) => [s, i] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1]).map(([, i]) => i);

/** Reciprocal rank fusion: score(d) = Σ 1 / (k + rank), ranks from 1. Returns ids best first; ties → smaller id. */
export function rrf(rankings: number[][], k = 60): { ids: number[]; scores: Map<number, number> } {
  const s = new Map<number, number>();
  for (const r of rankings) r.forEach((d, i) => s.set(d, (s.get(d) ?? 0) + 1 / (k + i + 1)));
  const ids = [...s.keys()].sort((a, b) => s.get(b)! - s.get(a)! || a - b);
  return { ids, scores: s };
}

/** recall@k: |top-k ∩ relevant| / |relevant| (0 if nothing is relevant). */
export function recallAtK(retrieved: number[], relevant: Set<number>, k: number): number {
  if (relevant.size === 0) return 0;
  let hit = 0;
  for (const d of retrieved.slice(0, k)) if (relevant.has(d)) hit++;
  return hit / relevant.size;
}
/** Reciprocal rank within the list: 1 / (rank of the first relevant item), 0 if none. */
export function reciprocalRank(retrieved: number[], relevant: Set<number>): number {
  const i = retrieved.findIndex((d) => relevant.has(d));
  return i < 0 ? 0 : 1 / (i + 1);
}
export const mrr = (lists: number[][], rels: Set<number>[]) => lists.reduce((s, l, i) => s + reciprocalRank(l, rels[i]), 0) / lists.length;
/** nDCG@k with gain = grade and discount log2(rank + 1). gains: grade per item id (missing = 0). IDCG = 0 → 0. */
export function ndcgAtK(retrieved: number[], gains: Map<number, number>, k: number): number {
  const dcg = retrieved.slice(0, k).reduce((s, d, i) => s + (gains.get(d) ?? 0) / Math.log2(i + 2), 0);
  const ideal = [...gains.values()].filter((g) => g > 0).sort((a, b) => b - a).slice(0, k);
  const idcg = ideal.reduce((s, g, i) => s + g / Math.log2(i + 2), 0);
  return idcg === 0 ? 0 : dcg / idcg;
}

// ---------------------------------------------------------------- the whole toy pipeline
export type Retriever = "bm25" | "dense" | "hybrid";
export interface LabConfig { size: number; overlap: number; retriever: Retriever; k: number }
export interface QResult {
  q: Question; gold: [number, number]; goldLen: number; fits: boolean; // fits: some chunk holds the whole answer
  ranking: number[]; scores: Map<number, number>; top: number[];
  rankOfAnswer: number | null; // 1-based rank of the first chunk holding the answer in the FULL ranking
  hit: boolean; rr: number; contextTokens: number; goldTokensInContext: number;
}
export interface LabResult { chunks: Chunk[]; perQ: QResult[]; recall: number; mrr: number; ranks: Record<Retriever, number[][]> }

/** System-prompt size in the toy prompt, and the toy context budget it is compared with (in words). */
export const TOY_SYSTEM_TOKENS = 40;
export const TOY_BUDGET = 300;

export function runPipeline(cfg: LabConfig, pages: Page[] = PAGES, questions: Question[] = QUESTIONS): LabResult {
  const chunks = buildChunks(cfg.size, cfg.overlap, pages);
  const docs = chunks.map((c) => c.terms);
  const dm = fitDense(docs);
  const dvec = docs.map((d) => embed(d, dm));
  const ranks: Record<Retriever, number[][]> = { bm25: [], dense: [], hybrid: [] };
  const perQ: QResult[] = questions.map((q) => {
    const qt = terms(q.text);
    const bm = bm25Scores(qt, docs);
    const qv = embed(qt, dm);
    const de = dvec.map((v) => dot(v, qv));
    const rb = rankBy(bm), rd = rankBy(de);
    const fused = rrf([rb, rd]);
    ranks.bm25.push(rb); ranks.dense.push(rd); ranks.hybrid.push(fused.ids);
    const scoreMap = new Map<number, number>();
    const ranking = cfg.retriever === "bm25" ? rb : cfg.retriever === "dense" ? rd : fused.ids;
    if (cfg.retriever === "bm25") bm.forEach((s, i) => scoreMap.set(i, s));
    else if (cfg.retriever === "dense") de.forEach((s, i) => scoreMap.set(i, s));
    else fused.scores.forEach((s, i) => scoreMap.set(i, s));
    const gold = goldSpan(q, pages);
    const rel = new Set(chunks.filter((c) => holdsAnswer(c, q.page, gold)).map((c) => c.i));
    const top = ranking.slice(0, cfg.k);
    const ri = ranking.findIndex((i) => rel.has(i));
    const covered = new Set<number>();
    for (const i of top) { const c = chunks[i]; if (c.page === q.page) for (let t = Math.max(c.start, gold[0]); t < Math.min(c.end, gold[1]); t++) covered.add(t); }
    return {
      q, gold, goldLen: gold[1] - gold[0], fits: rel.size > 0, ranking, scores: scoreMap, top,
      rankOfAnswer: ri < 0 ? null : ri + 1, hit: top.some((i) => rel.has(i)), rr: reciprocalRank(top, rel),
      contextTokens: top.reduce((s, i) => s + (chunks[i].end - chunks[i].start), 0), goldTokensInContext: covered.size,
    };
  });
  return {
    chunks, perQ, ranks,
    recall: perQ.filter((r) => r.hit).length / perQ.length,
    mrr: perQ.reduce((s, r) => s + r.rr, 0) / perQ.length,
  };
}

/** Share of the retrieved text that is the answer (gold tokens in the top k / tokens in the top k), averaged over questions. */
export const answerShare = (res: LabResult) => res.perQ.reduce((s, r) => s + (r.contextTokens ? r.goldTokensInContext / r.contextTokens : 0), 0) / res.perQ.length;
/** Average toy prompt size over the questions. */
export const avgPrompt = (res: LabResult) => res.perQ.reduce((s, r) => s + toyPromptTokens(r), 0) / res.perQ.length;

/** Prompt size of the toy: system prompt + the question + the k retrieved chunks (in words). */
export const toyPromptTokens = (r: QResult) => TOY_SYSTEM_TOKENS + words(r.q.text).length + r.contextTokens;

// The guided tour. Captions are computed live from these configurations (see RagPipelineLab.tsx); the tests check
// that each step's claim holds for this corpus.
export const LAB_DEFAULT: LabConfig = { size: 64, overlap: 16, retriever: "hybrid", k: 3 };
export const STEPS: { key: string; cfg: LabConfig; q: string }[] = [
  { key: "fixed", cfg: LAB_DEFAULT, q: "q3" },
  { key: "small", cfg: { size: 20, overlap: 0, retriever: "hybrid", k: 3 }, q: "q4" },
  { key: "large", cfg: { size: 160, overlap: 0, retriever: "hybrid", k: 3 }, q: "q3" },
  { key: "code", cfg: { ...LAB_DEFAULT, retriever: "bm25" }, q: "q1" },
  { key: "para", cfg: { ...LAB_DEFAULT, retriever: "dense" }, q: "q2" },
  { key: "hybrid", cfg: { ...LAB_DEFAULT, retriever: "hybrid" }, q: "q1" },
];

/** Rank (1-based) of the first answer-holding chunk for one question under each retriever, or null if outside the ranking. */
export function ranksFor(res: LabResult, qid: string): Record<Retriever, number | null> {
  const qi = res.perQ.findIndex((r) => r.q.id === qid);
  const r = res.perQ[qi], rel = new Set(res.chunks.filter((c) => holdsAnswer(c, r.q.page, r.gold)).map((c) => c.i));
  const at = (list: number[]) => { const i = list.findIndex((d) => rel.has(d)); return i < 0 ? null : i + 1; };
  return { bm25: at(res.ranks.bm25[qi]), dense: at(res.ranks.dense[qi]), hybrid: at(res.ranks.hybrid[qi]) };
}
/** recall@k over all questions for a retriever, from the full rankings in a result. */
export function recallFor(res: LabResult, ret: Retriever, k: number): number {
  return res.perQ.filter((r, qi) => {
    const rel = new Set(res.chunks.filter((c) => holdsAnswer(c, r.q.page, r.gold)).map((c) => c.i));
    return res.ranks[ret][qi].slice(0, k).some((d) => rel.has(d));
  }).length / res.perQ.length;
}

// ---------------------------------------------------------------- the cost calculator
export interface CostInputs {
  system: number; history: number; question: number; chunk: number; k: number; answer: number; window: number;
  priceIn: number; priceOut: number; // $ per 1M tokens
  perDay: number; caching: boolean; hitRate: number; readMult: number; writeMult: number;
  minCache: number; // shortest prefix the provider will cache; a shorter prefix is processed without caching
}
export interface CostResult {
  input: number; total: number; fits: boolean; prefix: number; variable: number; cached: boolean;
  inCost: number; outCost: number; perQuery: number; perMonth: number; noCachePerQuery: number;
}
export const DAYS_PER_MONTH = 30;
/**
 * One RAG call. The cacheable prefix is the system prompt plus the chat history (the same bytes as in the previous
 * call); the chunks and the question change every time. With caching on, a hit bills the prefix at readMult × the
 * input price and a miss at writeMult × (the cache write). With caching off the prefix costs 1×.
 */
export function ragCost(c: CostInputs): CostResult {
  const prefix = c.system + c.history;
  const variable = c.k * c.chunk + c.question;
  const input = prefix + variable;
  const total = input + c.answer;
  const cached = c.caching && prefix >= c.minCache;
  const prefixMult = cached ? c.hitRate * c.readMult + (1 - c.hitRate) * c.writeMult : 1;
  const inCost = ((prefix * prefixMult + variable) * c.priceIn) / 1e6;
  const outCost = (c.answer * c.priceOut) / 1e6;
  const perQuery = inCost + outCost;
  const noCachePerQuery = (input * c.priceIn + c.answer * c.priceOut) / 1e6;
  return { input, total, fits: total <= c.window, prefix, variable, cached, inCost, outCost, perQuery, perMonth: perQuery * c.perDay * DAYS_PER_MONTH, noCachePerQuery };
}
/**
 * Defaults: the RAG case's numbers (250 + 50 + 8 × 500 = 4,300 input tokens, 300 output, 50,000 questions a day). Prices are EXAMPLES.
 * minCache = 1,024 is an example: Anthropic's docs list 512 to 4,096 tokens depending on the model.
 */
export const COST_DEFAULT: CostInputs = {
  system: 250, history: 0, question: 50, chunk: 500, k: 8, answer: 300, window: 128_000,
  priceIn: 1, priceOut: 5, perDay: 50_000, caching: false, hitRate: 0.9, readMult: 0.1, writeMult: 1.25, minCache: 1024,
};
