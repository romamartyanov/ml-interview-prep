import { describe, expect, it } from "vitest";
import {
  COST_DEFAULT, LAB_DEFAULT, PAGES, QUESTIONS, STEPS, TOY_BUDGET, answerShare, avgPrompt, bm25Idf, bm25Scores, buildChunks,
  chunkCount, chunkSpans, concept, dot, embed, fitDense, goldOverlap, goldSpan, holdsAnswer, mrr, ndcgAtK, rankBy, ragCost, ranksFor,
  recallAtK, recallFor, reciprocalRank, rrf, runPipeline, terms, words,
} from "./logic";

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b)));

describe("chunking", () => {
  it("hand example from the page: 2,000 tokens, size 500, overlap 100 → 5 chunks, the last one 400 tokens", () => {
    const s = chunkSpans(2000, 500, 100);
    expect(s).toEqual([[0, 500], [400, 900], [800, 1300], [1200, 1700], [1600, 2000]]);
    expect(chunkCount(2000, 500, 100)).toBe(5);
    expect(s.reduce((a, [x, y]) => a + y - x, 0)).toBe(2400);
  });

  it("every token is in some chunk, neighbours share exactly `overlap` tokens, and the count formula holds", () => {
    for (const n of [0, 1, 7, 50, 64, 65, 100, 173, 1000]) for (const [size, ov] of [[1, 0], [5, 0], [5, 4], [20, 5], [64, 16], [100, 99]]) {
      const s = chunkSpans(n, size, ov);
      expect(s.length).toBe(chunkCount(n, size, ov));
      const covered = new Array(n).fill(false);
      for (const [a, b] of s) { expect(b - a).toBeLessThanOrEqual(size); for (let t = a; t < b; t++) covered[t] = true; }
      expect(covered.every(Boolean)).toBe(true);
      for (let i = 1; i < s.length; i++) {
        expect(s[i][0]).toBe(s[i - 1][0] + size - ov);
        expect(s[i - 1][1] - s[i][0]).toBe(ov);
      }
      if (n > 0) { expect(s[0][0]).toBe(0); expect(s[s.length - 1][1]).toBe(n); }
      // no chunk after the one that reached the end
      if (s.length > 1) expect(s[s.length - 2][1]).toBeLessThan(n);
    }
  });

  it("edge cases: n ≤ size gives one chunk; overlap ≥ size or size < 1 throws", () => {
    expect(chunkSpans(10, 64, 16)).toEqual([[0, 10]]);
    expect(chunkSpans(0, 64, 16)).toEqual([]);
    expect(() => chunkSpans(10, 4, 4)).toThrow();
    expect(() => chunkSpans(10, 4, 5)).toThrow();
    expect(() => chunkSpans(10, 0, 0)).toThrow();
    expect(() => chunkSpans(10, 4, -1)).toThrow();
  });

  it("an answer of L tokens is always whole inside some chunk iff L ≤ overlap + 1 (exhaustive check)", () => {
    const n = 120;
    for (const [size, ov] of [[10, 0], [10, 3], [12, 6], [20, 5]]) {
      const s = chunkSpans(n, size, ov);
      for (let L = 1; L <= size; L++) {
        let always = true;
        for (let a = 0; a + L <= n; a++) if (!s.some(([x, y]) => x <= a && a + L <= y)) { always = false; break; }
        expect(always).toBe(L <= ov + 1);
      }
    }
  });
});

describe("BM25", () => {
  it("IDF numbers from the page (N = 1,000; Lucene form)", () => {
    close(bm25Idf(1000, 2), 5.992464047441065);
    close(bm25Idf(1000, 300), 1.2033070253399583);
    close(bm25Idf(1000, 1000), 0.0004996252914324798);
    expect(bm25Idf(1000, 1000)).toBeGreaterThan(0); // a term in every doc still has a small positive IDF
  });

  it("hand example: docs [x y] and [x x z w], k1 = 1.2, b = 0.75", () => {
    const docs = [["x", "y"], ["x", "x", "z", "w"]];
    // avgdl = 3; IDF(x) = ln(1 + 0.5/2.5) = ln 1.2; IDF(z) = ln 2
    const sx = bm25Scores(["x"], docs);
    close(sx[0], Math.log(1.2) * 2.2 / 1.9); // f = 1, |D| = 2: 1 + 1.2 (0.25 + 0.75·2/3) = 1.9
    close(sx[1], Math.log(1.2) * 4.4 / 3.5); // f = 2, |D| = 4: 2 + 1.2 (0.25 + 0.75·4/3) = 3.5
    close(sx[0], 0.21110917102457905);
    close(sx[1], 0.2292042428266858);
    const sz = bm25Scores(["z"], docs);
    close(sz[1], 0.6099695188927519);
    expect(sz[0]).toBe(0);
  });

  it("term-frequency saturation from the page: f = 1, 3, 10 at average length → 1.0, 1.571, 1.964 (× IDF)", () => {
    // one doc with the term f times and one doc of the same length without it: avgdl = that length
    const tfPart = (f: number) => {
      const len = 20, d1 = [...Array(f).fill("t"), ...Array(len - f).fill("u")], d2 = Array(len).fill("v");
      return bm25Scores(["t"], [d1, d2])[0] / bm25Idf(2, 1);
    };
    close(tfPart(1), 1.0);
    close(tfPart(3), 1.5714285714285714);
    close(tfPart(10), 1.9642857142857144);
  });

  it("b = 0 switches off length normalisation; b = 0.75 punishes the long doc", () => {
    const short = ["t", "a"], long = ["t", ...Array(30).fill("a")], other = ["c"];
    const s0 = bm25Scores(["t"], [short, long, other], 1.2, 0);
    close(s0[0], s0[1]);
    const s75 = bm25Scores(["t"], [short, long, other], 1.2, 0.75);
    expect(s75[0]).toBeGreaterThan(s75[1]);
  });

  it("k1 = 0 ignores term frequency; repeated query terms count twice; empty docs give zeros", () => {
    const docs = [["t"], ["t", "t", "t"], ["u"]];
    const s = bm25Scores(["t"], docs, 0, 0.75);
    close(s[0], s[1]);
    close(bm25Scores(["t", "t"], docs)[1], 2 * bm25Scores(["t"], docs)[1]);
    expect(bm25Scores(["t"], [[], []])).toEqual([0, 0]);
  });
});

describe("fusion and metrics", () => {
  it("RRF worked example from the vector-search page: A (1st, 3rd), C (2nd, 2nd), B (only 1st in one list)", () => {
    const A = 0, B = 1, C = 2, D = 3;
    const { ids, scores } = rrf([[A, C, D], [B, C, A]]);
    close(scores.get(A)!, 0.032266458495966696);
    close(scores.get(C)!, 0.03225806451612903);
    close(scores.get(B)!, 1 / 61);
    expect(ids.slice(0, 3)).toEqual([A, C, B]);
  });

  it("RRF keeps an identical order, and breaks exact ties by the smaller id", () => {
    expect(rrf([[5, 2, 9, 1], [5, 2, 9, 1]]).ids).toEqual([5, 2, 9, 1]);
    expect(rrf([[7, 3], [3, 7]]).ids).toEqual([3, 7]); // both 1/61 + 1/62
  });

  it("recall@k, reciprocal rank and MRR hand examples", () => {
    expect(recallAtK([4, 1, 9, 2], new Set([1, 2]), 2)).toBe(0.5);
    expect(recallAtK([4, 1, 9, 2], new Set([1, 2]), 4)).toBe(1);
    expect(recallAtK([4], new Set(), 1)).toBe(0);
    expect(reciprocalRank([4, 1, 9], new Set([9]))).toBeCloseTo(1 / 3, 12);
    expect(reciprocalRank([4, 1, 9], new Set([7]))).toBe(0);
    close(mrr([[1, 2], [5, 6, 7], [8]], [new Set([1]), new Set([7]), new Set([0])]), (1 + 1 / 3 + 0) / 3); // 0.444 from the page
  });

  it("nDCG: the page's binary example (0.693), an ideal list (1), a graded example and the no-relevant case", () => {
    const g = new Map([[2, 1], [3, 1]]);
    close(ndcgAtK([1, 2, 3, 4, 5], g, 5), 0.6934264036172708);
    close(ndcgAtK([3, 2, 1], g, 3), 1);
    const graded = new Map([[10, 2], [11, 3], [12, 0], [13, 1]]); // grades 2, 3, 0, 1 in ranked order, gain = grade
    close(ndcgAtK([10, 11, 12, 13], graded, 4), 0.9079364505194771);
    expect(ndcgAtK([1, 2], new Map(), 2)).toBe(0);
  });

  it("rankBy sorts by score and breaks ties by the lower index", () => {
    expect(rankBy([0.2, 0.5, 0.5, 0.1])).toEqual([1, 2, 0, 3]);
  });
});

describe("the toy dense retriever", () => {
  it("vectors are unit length; synonyms share a concept; all error codes share one feature", () => {
    const docs = buildChunks(64, 16).map((c) => c.terms);
    const m = fitDense(docs);
    for (const d of docs.slice(0, 5)) close(Math.hypot(...embed(d, m)), 1, 1e-12);
    expect(concept("passcode")).toBe(concept("password"));
    expect(concept("laptop")).toBe(concept("computer"));
    expect(concept("e4127")).toBe(concept("e3001"));
    close(dot(embed(["e4127"], m), embed(["e3001"], m)), 1, 1e-12);
    expect(terms("Files can't sync")).toEqual(["file", "sync"]);
  });
});

describe("the toy corpus and the guided tour", () => {
  it("is invented and small: 6 pages, 10 questions, every gold answer found in its page", () => {
    expect(PAGES.length).toBe(6);
    expect(QUESTIONS.length).toBe(10);
    const paras = PAGES.reduce((s, p) => s + p.paras.length, 0);
    expect(paras).toBeGreaterThanOrEqual(30);
    expect(paras).toBeLessThanOrEqual(60);
    for (const q of QUESTIONS) { const [a, b] = goldSpan(q); expect(b - a).toBe(words(q.answer).length); }
  });

  const res = Object.fromEntries(STEPS.map((s) => [s.key, runPipeline(s.cfg)]));
  const ok = (r: number | null, k = 3) => r !== null && r <= k;

  it("step 1 (64-word chunks, 16 overlap, hybrid, k = 3): every answer fits a chunk and hybrid recall@3 is 1", () => {
    const r = res.fixed;
    expect(r.perQ.every((p) => p.fits)).toBe(true);
    expect(r.recall).toBe(1);
    expect(avgPrompt(r)).toBeLessThanOrEqual(TOY_BUDGET);
  });

  it("step 2 (20-word chunks): long answers never fit one chunk, recall falls well below step 1", () => {
    const r = res.small;
    const longOnes = r.perQ.filter((p) => p.goldLen > 20);
    expect(longOnes.length).toBeGreaterThan(0);
    expect(longOnes.every((p) => !p.fits)).toBe(true);
    expect(r.recall).toBeLessThan(res.fixed.recall);
    expect(r.perQ.find((p) => p.q.id === STEPS[1].q)!.fits).toBe(false);
  });

  it("step 3 (160-word chunks): the prompt grows past the toy budget and the answer share of the context falls", () => {
    const r = res.large;
    expect(avgPrompt(r)).toBeGreaterThan(TOY_BUDGET);
    expect(avgPrompt(r)).toBeGreaterThan(avgPrompt(res.fixed));
    expect(answerShare(r)).toBeLessThan(answerShare(res.fixed));
    expect(r.recall).toBeLessThanOrEqual(res.fixed.recall);
  });

  it("step 4: BM25 finds the exact error code in the top 3; the toy dense retriever does not", () => {
    const rk = ranksFor(res.code, "q1");
    expect(ok(rk.bm25)).toBe(true);
    expect(ok(rk.dense)).toBe(false);
  });

  it("step 5: dense finds the paraphrased question in the top 3; BM25 does not", () => {
    const rk = ranksFor(res.para, "q2");
    expect(ok(rk.dense)).toBe(true);
    expect(ok(rk.bm25)).toBe(false);
  });

  it("step 5 caption: the q2 answer chunk shares no term with the question (BM25 score 0); dense also misses a non-code question", () => {
    const r = res.para, p = r.perQ.find((x) => x.q.id === "q2")!;
    const rel = r.chunks.filter((c) => holdsAnswer(c, p.q.page, p.gold));
    for (const c of rel) expect(terms(p.q.text).filter((t) => c.terms.includes(t))).toEqual([]);
    const missed = r.perQ.filter((x) => !x.hit).map((x) => x.q.kind);
    expect(missed).toContain("code");
    expect(missed.some((k) => k !== "code")).toBe(true);
  });

  it("step 2 caption: the SSO answer reaches the top 3 only in pieces, and most questions miss", () => {
    const r = res.small, p = r.perQ.find((x) => x.q.id === "q4")!;
    expect(p.hit).toBe(false);
    expect(p.top.some((i) => goldOverlap(r.chunks[i], p.q.page, p.gold) > 0)).toBe(true);
    expect(r.recall).toBeLessThan(0.5);
  });

  it("step 6: hybrid (RRF) gets both, and its recall@3 is at least that of either retriever alone", () => {
    const r = res.hybrid;
    expect(ok(ranksFor(r, "q1").hybrid)).toBe(true);
    expect(ok(ranksFor(r, "q2").hybrid)).toBe(true);
    expect(recallFor(r, "hybrid", 3)).toBeGreaterThanOrEqual(Math.max(recallFor(r, "bm25", 3), recallFor(r, "dense", 3)));
    expect(recallFor(r, "hybrid", 3)).toBeGreaterThan(recallFor(r, "bm25", 3));
    expect(recallFor(r, "hybrid", 3)).toBeGreaterThan(recallFor(r, "dense", 3));
  });

  it("recall and MRR in a run agree with the metric functions", () => {
    const r = runPipeline(LAB_DEFAULT);
    for (const p of r.perQ) {
      const rel = new Set(r.chunks.filter((c) => holdsAnswer(c, p.q.page, p.gold)).map((c) => c.i));
      expect(p.hit).toBe(recallAtK(p.top, rel, LAB_DEFAULT.k) > 0);
      expect(p.rr).toBe(reciprocalRank(p.top, rel));
    }
  });
});

describe("cost calculator", () => {
  it("defaults = the RAG case: 4,300 input tokens, $0.0058 per question, $8,700 a month", () => {
    const r = ragCost(COST_DEFAULT);
    expect(r.input).toBe(4300);
    expect(r.total).toBe(4600);
    expect(r.fits).toBe(true);
    close(r.inCost, 0.0043);
    close(r.outCost, 0.0015);
    close(r.perQuery, 0.0058);
    close(r.perMonth, 8700);
  });

  it("k = 3 vs k = 10 from the page: $4,950 vs $10,200 a month", () => {
    close(ragCost({ ...COST_DEFAULT, k: 3 }).perMonth, 4950);
    close(ragCost({ ...COST_DEFAULT, k: 10 }).perMonth, 10200);
  });

  it("a 250-token system prompt is below the minimum cacheable length: caching changes nothing", () => {
    const off = ragCost(COST_DEFAULT), on = ragCost({ ...COST_DEFAULT, caching: true });
    expect(on.cached).toBe(false);
    close(on.perMonth, off.perMonth);
  });

  it("a 3,000-token system prompt at a 90% hit rate (read 0.1×, write 1.25×) saves about $3,500 a month (28%)", () => {
    const c = { ...COST_DEFAULT, system: 3000 };
    const off = ragCost(c), on = ragCost({ ...c, caching: true });
    expect(on.cached).toBe(true);
    close(off.perMonth, 12825); // 7,050 input tokens: $0.00705 + $0.0015 per question
    // prefix multiplier 0.9 · 0.1 + 0.1 · 1.25 = 0.215 → saves 3,000 · 0.785 tokens' price per question
    close(off.perMonth - on.perMonth, 3000 * 0.785 * 1e-6 * 50000 * 30);
    close(off.perMonth - on.perMonth, 3532.5);
    close((off.perMonth - on.perMonth) / off.perMonth, 0.27544, 1e-4);
    close(on.noCachePerQuery, off.perQuery);
  });

  it("the minimum applies to the whole prefix: system + history", () => {
    expect(ragCost({ ...COST_DEFAULT, caching: true, system: 250, history: 774 }).cached).toBe(true); // 1,024
    expect(ragCost({ ...COST_DEFAULT, caching: true, system: 250, history: 773 }).cached).toBe(false);
  });

  it("history is part of the cacheable prefix; overflow is flagged", () => {
    const r = ragCost({ ...COST_DEFAULT, history: 3000, caching: true, hitRate: 1, readMult: 0.1 });
    close(r.inCost, ((3250 * 0.1 + 4050) * 1) / 1e6);
    expect(ragCost({ ...COST_DEFAULT, window: 4000 }).fits).toBe(false);
  });
});
