import { describe, expect, it } from "vitest";
import {
  LAB, buildHnsw, dot, exactTopK, findBorderQuery, ivfBuild, ivfCost, ivfSearch, kmeans, l2sq, layerSizes, make2D, makeHD,
  memory, nearest, normalize, nprobeForFullRecall, polygonArea, pqAdc, pqDecode, pqEncode, pqTable, recallAtK, rng, runLabSync,
  score, searchHnsw, trainPQ, voronoiCells, findGreedyMiss, hnswAverages, labSlices, runLab, type Vec,
} from "./logic";

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b)));
const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;

/** Brute-force reference written differently from exactTopK: repeated arg-max with an explicit tie rule. */
function refTopK(X: Vec[], q: Vec, k: number, metric: "l2" | "ip" | "cos"): number[] {
  const used = new Set<number>(), out: number[] = [];
  for (let t = 0; t < k; t++) {
    let best = -1, bs = -Infinity;
    for (let i = 0; i < X.length; i++) {
      if (used.has(i)) continue;
      const s = score(q, X[i], metric);
      if (s > bs) { bs = s; best = i; }
    }
    used.add(best); out.push(best);
  }
  return out;
}

describe("similarity and exact search", () => {
  it("for unit vectors ‖a − b‖² = 2 − 2 cos(a, b)", () => {
    const r = rng(1);
    for (let t = 0; t < 20; t++) {
      const a = normalize(Array.from({ length: 16 }, () => r() - 0.5)), b = normalize(Array.from({ length: 16 }, () => r() - 0.5));
      close(l2sq(a, b), 2 - 2 * dot(a, b), 1e-12);
    }
  });

  it("hand example: q = (0, 0), points (3, 4) (1, 0) (0, 2) (−1, −1) → L2 order 1, 3, 2, 0", () => {
    const X = [[3, 4], [1, 0], [0, 2], [-1, -1]];
    expect(exactTopK(X, [0, 0], 4, "l2")).toEqual([1, 3, 2, 0]);
  });

  it("inner product prefers long vectors: q = (1, 0), x0 = (0.9, 0) wins L2, x1 = (3, 3) wins IP", () => {
    const X = [[0.9, 0], [3, 3]];
    expect(exactTopK(X, [1, 0], 1, "l2")).toEqual([0]);
    expect(exactTopK(X, [1, 0], 1, "ip")).toEqual([1]);
    expect(exactTopK(X, [1, 0], 1, "cos")).toEqual([0]);
  });

  it("ties go to the lower index", () => {
    const X = [[1, 0], [0, 1], [-1, 0], [0, -1]];
    expect(exactTopK(X, [0, 0], 2, "l2")).toEqual([0, 1]);
  });

  it("matches a brute-force reference for all three metrics on random data", () => {
    const r = rng(3);
    const X = Array.from({ length: 300 }, () => Array.from({ length: 8 }, () => r() * 2 - 1));
    for (let t = 0; t < 10; t++) {
      const q = Array.from({ length: 8 }, () => r() * 2 - 1);
      for (const m of ["l2", "ip", "cos"] as const) expect(exactTopK(X, q, 7, m)).toEqual(refTopK(X, q, 7, m));
    }
  });

  it("on normalised data L2, IP and cosine give the same ranking", () => {
    const r = rng(4);
    const X = Array.from({ length: 200 }, () => normalize(Array.from({ length: 12 }, () => r() - 0.5)));
    const q = normalize(Array.from({ length: 12 }, () => r() - 0.5));
    const a = exactTopK(X, q, 20, "l2");
    expect(exactTopK(X, q, 20, "ip")).toEqual(a);
    expect(exactTopK(X, q, 20, "cos")).toEqual(a);
  });
});

describe("recall@k", () => {
  it("definition cases", () => {
    expect(recallAtK([1, 2, 3], [1, 2, 3])).toBe(1);
    expect(recallAtK([3, 2, 1], [1, 2, 3])).toBe(1); // order does not matter
    expect(recallAtK([1, 9, 8, 2], [1, 2, 3, 4])).toBe(0.5);
    expect(recallAtK([7, 8], [1, 2])).toBe(0);
    expect(recallAtK([1], [1, 2, 3, 4])).toBe(0.25); // fewer results count as misses
    expect(recallAtK([5, 1, 2, 3], [1, 2, 3])).toBeCloseTo(2 / 3, 12); // only the first k results count
  });
});

describe("IVF", () => {
  const { X, Q } = makeHD(600, 20, 8, 6, 11);
  const C = kmeans(X, 16, 10, 5);
  const lists = ivfBuild(X, C);

  it("every vector sits in exactly one list, the one of its nearest centroid", () => {
    expect(lists.flat().sort((a, b) => a - b)).toEqual(X.map((_, i) => i));
    lists.forEach((l, c) => l.forEach((i) => expect(nearest(C, X[i])).toBe(c)));
  });

  it("nprobe = nlist gives exactly the exact top-k, with nlist + n distance computations", () => {
    for (const q of Q) {
      const r = ivfSearch(X, C, lists, q, 10, C.length);
      expect(r.ids).toEqual(exactTopK(X, q, 10, "l2"));
      expect(r.ndist).toBe(C.length + X.length);
    }
  });

  it("recall rises with nprobe on average", () => {
    const rec = (p: number) => mean(Q.map((q) => recallAtK(ivfSearch(X, C, lists, q, 10, p).ids, exactTopK(X, q, 10, "l2"))));
    expect(rec(1)).toBeLessThan(rec(4));
    expect(rec(4)).toBeLessThanOrEqual(rec(16));
    expect(rec(16)).toBe(1);
  });

  it("hand example: a true neighbour across the border is missed with nprobe = 1", () => {
    const X2 = [[0.9, 0], [1.2, 0], [-1, 0], [3, 0]];
    const C2 = [[-1, 0], [2, 0]]; // border at x = 0.5
    const L2 = ivfBuild(X2, C2);
    expect(L2).toEqual([[2], [0, 1, 3]]); // 0.9 is closer to 2 than to −1, so x0 sits in cell 1
    const q = [0.4, 0]; // q is in cell 0; its true nearest neighbour x0 (distance 0.5) is across the border
    expect(exactTopK(X2, q, 1, "l2")).toEqual([0]);
    expect(ivfSearch(X2, C2, L2, q, 1, 1).ids).toEqual([2]); // only cell 0 is scanned
    expect(ivfSearch(X2, C2, L2, q, 1, 2).ids).toEqual([0]);
  });

  it("cost formula: n = 1M, nlist = 4,096, nprobe = 16 → 4,096 + 3,906.25 ≈ 8,002 distances", () => {
    close(ivfCost(1_000_000, 4096, 16), 4096 + 3906.25);
  });
});

describe("Voronoi cells for the IVF drawing", () => {
  it("cells tile the box and each centroid lies in its own cell", () => {
    const C = kmeans(make2D(300, 2), 9, 8, 3);
    const cells = voronoiCells(C, 1.5, 1);
    close(cells.reduce((s, p) => s + polygonArea(p), 0), 1.5, 1e-9);
    cells.forEach((poly, i) => {
      const cx = mean(poly.map((p) => p[0])), cy = mean(poly.map((p) => p[1]));
      expect(nearest(C, [cx, cy])).toBe(i); // the vertex mean of a convex cell is inside it
    });
  });
});

describe("the 2D explorer data", () => {
  const X = make2D(400, 21);
  it("findBorderQuery returns a query whose true nearest neighbour is in another cell", () => {
    const C = kmeans(X, 8, 10, 4);
    const lists = ivfBuild(X, C);
    const q = findBorderQuery(X, C, 5)!;
    expect(q).not.toBeNull();
    const ex = exactTopK(X, q, 5, "l2");
    const r = ivfSearch(X, C, lists, q, 5, 1);
    expect(r.ids).not.toContain(ex[0]);
    expect(recallAtK(r.ids, ex)).toBeLessThan(1);
    expect(nprobeForFullRecall(X, C, lists, q, 5)).toBeGreaterThan(1);
  });
});

describe("the guided tour: facts the fixed caption wording relies on (same setup as AnnExplorer.tsx)", () => {
  const X = make2D(400, 21, 1.5);
  const C = kmeans(X, 8, 10, 4 + 8);
  const lists = ivfBuild(X, C);
  const q = findBorderQuery(X, C, 5, 1.5)!;
  const ex = exactTopK(X, q, 5, "l2");
  const r1 = ivfSearch(X, C, lists, q, 5, 1);
  it("border step: most true neighbours lie outside the one scanned cell; probe step needs exactly the next cell", () => {
    const outside = ex.filter((i) => nearest(C, X[i]) !== r1.probed[0]).length;
    expect(outside).toBeGreaterThan(5 / 2); // caption: "Most of its true nearest neighbours lie just across the border"
    expect(nprobeForFullRecall(X, C, lists, q, 5)).toBe(2); // caption: "IVF also scans the next closest cell"
  });
  it("layer-0 step: recall@5 = 1 with far fewer than 400 distance computations", () => {
    const h = buildHnsw(X, { M: 5, efC: 40, seed: 3 });
    const t = searchHnsw(h, [0.5, 0.62], 5, 8);
    expect(recallAtK(t.ids, exactTopK(X, [0.5, 0.62], 5, "l2"))).toBe(1);
    expect(t.ndist).toBeLessThan(100);
  });
});

describe("HNSW on the 2D explorer data", () => {
  const X = make2D(400, 21);
  const h = buildHnsw(X, { M: 5, efC: 40, seed: 3 });
  it("pure greedy search (ef = 1) can miss the nearest neighbour; ef = 16 does better on average", () => {
    const q = findGreedyMiss(h)!;
    expect(q).not.toBeNull();
    expect(searchHnsw(h, q, 1, 1).ids[0]).not.toBe(exactTopK(X, q, 1, "l2")[0]);
    expect(hnswAverages(h, 1, 1).recall).toBeLessThan(hnswAverages(h, 1, 16).recall);
  });
});

describe("HNSW", () => {
  const { X, Q } = makeHD(1500, 40, 16, 12, 9);
  const h = buildHnsw(X, { M: 8, efC: 64, seed: 1 });
  const rec = (ef: number) => mean(Q.map((q) => recallAtK(searchHnsw(h, q, 10, ef).ids, exactTopK(X, q, 10, "l2"))));

  it("layer 0 holds every node; links respect Mmax0 = 2M and Mmax = M", () => {
    expect(layerSizes(h)[0]).toBe(X.length);
    h.links.forEach((ls) => ls.forEach((l, layer) => expect(l.length).toBeLessThanOrEqual(layer === 0 ? 16 : 8)));
  });

  it("about 1/M of the nodes reach layer 1 (level = ⌊−ln U / ln M⌋)", () => {
    const frac = layerSizes(h)[1] / X.length;
    expect(frac).toBeGreaterThan(0.08);
    expect(frac).toBeLessThan(0.18);
  });

  it("recall is high at large ef and rises with ef on average", () => {
    expect(rec(200)).toBeGreaterThanOrEqual(0.97);
    expect(rec(10)).toBeLessThan(rec(64));
    expect(rec(64)).toBeLessThanOrEqual(rec(200) + 1e-9);
  });

  it("the search uses far fewer distance computations than exact search", () => {
    const nd = mean(Q.map((q) => searchHnsw(h, q, 10, 32).ndist));
    expect(nd).toBeLessThan(X.length / 3);
  });

  it("the trace starts at the entry point on the top layer and ends on layer 0", () => {
    const t = searchHnsw(h, Q[0], 10, 32);
    expect(t.phases[0].layer).toBe(h.maxLevel);
    expect(t.phases[0].path[0]).toBe(h.entry);
    expect(t.phases[t.phases.length - 1].layer).toBe(0);
  });
});

describe("product quantization", () => {
  const { X, Q } = makeHD(800, 5, 16, 8, 13);
  const cb = trainPQ(X, 4, 32, 6, 2);

  it("codes have m entries below ksub", () => {
    const c = pqEncode(X[0], cb);
    expect(c.length).toBe(4);
    c.forEach((v) => { expect(v).toBeGreaterThanOrEqual(0); expect(v).toBeLessThan(32); });
  });

  it("ADC distance equals the exact distance from the query to the decoded vector", () => {
    for (const q of Q) {
      const T = pqTable(q, cb);
      for (const x of X.slice(0, 50)) {
        const code = pqEncode(x, cb);
        close(pqAdc(T, code), l2sq(q, pqDecode(code, cb)), 1e-9);
      }
    }
  });

  it("hand example: m = 2, two centroids per sub-space", () => {
    const cb2 = [[[0, 0], [10, 0]], [[0, 1], [5, 5]]];
    const code = pqEncode([9, 1, 4, 4], cb2);
    expect(code).toEqual([1, 1]);
    const T = pqTable([0, 0, 0, 0], cb2);
    expect(pqAdc(T, code)).toBe(100 + 50); // ‖(10, 0)‖² + ‖(5, 5)‖²
  });

  it("PQ distances are approximate: they differ from the true distances", () => {
    const T = pqTable(Q[0], cb);
    const diff = X.slice(0, 50).map((x) => Math.abs(pqAdc(T, pqEncode(x, cb)) - l2sq(Q[0], x)));
    expect(Math.max(...diff)).toBeGreaterThan(1e-3);
  });
});

describe("memory planner (hand-computed, decimal GB)", () => {
  const base = { n: 100e6, d: 768, M: 32, m: 96 };
  const gb = (c: Parameters<typeof memory>[0]) => memory(c).total / 1e9;
  it("100M × 768: fp32 307.2 GB, fp16 153.6 GB, int8 76.8 GB, binary 9.6 GB", () => {
    close(gb({ ...base, kind: "flat", store: "fp32" }), 307.2);
    close(gb({ ...base, kind: "flat", store: "fp16" }), 153.6);
    close(gb({ ...base, kind: "flat", store: "int8" }), 76.8);
    close(gb({ ...base, kind: "flat", store: "binary" }), 9.6);
  });
  it("IVF-PQ: m = 96 → 96 + 8 = 104 B → 10.4 GB; m = 64 → 72 B → 7.2 GB", () => {
    close(gb({ ...base, kind: "ivfpq", store: "fp32" }), 10.4);
    close(gb({ ...base, m: 64, kind: "ivfpq", store: "fp32" }), 7.2);
  });
  it("HNSW M = 32 on fp32: 3,072 + 256 = 3,328 B per vector → 332.8 GB; on int8 768 + 256 → 102.4 GB", () => {
    expect(memory({ ...base, kind: "hnsw", store: "fp32" }).perVector).toBe(3328);
    close(gb({ ...base, kind: "hnsw", store: "fp32" }), 332.8);
    close(gb({ ...base, kind: "hnsw", store: "int8" }), 102.4);
  });
  it("1M × 768 fp32 = 3.072 GB; 1B × 768 fp32 = 3,072 GB", () => {
    close(memory({ ...base, n: 1e6, kind: "flat", store: "fp32" }).total / 1e9, 3.072);
    close(memory({ ...base, n: 1e9, kind: "flat", store: "fp32" }).total / 1e9, 3072);
  });
});

describe("the recall-vs-cost experiment", () => {
  const res = runLabSync();
  it("exact cost is n·d", () => expect(res.exactOps).toBe(LAB.n * LAB.d));
  it("labSlices matches the number of slices the generator yields", () => {
    const g = runLab();
    let n = 0;
    while (!g.next().done) n++;
    expect(n).toBe(labSlices());
  });
  it("IVF reaches recall 1 at nprobe = nlist, and recall never falls as nprobe grows", () => {
    expect(res.ivf[res.ivf.length - 1].recall).toBe(1);
    for (let i = 1; i < res.ivf.length; i++) expect(res.ivf[i].recall).toBeGreaterThanOrEqual(res.ivf[i - 1].recall);
  });
  it("HNSW: high recall at large ef, cheaper than exact", () => {
    const last = res.hnsw[res.hnsw.length - 1];
    expect(last.recall).toBeGreaterThanOrEqual(0.97);
    expect(res.hnsw[0].recall).toBeLessThan(last.recall);
    expect(res.hnsw[3].ops).toBeLessThan(res.exactOps);
  });
  it("PQ: more sub-quantizers → higher recall; rescoring the top 100 helps", () => {
    for (let i = 1; i < res.pq.length; i++) expect(res.pq[i].recall).toBeGreaterThan(res.pq[i - 1].recall);
    res.pq.forEach((p, i) => expect(res.pqRerank[i].recall).toBeGreaterThan(p.recall));
  });
});
