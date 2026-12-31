// Pure maths for the vector-search visualisations. No React, no strings: unit-tested in logic.test.ts.
//
// Sources for the algorithms:
// - IVF and PQ: Jégou, Douze, Schmid, "Product quantization for nearest neighbor search", IEEE TPAMI 33(1), 2011
//   (inria-00514462). k-means coarse quantizer, inverted lists, multiple assignment of the query (nprobe), sub-vector
//   k-means with k* = 256 centroids, asymmetric distance computation (ADC) with a per-query look-up table.
// - HNSW: Malkov & Yashunin, arXiv 1603.09320 (Alg. 1, 2, 4, 5). Level l = ⌊−ln(U)·mL⌋ with mL = 1/ln(M),
//   Mmax = M on upper layers, Mmax0 = 2·M on layer 0, greedy search with ef = 1 on upper layers, beam of size ef on layer 0,
//   neighbour-selection heuristic (Alg. 4, without the optional candidate extension and kept-pruned connections).
// - Memory: FAISS wiki "Faiss indexes" (IVF entries store an 8-byte id; IndexIVFPQ = ceil(M·nbits/8) + 8 bytes)
//   and "Guidelines to choose an index" (HNSW ≈ d·4 + M·2·4 bytes per vector).

// ---------------- seeded random numbers ----------------

/** mulberry32: a small seeded PRNG, so the toy data are the same on every load. */
export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal sample (Box–Muller). */
export function gauss(r: () => number) {
  const u = Math.max(1e-12, r()), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export type Vec = number[];
export type Metric = "l2" | "ip" | "cos";

// ---------------- distances ----------------

export function dot(a: Vec, b: Vec): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** Squared Euclidean distance. */
export function l2sq(a: Vec, b: Vec): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) { const t = a[i] - b[i]; s += t * t; }
  return s;
}

export function normalize(a: Vec): Vec {
  const n = Math.sqrt(dot(a, a));
  return n > 0 ? a.map((v) => v / n) : a.slice();
}

/** Similarity where higher is better: −‖a−b‖² for l2, a·b for ip, cos(a, b) for cos. */
export function score(q: Vec, x: Vec, metric: Metric): number {
  if (metric === "l2") return -l2sq(q, x);
  if (metric === "ip") return dot(q, x);
  const nq = Math.sqrt(dot(q, q)), nx = Math.sqrt(dot(x, x));
  return dot(q, x) / (nq * nx || 1);
}

/** Sort candidate ids by distance ascending; ties go to the lower id (the rule used everywhere on the page). */
function sortByDist(ids: number[], dist: number[]): number[] {
  return ids.map((id, i) => [dist[i], id] as const).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((p) => p[1]);
}

// ---------------- exact search and recall ----------------

/** Exact top-k: compare q with every vector. Indices best-first; ties go to the lower index. */
export function exactTopK(X: Vec[], q: Vec, k: number, metric: Metric = "l2"): number[] {
  const ids = X.map((_, i) => i);
  const d = X.map((x) => -score(q, x, metric));
  return sortByDist(ids, d).slice(0, k);
}

/** recall@k = |approx ∩ exact| / k, with k = exact.length. Order does not matter; a shorter approx list counts as misses. */
export function recallAtK(approx: number[], exact: number[]): number {
  if (exact.length === 0) return 1;
  const s = new Set(approx.slice(0, exact.length));
  let hit = 0;
  for (const e of exact) if (s.has(e)) hit++;
  return hit / exact.length;
}

// ---------------- k-means ----------------

/** Run a generator to the end and return its value. */
export function finish<T>(g: Generator<string, T, void>): T {
  for (;;) { const s = g.next(); if (s.done) return s.value; }
}

/** Seeded k-means (k-means++ init, Lloyd iterations, L2). An empty cluster keeps its old centroid. */
export function kmeans(X: Vec[], k: number, iters: number, seed: number): Vec[] {
  return finish(kmeansGen(X, k, iters, seed));
}

/** k-means as a generator: yields after the init and after every iteration, so the UI can run it in slices. */
export function* kmeansGen(X: Vec[], k: number, iters: number, seed: number): Generator<string, Vec[], void> {
  const r = rng(seed);
  const n = X.length;
  const C: Vec[] = [X[Math.floor(r() * n)].slice()];
  const dmin = X.map((x) => l2sq(x, C[0]));
  while (C.length < k) {
    const tot = dmin.reduce((a, b) => a + b, 0);
    let u = r() * tot, pick = n - 1;
    for (let i = 0; i < n; i++) { u -= dmin[i]; if (u <= 0) { pick = i; break; } }
    C.push(X[pick].slice());
    for (let i = 0; i < n; i++) dmin[i] = Math.min(dmin[i], l2sq(X[i], C[C.length - 1]));
  }
  yield "kmeans-init";
  const d = X[0].length;
  for (let it = 0; it < iters; it++) {
    const sum = C.map(() => new Array(d).fill(0)), cnt = new Array(k).fill(0);
    for (const x of X) {
      const a = nearest(C, x);
      cnt[a]++;
      for (let j = 0; j < d; j++) sum[a][j] += x[j];
    }
    for (let c = 0; c < k; c++) if (cnt[c] > 0) C[c] = sum[c].map((v) => v / cnt[c]);
    yield "kmeans-iter";
  }
  return C;
}

/** Index of the nearest centroid (L2); ties go to the lower index. */
export function nearest(C: Vec[], x: Vec): number {
  let best = 0, bd = Infinity;
  for (let c = 0; c < C.length; c++) { const v = l2sq(C[c], x); if (v < bd) { bd = v; best = c; } }
  return best;
}

// ---------------- IVF (inverted file) ----------------

/** Inverted lists: lists[c] = ids of the vectors whose nearest centroid is c (ascending). */
export function ivfBuild(X: Vec[], C: Vec[]): number[][] {
  const lists: number[][] = C.map(() => []);
  X.forEach((x, i) => lists[nearest(C, x)].push(i));
  return lists;
}

export interface IvfResult { ids: number[]; probed: number[]; ndist: number; scanned: number }

/** IVF search (L2): rank centroids, scan the nprobe closest lists exactly. ndist = nlist centroid distances + scanned vectors. */
export function ivfSearch(X: Vec[], C: Vec[], lists: number[][], q: Vec, k: number, nprobe: number): IvfResult {
  const cIds = C.map((_, i) => i);
  const probed = sortByDist(cIds, C.map((c) => l2sq(c, q))).slice(0, Math.min(nprobe, C.length));
  const cand: number[] = [];
  for (const c of probed) for (const id of lists[c]) cand.push(id);
  const ids = sortByDist(cand, cand.map((id) => l2sq(X[id], q))).slice(0, k);
  return { ids, probed, ndist: C.length + cand.length, scanned: cand.length };
}

/** Distance computations per query for IVF with balanced lists: nlist + (nprobe / nlist)·n. */
export function ivfCost(n: number, nlist: number, nprobe: number): number {
  return nlist + (nprobe / nlist) * n;
}

// ---------------- Voronoi cells (2D, for drawing IVF cells) ----------------

type P2 = [number, number];

/** Clip a convex polygon to the half-plane a·p ≤ b (Sutherland–Hodgman). */
function clipHalf(poly: P2[], ax: number, ay: number, b: number): P2[] {
  const out: P2[] = [];
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i], q = poly[(i + 1) % poly.length];
    const fp = ax * p[0] + ay * p[1] - b, fq = ax * q[0] + ay * q[1] - b;
    if (fp <= 0) out.push(p);
    if ((fp < 0 && fq > 0) || (fp > 0 && fq < 0)) {
      const t = fp / (fp - fq);
      out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
    }
  }
  return out;
}

/** Voronoi cell of every centroid inside the box [0, w] × [0, h]: the points closer to it than to any other centroid. */
export function voronoiCells(C: Vec[], w: number, h: number): P2[][] {
  return C.map((ci, i) => {
    let poly: P2[] = [[0, 0], [w, 0], [w, h], [0, h]];
    C.forEach((cj, j) => {
      if (j === i || poly.length === 0) return;
      // |p − ci|² ≤ |p − cj|²  ⇔  2 p·(cj − ci) ≤ |cj|² − |ci|²
      poly = clipHalf(poly, 2 * (cj[0] - ci[0]), 2 * (cj[1] - ci[1]), dot(cj, cj) - dot(ci, ci));
    });
    return poly;
  });
}

export function polygonArea(poly: P2[]): number {
  let s = 0;
  for (let i = 0; i < poly.length; i++) { const p = poly[i], q = poly[(i + 1) % poly.length]; s += p[0] * q[1] - q[0] * p[1]; }
  return Math.abs(s) / 2;
}

// ---------------- HNSW ----------------

/** Binary heap ordered by key (min-heap; push −key for a max-heap). */
class Heap {
  k: number[] = []; v: number[] = [];
  get size() { return this.k.length; }
  push(key: number, val: number) {
    const k = this.k, v = this.v;
    let i = k.length; k.push(key); v.push(val);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (k[p] < k[i] || (k[p] === k[i] && v[p] <= v[i])) break;
      [k[p], k[i]] = [k[i], k[p]]; [v[p], v[i]] = [v[i], v[p]]; i = p;
    }
  }
  peekKey() { return this.k[0]; }
  peekVal() { return this.v[0]; }
  pop(): [number, number] {
    const k = this.k, v = this.v, top: [number, number] = [k[0], v[0]];
    const lk = k.pop()!, lv = v.pop()!;
    if (k.length) {
      k[0] = lk; v[0] = lv;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        const less = (a: number, b: number) => k[a] < k[b] || (k[a] === k[b] && v[a] < v[b]);
        if (l < k.length && less(l, m)) m = l;
        if (r < k.length && less(r, m)) m = r;
        if (m === i) break;
        [k[m], k[i]] = [k[i], k[m]]; [v[m], v[i]] = [v[i], v[m]]; i = m;
      }
    }
    return top;
  }
}

export interface Hnsw {
  X: Vec[];
  M: number;
  Mmax0: number;
  efC: number;
  mL: number;
  level: number[];
  /** links[node][layer] = neighbour ids (only for layers ≤ level[node]) */
  links: number[][][];
  entry: number;
  maxLevel: number;
}

interface LayerSearch { ids: number[]; ndist: number; expanded: number[]; evaluated: number[] }

/** SEARCH-LAYER (Alg. 2): beam search of width ef on one layer, starting from the entry points. L2. */
function searchLayer(h: Hnsw, q: Vec, eps: number[], ef: number, lc: number): LayerSearch {
  const seen = new Set<number>(eps);
  const cand = new Heap(), W = new Heap(); // cand: min-heap by dist; W: max-heap (key −dist)
  let ndist = 0;
  const evaluated: number[] = [], expanded: number[] = [];
  for (const e of eps) { const d = l2sq(h.X[e], q); ndist++; evaluated.push(e); cand.push(d, e); W.push(-d, -e); }
  while (cand.size) {
    const [dc, c] = cand.pop();
    if (dc > -W.peekKey()) break;
    expanded.push(c);
    for (const e of h.links[c][lc] ?? []) {
      if (seen.has(e)) continue;
      seen.add(e);
      const de = l2sq(h.X[e], q); ndist++; evaluated.push(e);
      if (W.size < ef || de < -W.peekKey()) {
        cand.push(de, e); W.push(-de, -e);
        if (W.size > ef) W.pop();
      }
    }
  }
  const out: [number, number][] = [];
  while (W.size) { const [k, v] = W.pop(); out.push([-k, -v]); }
  out.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return { ids: out.map((p) => p[1]), ndist, expanded, evaluated };
}

/** SELECT-NEIGHBORS-HEURISTIC (Alg. 4, simple form): keep e only if it is closer to q than to every neighbour kept so far. */
function selectHeuristic(X: Vec[], q: Vec, cands: number[], M: number): number[] {
  const sorted = sortByDist(cands, cands.map((c) => l2sq(X[c], q)));
  const R: number[] = [];
  for (const e of sorted) {
    if (R.length >= M) break;
    const de = l2sq(X[e], q);
    if (R.every((r) => de < l2sq(X[e], X[r]))) R.push(e);
  }
  return R;
}

/** Build an HNSW index by inserting the points one by one (Alg. 1). Seeded levels, so the graph is the same on every load. */
export function buildHnsw(X: Vec[], opts: { M: number; efC: number; seed: number }): Hnsw {
  return finish(buildHnswGen(X, opts));
}

/** The same build as a generator: yields every 50 insertions. */
export function* buildHnswGen(X: Vec[], opts: { M: number; efC: number; seed: number }): Generator<string, Hnsw, void> {
  const { M, efC, seed } = opts;
  const r = rng(seed);
  const mL = 1 / Math.log(M);
  const h: Hnsw = { X, M, Mmax0: 2 * M, efC, mL, level: [], links: [], entry: 0, maxLevel: -1 };
  for (let i = 0; i < X.length; i++) {
    const l = Math.floor(-Math.log(Math.max(1e-12, r())) * mL);
    h.level.push(l);
    h.links.push(Array.from({ length: l + 1 }, () => []));
    if (h.maxLevel < 0) { h.entry = i; h.maxLevel = l; continue; }
    let ep = [h.entry];
    for (let lc = h.maxLevel; lc > l; lc--) ep = [searchLayer(h, X[i], ep, 1, lc).ids[0]];
    for (let lc = Math.min(h.maxLevel, l); lc >= 0; lc--) {
      const W = searchLayer(h, X[i], ep, efC, lc).ids;
      const nb = selectHeuristic(X, X[i], W, M);
      h.links[i][lc] = nb.slice();
      const mmax = lc === 0 ? h.Mmax0 : M;
      for (const e of nb) {
        const le = h.links[e][lc];
        le.push(i);
        if (le.length > mmax) h.links[e][lc] = selectHeuristic(X, X[e], le, mmax);
      }
      ep = W;
    }
    if (l > h.maxLevel) { h.maxLevel = l; h.entry = i; }
    if (i % 50 === 49) yield "hnsw-insert";
  }
  return h;
}

export interface HnswTrace {
  ids: number[];
  ndist: number;
  /** one phase per layer, top layer first: the nodes the search moved through and all nodes it computed a distance to */
  phases: { layer: number; path: number[]; evaluated: number[] }[];
}

/** K-NN-SEARCH (Alg. 5): greedy (ef = 1) from the entry point down to layer 1, then a beam of width max(ef, k) on layer 0. */
export function searchHnsw(h: Hnsw, q: Vec, k: number, ef: number): HnswTrace {
  let ep = [h.entry];
  let ndist = 0;
  const phases: HnswTrace["phases"] = [];
  for (let lc = h.maxLevel; lc >= 1; lc--) {
    const s = searchLayer(h, q, ep, 1, lc);
    ndist += s.ndist;
    phases.push({ layer: lc, path: s.expanded, evaluated: s.evaluated });
    ep = [s.ids[0]];
  }
  const s0 = searchLayer(h, q, ep, Math.max(ef, k), 0);
  ndist += s0.ndist;
  phases.push({ layer: 0, path: s0.expanded, evaluated: s0.evaluated });
  return { ids: s0.ids.slice(0, k), ndist, phases };
}

/** Number of nodes on each layer (layer 0 first). */
export function layerSizes(h: Hnsw): number[] {
  const out = new Array(h.maxLevel + 1).fill(0);
  for (const l of h.level) for (let i = 0; i <= l; i++) out[i]++;
  return out;
}

// ---------------- product quantization ----------------

/** codebooks[j][c] = centroid c of sub-space j (length d/m). Trained with k-means per sub-space. */
export type Codebooks = Vec[][];

export function subvec(x: Vec, j: number, ds: number): Vec { return x.slice(j * ds, (j + 1) * ds); }

export function trainPQ(X: Vec[], m: number, ksub: number, iters: number, seed: number): Codebooks {
  return finish(trainPQGen(X, m, ksub, iters, seed));
}

export function* trainPQGen(X: Vec[], m: number, ksub: number, iters: number, seed: number): Generator<string, Codebooks, void> {
  const d = X[0].length;
  if (d % m !== 0) throw new Error("d must be divisible by m");
  const ds = d / m;
  const cb: Codebooks = [];
  for (let j = 0; j < m; j++) cb.push(yield* kmeansGen(X.map((x) => subvec(x, j, ds)), ksub, iters, seed + 101 * j));
  return cb;
}

/** Code of a vector: for each sub-vector, the index of its nearest sub-centroid (ties → lower index). One byte each when ksub ≤ 256. */
export function pqEncode(x: Vec, cb: Codebooks): number[] {
  const ds = cb[0][0].length;
  return cb.map((C, j) => nearest(C, subvec(x, j, ds)));
}

export function pqDecode(code: number[], cb: Codebooks): Vec {
  return code.flatMap((c, j) => cb[j][c]);
}

/** ADC look-up table for one query: T[j][c] = ‖q_j − c_{j,c}‖². Costs ksub·d multiply-adds. */
export function pqTable(q: Vec, cb: Codebooks): number[][] {
  const ds = cb[0][0].length;
  return cb.map((C, j) => { const qj = subvec(q, j, ds); return C.map((c) => l2sq(qj, c)); });
}

/** ADC distance: m table look-ups and adds. Equals ‖q − decode(code)‖² exactly. */
export function pqAdc(T: number[][], code: number[]): number {
  let s = 0;
  for (let j = 0; j < code.length; j++) s += T[j][code[j]];
  return s;
}

// ---------------- memory planner ----------------

export type Store = "fp32" | "fp16" | "int8" | "binary";
export const STORE_BYTES: Record<Store, (d: number) => number> = {
  fp32: (d) => 4 * d,
  fp16: (d) => 2 * d,
  int8: (d) => d,
  binary: (d) => Math.ceil(d / 8),
};

export type IndexKind = "flat" | "ivfpq" | "hnsw";
export interface MemCfg { n: number; d: number; kind: IndexKind; store: Store; m: number; M: number }
export interface MemOut { vecBytes: number; linkBytes: number; idBytes: number; perVector: number; total: number }

/**
 * Bytes per vector and in total (decimal GB = 1e9 bytes in the UI).
 * - flat: the vectors only (fp32 4d, fp16 2d, int8 d, binary d/8).
 * - ivfpq: m one-byte codes + an 8-byte id per entry (FAISS IndexIVFPQ: ceil(m·8/8) + 8). Coarse centroids are ignored.
 * - hnsw: the stored vectors + about 2·M links × 4 bytes on layer 0 (FAISS guideline d·4 + M·2·4 for fp32).
 */
export function memory(c: MemCfg): MemOut {
  let vecBytes = 0, linkBytes = 0, idBytes = 0;
  if (c.kind === "ivfpq") { vecBytes = c.m; idBytes = 8; }
  else vecBytes = STORE_BYTES[c.store](c.d);
  if (c.kind === "hnsw") linkBytes = 2 * c.M * 4;
  const perVector = vecBytes + linkBytes + idBytes;
  return { vecBytes, linkBytes, idBytes, perVector, total: perVector * c.n };
}

// ---------------- toy data ----------------

/** 2D clustered points in [0, A] × [0, 1] (A = aspect), plus a little uniform background. */
export function make2D(n: number, seed: number, aspect = 1.5): Vec[] {
  const r = rng(seed);
  const centres: [number, number, number][] = [
    [0.22, 0.3, 0.07], [0.5, 0.72, 0.09], [0.86, 0.32, 0.06], [1.2, 0.7, 0.08], [1.3, 0.25, 0.05], [0.62, 0.36, 0.05],
  ];
  const pts: Vec[] = [];
  while (pts.length < n) {
    let x: number, y: number;
    if (r() < 0.12) { x = r() * aspect; y = r(); }
    else {
      const c = centres[Math.floor(r() * centres.length)];
      x = c[0] + gauss(r) * c[2]; y = c[1] + gauss(r) * c[2];
    }
    if (x > 0.02 && x < aspect - 0.02 && y > 0.02 && y < 0.98) pts.push([x, y]);
  }
  return pts;
}

export const SPREAD: [number, number] = [0.9, 0.6];
/** Clustered vectors in d dimensions: `clusters` Gaussian blobs with random centres and spreads. Queries come from the same blobs. */
export function makeHD(n: number, nq: number, d: number, clusters: number, seed: number): { X: Vec[]; Q: Vec[] } {
  const r = rng(seed);
  const centres = Array.from({ length: clusters }, () => Array.from({ length: d }, () => gauss(r)));
  const spread = centres.map(() => SPREAD[0] + SPREAD[1] * r());
  const draw = () => {
    const c = Math.floor(r() * clusters);
    return centres[c].map((v) => v + gauss(r) * spread[c]);
  };
  return { X: Array.from({ length: n }, draw), Q: Array.from({ length: nq }, draw) };
}

// ---------------- the 2D explorer: a query just across a cell border ----------------

/**
 * Find a query position where IVF with nprobe = 1 misses the true nearest neighbour because it sits in the next cell.
 * Scans a grid and returns the miss closest to a dense area (smallest distance to the true neighbour), or null.
 */
export function findBorderQuery(X: Vec[], C: Vec[], k: number, aspect = 1.5, grid = 48): Vec | null {
  const lists = ivfBuild(X, C);
  let best: Vec | null = null, bestScore = Infinity;
  for (let gx = 1; gx < Math.round(grid * aspect); gx++) {
    for (let gy = 1; gy < grid; gy++) {
      const q = [gx / grid, gy / grid];
      const ex = exactTopK(X, q, k, "l2");
      const res = ivfSearch(X, C, lists, q, k, 1);
      if (res.ids.includes(ex[0])) continue; // the very nearest neighbour must be missed
      if (nearest(C, X[ex[0]]) === res.probed[0]) continue;
      const s = l2sq(X[ex[0]], q);
      if (s < bestScore) { bestScore = s; best = q; }
    }
  }
  return best;
}

/** Smallest nprobe that gives recall@k = 1 for this query. */
export function nprobeForFullRecall(X: Vec[], C: Vec[], lists: number[][], q: Vec, k: number): number {
  const ex = exactTopK(X, q, k, "l2");
  for (let p = 1; p <= C.length; p++) if (recallAtK(ivfSearch(X, C, lists, q, k, p).ids, ex) === 1) return p;
  return C.length;
}

/**
 * Find a query where HNSW with k = 1 and ef = 1 (pure greedy search) does not return the true nearest neighbour.
 * Scans a grid; returns the miss whose true neighbour is closest to the query (a dense area), or null.
 */
export function findGreedyMiss(h: Hnsw, aspect = 1.5, grid = 40): Vec | null {
  let best: Vec | null = null, bestScore = Infinity;
  for (let gx = 1; gx < Math.round(grid * aspect); gx++) {
    for (let gy = 1; gy < grid; gy++) {
      const q = [gx / grid, gy / grid];
      const ex = exactTopK(h.X, q, 1, "l2")[0];
      if (searchHnsw(h, q, 1, 1).ids[0] === ex) continue;
      const s = l2sq(h.X[ex], q);
      if (s < bestScore) { bestScore = s; best = q; }
    }
  }
  return best;
}

/** Mean recall@k and distance computations of HNSW over a fixed set of random queries in the box. */
export function hnswAverages(h: Hnsw, k: number, ef: number, nq = 200, seed = 5, aspect = 1.5): { recall: number; ndist: number } {
  const r = rng(seed);
  let rec = 0, nd = 0;
  for (let i = 0; i < nq; i++) {
    const q = [0.02 + r() * (aspect - 0.04), 0.02 + r() * 0.96];
    const s = searchHnsw(h, q, k, ef);
    rec += recallAtK(s.ids, exactTopK(h.X, q, k, "l2"));
    nd += s.ndist;
  }
  return { recall: rec / nq, ndist: nd / nq };
}

// ---------------- the recall-vs-cost experiment ----------------

export const LAB = { n: 4000, nq: 50, d: 32, clusters: 24, k: 10, nlist: 64, M: 16, efC: 100, ksub: 256, rerank: 100, seed: 7 } as const;
export const NPROBES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64];
export const EFS = [10, 12, 16, 24, 32, 48, 64, 96, 128, 200];
export const PQ_MS = [4, 8, 16];

export interface LabPoint { param: number; recall: number; ops: number; ndist?: number }
export interface LabResult {
  exactOps: number;
  ivf: LabPoint[];
  hnsw: LabPoint[];
  pq: LabPoint[];
  pqRerank: LabPoint[];
  hnswLinksPerNode: number;
}

const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;

/**
 * The whole experiment as a generator, so the UI can run it in small slices and never freeze the page.
 * Cost unit: multiply-adds per query. A full distance = d; a centroid distance = d; an ADC term = 1 look-up-add;
 * the ADC table = ksub·d; rescoring R candidates = R·d.
 */
export function* runLab(cfg: typeof LAB = LAB): Generator<string, LabResult, void> {
  const { n, nq, d, clusters, k, nlist, M, efC, ksub, rerank, seed } = cfg;
  const { X, Q } = makeHD(n, nq, d, clusters, seed);
  const GT = Q.map((q) => exactTopK(X, q, k, "l2"));
  yield "data";
  const C = yield* kmeansGen(X, nlist, 12, seed + 1);
  const lists = ivfBuild(X, C);
  const ivf: LabPoint[] = [];
  for (const p of NPROBES.filter((v) => v <= nlist)) {
    const rs = Q.map((q, i) => { const r = ivfSearch(X, C, lists, q, k, p); return [recallAtK(r.ids, GT[i]), r.ndist] as const; });
    ivf.push({ param: p, recall: mean(rs.map((v) => v[0])), ops: mean(rs.map((v) => v[1])) * d });
    yield "ivf";
  }
  const h = yield* buildHnswGen(X, { M, efC, seed: seed + 2 });
  const hnsw: LabPoint[] = [];
  for (const ef of EFS) {
    const rs = Q.map((q, i) => { const r = searchHnsw(h, q, k, ef); return [recallAtK(r.ids, GT[i]), r.ndist] as const; });
    hnsw.push({ param: ef, recall: mean(rs.map((v) => v[0])), ops: mean(rs.map((v) => v[1])) * d, ndist: mean(rs.map((v) => v[1])) });
    yield "hnsw";
  }
  const hnswLinksPerNode = mean(h.links.map((l) => l[0].length));
  const pq: LabPoint[] = [], pqRerank: LabPoint[] = [];
  for (const m of PQ_MS) {
    const cb = yield* trainPQGen(X, m, ksub, 8, seed + 10 * m);
    const codes = X.map((x) => pqEncode(x, cb));
    yield "pq-encode";
    const r1: number[] = [], r2: number[] = [];
    for (let i = 0; i < Q.length; i++) {
      const q = Q[i];
      const T = pqTable(q, cb);
      const approx = sortByDist(X.map((_, j) => j), codes.map((c) => pqAdc(T, c)));
      r1.push(recallAtK(approx.slice(0, k), GT[i]));
      const short = approx.slice(0, rerank);
      r2.push(recallAtK(sortByDist(short, short.map((j) => l2sq(X[j], q))).slice(0, k), GT[i]));
      if (i % 10 === 9) yield "pq-eval";
    }
    const adcOps = ksub * d + n * m;
    pq.push({ param: m, recall: mean(r1), ops: adcOps });
    pqRerank.push({ param: m, recall: mean(r2), ops: adcOps + rerank * d });
  }
  return { exactOps: n * d, ivf, hnsw, pq, pqRerank, hnswLinksPerNode };
}

/** Number of slices runLab yields before it returns (for a progress bar). */
export function labSlices(cfg: typeof LAB = LAB): number {
  const kmeansYields = (iters: number) => 1 + iters;
  const ivf = 1 + kmeansYields(12) + NPROBES.filter((p) => p <= cfg.nlist).length;
  const hnsw = Math.floor(cfg.n / 50) + EFS.length;
  const pq = PQ_MS.reduce((s, m) => s + m * kmeansYields(8) + 1 + Math.floor(cfg.nq / 10), 0);
  return ivf + hnsw + pq;
}

/** Run the generator to the end (tests, and the fallback when there is no event loop). */
export function runLabSync(cfg: typeof LAB = LAB): LabResult {
  return finish(runLab(cfg));
}
