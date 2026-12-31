// Pure maths for the segmentation visualisations (SegTasks, HiResDetail). No DOM here, so it is unit-tested.
// Everything is deterministic: the drawn scenes use a seeded random generator.

/** mulberry32: small seeded PRNG, returns floats in [0, 1). */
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

export const IGNORE = 255;

// ================================================================ semantic metrics

/** Confusion matrix cm[true][pred] over pixels. Pixels whose true label is `ignore` are skipped. */
export function confusion(gt: ArrayLike<number>, pred: ArrayLike<number>, C: number, ignore = IGNORE): number[][] {
  const cm = Array.from({ length: C }, () => new Array<number>(C).fill(0));
  for (let k = 0; k < gt.length; k++) {
    const g = gt[k];
    if (g === ignore) continue;
    const p = pred[k];
    if (p < 0 || p >= C) continue; // a prediction outside the label set counts for nobody (does not happen here)
    cm[g][p]++;
  }
  return cm;
}

export interface ClassIoU { tp: number; fp: number; fn: number; iou: number } // iou = NaN when the class is absent from both

/** IoU_c = TP / (TP + FP + FN), read from the confusion matrix (rows = truth, columns = prediction). */
export function iouPerClass(cm: number[][]): ClassIoU[] {
  const C = cm.length;
  return cm.map((row, c) => {
    const tp = row[c];
    let fn = 0, fp = 0;
    for (let j = 0; j < C; j++) if (j !== c) { fn += row[j]; fp += cm[j][c]; }
    const u = tp + fp + fn;
    return { tp, fp, fn, iou: u === 0 ? NaN : tp / u };
  });
}

/** Mean IoU over the classes that appear in the truth or the prediction. */
export function meanIoU(cm: number[][]): number {
  const v = iouPerClass(cm).map((c) => c.iou).filter((x) => !Number.isNaN(x));
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN;
}

/** Share of (non-ignored) pixels with the right class. Big classes dominate it. */
export function pixelAccuracy(cm: number[][]): number {
  let ok = 0, all = 0;
  cm.forEach((row, i) => row.forEach((v, j) => { all += v; if (i === j) ok += v; }));
  return all ? ok / all : NaN;
}

// ================================================================ panoptic quality

export interface PQParts { tp: number; fp: number; fn: number; sq: number; rq: number; pq: number }

/** SQ = mean IoU of matched pairs, RQ = TP / (TP + ½FP + ½FN), PQ = SQ × RQ (= ΣIoU / (TP + ½FP + ½FN)). */
export function pqFromMatches(ious: number[], fp: number, fn: number): PQParts {
  const tp = ious.length;
  const den = tp + 0.5 * fp + 0.5 * fn;
  const sq = tp ? ious.reduce((a, b) => a + b, 0) / tp : 0;
  const rq = den ? tp / den : 0;
  return { tp, fp, fn, sq, rq, pq: sq * rq };
}

export interface Segment { id: number; cls: number; area: number }
export interface Match { cls: number; gt: number; pr: number; iou: number }
export interface PanopticResult {
  perClass: (PQParts & { present: boolean })[];
  /** Means over the classes present in truth or prediction (as in Kirillov et al.: PQ is averaged over classes). */
  pq: number; sq: number; rq: number;
  pqThings: number; pqStuff: number;
  matches: Match[];
  missed: Segment[]; // unmatched true segments (FN)
  extra: Segment[]; // unmatched predicted segments (FP)
  gtSegs: Segment[]; prSegs: Segment[];
}

/** Segment id of a pixel: stuff classes have one segment per image (id = class), things one per instance. */
export const segId = (cls: number, inst: number) => cls * 1000 + inst;

/**
 * Panoptic matching (Kirillov et al. 2019). A predicted and a true segment of the same class match when IoU > 0.5;
 * such a match is unique. Void (`ignore`) pixels of the truth are removed from the predicted segments, and an unmatched
 * prediction that is more than half void is not counted as a false positive.
 */
export function panoptic(
  gtSem: ArrayLike<number>, gtInst: ArrayLike<number>, prSem: ArrayLike<number>, prInst: ArrayLike<number>,
  C: number, things: ReadonlySet<number>, ignore = IGNORE,
): PanopticResult {
  const gtArea = new Map<number, number>(), prArea = new Map<number, number>(), prVoid = new Map<number, number>();
  const inter = new Map<string, number>();
  const inc = <K,>(m: Map<K, number>, k: K) => m.set(k, (m.get(k) ?? 0) + 1);
  for (let k = 0; k < gtSem.length; k++) {
    const gc = gtSem[k], pc = prSem[k];
    const p = segId(pc, things.has(pc) ? prInst[k] : 0);
    if (gc === ignore) { inc(prVoid, p); continue; }
    const g = segId(gc, things.has(gc) ? gtInst[k] : 0);
    inc(gtArea, g); inc(prArea, p); inc(inter, `${g}|${p}`);
  }
  // prArea holds non-void pixels only; the full area adds the void pixels back
  for (const p of prVoid.keys()) if (!prArea.has(p)) prArea.set(p, 0);
  const seg = (id: number, area: number): Segment => ({ id, cls: Math.floor(id / 1000), area });
  const gtSegs = [...gtArea].map(([id, a]) => seg(id, a)).sort((a, b) => a.id - b.id);
  const prSegs = [...prArea].map(([id, a]) => seg(id, a + (prVoid.get(id) ?? 0))).sort((a, b) => a.id - b.id);

  const matches: Match[] = [];
  const gtUsed = new Set<number>(), prUsed = new Set<number>();
  for (const [key, n] of inter) {
    const [g, p] = key.split("|").map(Number);
    if (Math.floor(g / 1000) !== Math.floor(p / 1000)) continue;
    const iou = n / (gtArea.get(g)! + prArea.get(p)! - n); // prArea without void
    if (iou > 0.5) { matches.push({ cls: Math.floor(g / 1000), gt: g, pr: p, iou }); gtUsed.add(g); prUsed.add(p); }
  }
  matches.sort((a, b) => a.gt - b.gt);
  const missed = gtSegs.filter((s) => !gtUsed.has(s.id));
  const extra = prSegs.filter((s) => !prUsed.has(s.id) && (prVoid.get(s.id) ?? 0) <= 0.5 * s.area);

  const perClass = Array.from({ length: C }, (_, c) => {
    const ious = matches.filter((m) => m.cls === c).map((m) => m.iou);
    const fp = extra.filter((s) => s.cls === c).length, fn = missed.filter((s) => s.cls === c).length;
    return { ...pqFromMatches(ious, fp, fn), present: ious.length + fp + fn > 0 };
  });
  const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN);
  const pres = perClass.map((p, c) => ({ ...p, c })).filter((p) => p.present);
  return {
    perClass, matches, missed, extra, gtSegs, prSegs,
    pq: mean(pres.map((p) => p.pq)), sq: mean(pres.map((p) => p.sq)), rq: mean(pres.map((p) => p.rq)),
    pqThings: mean(pres.filter((p) => things.has(p.c)).map((p) => p.pq)),
    pqStuff: mean(pres.filter((p) => !things.has(p.c)).map((p) => p.pq)),
  };
}

// ================================================================ SegTasks: a drawn toy street scene

export const SW = 48, SH = 32;
export const CLASSES = ["sky", "building", "vegetation", "road", "pole", "car", "person"] as const;
export type ClassName = (typeof CLASSES)[number];
export const NC = CLASSES.length;
const [SKY, BUILDING, VEG, ROAD, POLE, CAR, PERSON] = [0, 1, 2, 3, 4, 5, 6];
/** Countable objects get instance ids. The pole is "stuff", as in Cityscapes (poles and signs are not counted there). */
export const THINGS: ReadonlySet<number> = new Set([CAR, PERSON]);
/** True instances: id → [class, short key used for labels]. */
export const INSTANCES = [
  { id: 1, cls: CAR, key: "car1" },
  { id: 2, cls: CAR, key: "car2" },
  { id: 3, cls: PERSON, key: "person1" },
  { id: 4, cls: PERSON, key: "person2" },
] as const;

export interface Scene { sem: Uint8Array; inst: Uint8Array; shade: Float32Array }

/** The scene drawn in painter's order. `pole` / `person2` = false leaves them out (what is behind shows through). */
function drawScene(pole = true, person2 = true): Scene {
  const sem = new Uint8Array(SW * SH), inst = new Uint8Array(SW * SH), shade = new Float32Array(SW * SH);
  const put = (x: number, y: number, c: number, id = 0, s = 0) => {
    if (x < 0 || y < 0 || x >= SW || y >= SH) return;
    const k = y * SW + x;
    sem[k] = c; inst[k] = id; shade[k] = s;
  };
  const rect = (x0: number, y0: number, x1: number, y1: number, c: number, id = 0, s: (x: number, y: number) => number = () => 0) => {
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) put(x, y, c, id, s(x, y));
  };
  // sky (lighter towards the horizon), road with lane dashes
  rect(0, 0, SW - 1, 20, SKY, 0, (_, y) => -0.25 + 0.02 * y);
  rect(0, 21, SW - 1, SH - 1, ROAD, 0, (x, y) => (y === 30 && x % 6 < 3 ? 0.55 : 0));
  // two buildings with windows
  const win = (x: number, y: number) => (x % 3 === 1 && y % 3 === 1 ? 0.45 : 0);
  rect(0, 4, 15, 20, BUILDING, 0, win);
  rect(35, 7, SW - 1, 20, BUILDING, 0, win);
  // a tree: elliptical canopy and a short trunk
  const r = rng(7);
  for (let y = 4; y <= 17; y++)
    for (let x = 17; x <= 33; x++)
      if (((x - 25) / 7.6) ** 2 + ((y - 10.5) / 6.4) ** 2 <= 1) put(x, y, VEG, 0, (r() - 0.5) * 0.5);
  rect(24, 16, 25, 20, VEG, 0, () => -0.45);
  // a thin pole (1 px wide) with a sign on top
  if (pole) { rect(41, 11, 41, 22, POLE); rect(40, 8, 42, 10, POLE, 0, () => 0.35); }
  // a big car in front, a smaller one touching it on the right
  const car = (x0: number, x1: number, y0: number, y1: number, cx0: number, cx1: number, cy0: number, id: number) => {
    rect(cx0, cy0, cx1, y0 - 1, CAR, id, (x) => (x > cx0 && x < cx1 ? 0.5 : 0)); // cabin with windows
    rect(x0, y0, x1, y1, CAR, id, (x, y) => (y === y1 && ((x - x0) % (x1 - x0 - 3) <= 2) ? -0.6 : 0)); // body, dark wheels
  };
  car(6, 19, 24, 29, 9, 16, 21, 1);
  car(20, 27, 23, 28, 22, 25, 21, 2);
  // two people: one in the middle, one small and far away
  const person = (x: number, y: number, s: number, id: number) => {
    rect(x + 1, y, x + 1 + (s > 1 ? 1 : 0), y + s, PERSON, id, () => 0.5); // head
    rect(x, y + s + 1, x + (s > 1 ? 3 : 1), y + 4 * s + 1, PERSON, id); // body
    if (s > 1) { rect(x, y + 4 * s + 2, x + 1, y + 6 * s, PERSON, id, () => -0.3); rect(x + 2, y + 4 * s + 2, x + 3, y + 6 * s, PERSON, id, () => -0.3); }
  };
  person(31, 16, 2, 3);
  if (person2) person(44, 17, 1, 4);
  return { sem, inst, shade };
}

export interface SegErrors { blur: boolean; pole: boolean; person: boolean; merge: boolean }
export const ALL_ERRORS: SegErrors = { blur: true, pole: true, person: true, merge: true };
export const NO_ERRORS: SegErrors = { blur: false, pole: false, person: false, merge: false };

let sceneCache: Scene | null = null;
export function segScene(): Scene { return (sceneCache ??= drawScene()); }

/**
 * A scripted prediction: the truth plus the chosen typical errors.
 * blur: a pixel on a class boundary takes a neighbour's label with probability 0.25 (seeded); pole: the thin pole is lost;
 * person: the small far person is missed; merge: the two touching cars come out as one instance.
 */
export function segPrediction(e: SegErrors): { sem: Uint8Array; inst: Uint8Array } {
  const base = drawScene(!e.pole, !e.person);
  const sem = base.sem.slice(), inst = base.inst.slice();
  if (e.blur) {
    const r = rng(42);
    for (let y = 0; y < SH; y++)
      for (let x = 0; x < SW; x++) {
        const k = y * SW + x;
        const nb = [[1, 0], [-1, 0], [0, 1], [0, -1]]
          .map(([dx, dy]) => [x + dx, y + dy])
          .filter(([a, b]) => a >= 0 && b >= 0 && a < SW && b < SH)
          .map(([a, b]) => b * SW + a)
          .filter((j) => base.sem[j] !== base.sem[k]);
        const u = r(), v = r(); // always draw two numbers, so the pattern does not shift when the scene changes elsewhere
        if (nb.length && u < 0.25) { const j = nb[Math.floor(v * nb.length)]; sem[k] = base.sem[j]; inst[k] = base.inst[j]; }
      }
  }
  if (e.merge) for (let k = 0; k < inst.length; k++) if (sem[k] === CAR && inst[k] === 2) inst[k] = 1;
  return { sem, inst };
}

export interface SegReport {
  cm: number[][]; ious: ClassIoU[]; miou: number; acc: number; pan: PanopticResult;
  errorPixels: number; classPixels: number[];
}

export function segReport(e: SegErrors): SegReport {
  const g = segScene(), p = segPrediction(e);
  const cm = confusion(g.sem, p.sem, NC);
  const classPixels = cm.map((row) => row.reduce((a, b) => a + b, 0));
  let errorPixels = 0;
  for (let k = 0; k < g.sem.length; k++) if (g.sem[k] !== p.sem[k]) errorPixels++;
  return {
    cm, ious: iouPerClass(cm), miou: meanIoU(cm), acc: pixelAccuracy(cm),
    pan: panoptic(g.sem, g.inst, p.sem, p.inst, NC, THINGS), errorPixels, classPixels,
  };
}

// ================================================================ HiResDetail: a procedural high-resolution tree

export const HN = 512; // the toy image is 512 × 512; 1 toy pixel stands for 1 real pixel of a photo
const SS = 5; // supersampling per side when drawing: every pixel gets a true fractional coverage α (25 samples; odd, so α is never exactly 0.5)
export const THIN_W = 3; // "thin branch" = branch narrower than 3 px

export interface Tree {
  N: number;
  alpha: Float32Array; // true coverage of each pixel, 0…1 in steps of 1/25
  gt: Uint8Array; // the hard ground-truth mask: α ≥ 0.5
  thin: Uint8Array; // ground-truth pixels that belong to branches thinner than THIN_W
  zoom: { x: number; y: number; size: number }; // a window with fine twigs and leaves, for the inset
  fg: number; thinCount: number; partial: number; // pixel counts
}

export function buildTree(seed = 11): Tree {
  const N = HN, M = N * SS;
  const lab = new Uint8Array(M * M); // 0 = background, 1 = thin twig, 2 = anything else (wins over 1)
  const r = rng(seed);
  const paint = (x0: number, y0: number, x1: number, y1: number, test: (sx: number, sy: number) => boolean, l: number) => {
    const i0 = Math.max(0, Math.floor(x0 * SS)), i1 = Math.min(M - 1, Math.ceil(x1 * SS));
    const j0 = Math.max(0, Math.floor(y0 * SS)), j1 = Math.min(M - 1, Math.ceil(y1 * SS));
    for (let j = j0; j <= j1; j++) {
      const sy = (j + 0.5) / SS;
      for (let i = i0; i <= i1; i++) {
        const k = j * M + i;
        if (lab[k] >= l) continue;
        if (test((i + 0.5) / SS, sy)) lab[k] = l;
      }
    }
  };
  /** A capsule: all points within `rad` of the segment. */
  const capsule = (ax: number, ay: number, bx: number, by: number, rad: number) => {
    const dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy || 1e-9, r2 = rad * rad;
    paint(Math.min(ax, bx) - rad, Math.min(ay, by) - rad, Math.max(ax, bx) + rad, Math.max(ay, by) + rad, (x, y) => {
      const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / L2));
      const ex = x - ax - t * dx, ey = y - ay - t * dy;
      return ex * ex + ey * ey <= r2;
    }, 2 * rad < THIN_W ? 1 : 2);
  };
  const leaf = (cx: number, cy: number, a: number, b: number, th: number) => {
    const c = Math.cos(th), s = Math.sin(th);
    paint(cx - a, cy - a, cx + a, cy + a, (x, y) => {
      const u = (x - cx) * c + (y - cy) * s, v = -(x - cx) * s + (y - cy) * c;
      return (u / a) ** 2 + (v / b) ** 2 <= 1;
    }, 2);
  };
  /** A branch as a slightly bending tapered polyline, then 2–3 children. */
  const branch = (x: number, y: number, ang: number, len: number, rad: number, depth: number) => {
    const steps = Math.max(2, Math.ceil(len / 3));
    const bend = (r() - 0.5) * 0.5;
    const rEnd = rad * 0.82;
    for (let s = 0; s < steps; s++) {
      const a = ang + bend * (s / steps) + (r() - 0.5) * 0.08;
      const nx = x + Math.cos(a) * (len / steps), ny = y + Math.sin(a) * (len / steps);
      capsule(x, y, nx, ny, rad + (rEnd - rad) * (s / steps));
      x = nx; y = ny;
    }
    const endAng = ang + bend;
    if (rEnd < 0.62 || depth >= 9) {
      // leaf clusters at most twig tips; the left side of the crown stays bare ("winter twigs")
      if (x > 215 && r() < 0.85) {
        const n = 9 + Math.floor(r() * 8);
        for (let q = 0; q < n; q++) {
          const d = 2 + r() * 10, th = r() * Math.PI * 2;
          leaf(x + Math.cos(th) * d, y + Math.sin(th) * d, 3.2 + r() * 2.8, 1.6 + r() * 1.4, r() * Math.PI);
        }
      }
      return;
    }
    const n = r() < 0.3 ? 3 : 2;
    const spread = 0.42 + r() * 0.25;
    for (let c = 0; c < n; c++) {
      const off = (c - (n - 1) / 2) * spread * (n === 3 ? 1 : 1.25) + (r() - 0.5) * 0.25;
      branch(x, y, endAng + off, len * (0.68 + r() * 0.12), rEnd * (0.6 + r() * 0.12), depth + 1);
    }
  };
  // trunk from the bottom centre, then the crown
  branch(256, 505, -Math.PI / 2, 120, 24, 0);

  // reduce: 25 samples per pixel → α, and the thin-twig label (pixel is thin when twig samples outnumber the rest)
  const alpha = new Float32Array(N * N), gt = new Uint8Array(N * N), thin = new Uint8Array(N * N);
  let fg = 0, thinCount = 0, partial = 0;
  for (let y = 0; y < N; y++)
    for (let x = 0; x < N; x++) {
      let n1 = 0, n2 = 0;
      for (let j = 0; j < SS; j++) {
        const row = (y * SS + j) * M + x * SS;
        for (let i = 0; i < SS; i++) { const l = lab[row + i]; if (l === 1) n1++; else if (l === 2) n2++; }
      }
      const k = y * N + x, a = (n1 + n2) / (SS * SS);
      alpha[k] = a;
      if (a > 0 && a < 1) partial++;
      if (a >= 0.5) { gt[k] = 1; fg++; if (n1 > n2) { thin[k] = 1; thinCount++; } }
    }
  // zoom window: the 64 × 64 window with the most thin-twig pixels plus leaf edges (pixels with partial coverage)
  const Z = 64;
  let best = { x: 0, y: 0, size: Z }, bestScore = -1;
  for (let y0 = 0; y0 + Z <= N; y0 += 8)
    for (let x0 = 0; x0 + Z <= N; x0 += 8) {
      let tn = 0, pe = 0;
      for (let y = y0; y < y0 + Z; y += 2)
        for (let x = x0; x < x0 + Z; x += 2) { const k = y * N + x; tn += thin[k]; if (!thin[k] && alpha[k] > 0 && alpha[k] < 1) pe++; }
      const score = Math.min(tn, pe) * 3 + tn + pe * 0.5; // want both twigs and leaves in view
      if (score > bestScore) { bestScore = score; best = { x: x0, y: y0, size: Z }; }
    }
  return { N, alpha, gt, thin, zoom: best, fg, thinCount, partial };
}

let treeCache: Tree | null = null;
export function tree(): Tree { return (treeCache ??= buildTree()); }

// ---------------------------------------------------------------- helpers on N × N maps

/** Box blur of a map with a (2r+1)² window, via an integral image (edges: the window is cut to the image). */
export function boxBlur(src: ArrayLike<number>, N: number, rad: number): Float32Array {
  const I = new Float64Array((N + 1) * (N + 1));
  for (let y = 0; y < N; y++) {
    let row = 0;
    for (let x = 0; x < N; x++) { row += src[y * N + x]; I[(y + 1) * (N + 1) + x + 1] = I[y * (N + 1) + x + 1] + row; }
  }
  const out = new Float32Array(N * N);
  for (let y = 0; y < N; y++) {
    const y0 = Math.max(0, y - rad), y1 = Math.min(N, y + rad + 1);
    for (let x = 0; x < N; x++) {
      const x0 = Math.max(0, x - rad), x1 = Math.min(N, x + rad + 1);
      const s = I[y1 * (N + 1) + x1] - I[y0 * (N + 1) + x1] - I[y1 * (N + 1) + x0] + I[y0 * (N + 1) + x0];
      out[y * N + x] = s / ((y1 - y0) * (x1 - x0));
    }
  }
  return out;
}

/** Chessboard distance from each mask pixel to the nearest background pixel (outside the image counts as background). */
export function chessDist(mask: ArrayLike<number>, W: number, H = W): Int32Array {
  const INF = 1 << 29, d = new Int32Array(W * H);
  const at = (x: number, y: number) => (x < 0 || y < 0 || x >= W || y >= H ? 0 : d[y * W + x]);
  for (let k = 0; k < W * H; k++) d[k] = mask[k] ? INF : 0;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const k = y * W + x;
      if (!d[k]) continue;
      d[k] = Math.min(d[k], at(x - 1, y - 1) + 1, at(x, y - 1) + 1, at(x + 1, y - 1) + 1, at(x - 1, y) + 1);
    }
  for (let y = H - 1; y >= 0; y--)
    for (let x = W - 1; x >= 0; x--) {
      const k = y * W + x;
      if (!d[k]) continue;
      d[k] = Math.min(d[k], at(x + 1, y + 1) + 1, at(x, y + 1) + 1, at(x - 1, y + 1) + 1, at(x + 1, y) + 1);
    }
  return d;
}

/**
 * Inner boundary band of a mask: mask pixels within d px of its contour, i.e. mask minus the mask eroded d times with
 * a 3 × 3 square (as in the Boundary IoU reference code, which pads the image with zeros).
 */
export function innerBand(mask: ArrayLike<number>, d: number, W: number, H = W): Uint8Array {
  const dist = chessDist(mask, W, H), out = new Uint8Array(W * H);
  for (let k = 0; k < W * H; k++) out[k] = mask[k] && dist[k] <= d ? 1 : 0;
  return out;
}

/** Contour pixels: mask pixels with a background 4-neighbour (outside the image counts as background). */
export function contour(mask: ArrayLike<number>, W: number, H = W): Uint8Array {
  const out = new Uint8Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const k = y * W + x;
      if (!mask[k]) continue;
      if (x === 0 || y === 0 || x === W - 1 || y === H - 1 || !mask[k - 1] || !mask[k + 1] || !mask[k - W] || !mask[k + W]) out[k] = 1;
    }
  return out;
}

/** Pixels within Euclidean distance `tol` of a set pixel (dilation with a disk). */
export function dilateDisk(set: ArrayLike<number>, tol: number, W: number, H = W): Uint8Array {
  const offs: [number, number][] = [];
  const R = Math.floor(tol);
  for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) if (dx * dx + dy * dy <= tol * tol) offs.push([dx, dy]);
  const out = new Uint8Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      if (!set[y * W + x]) continue;
      for (const [dx, dy] of offs) {
        const a = x + dx, b = y + dy;
        if (a >= 0 && b >= 0 && a < W && b < H) out[b * W + a] = 1;
      }
    }
  return out;
}

export function maskIoU(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let i = 0, u = 0;
  for (let k = 0; k < a.length; k++) { if (a[k] && b[k]) i++; if (a[k] || b[k]) u++; }
  return u ? i / u : 1;
}

/** Boundary IoU (Cheng et al. 2021): IoU of the two inner boundary bands of width d. */
export function boundaryIoU(g: ArrayLike<number>, p: ArrayLike<number>, d: number, W: number, H = W, gBand?: Uint8Array): number {
  return maskIoU(gBand ?? innerBand(g, d, W, H), innerBand(p, d, W, H));
}

/** Boundary F-score: precision / recall of contour pixels matched within `tol` px of the other contour. */
export function boundaryF(g: ArrayLike<number>, p: ArrayLike<number>, tol: number, W: number, H = W,
  cache?: { gc: Uint8Array; gNear: Uint8Array }): { f: number; precision: number; recall: number } {
  const gc = cache?.gc ?? contour(g, W, H), pc = contour(p, W, H);
  const gNear = cache?.gNear ?? dilateDisk(gc, tol, W, H), pNear = dilateDisk(pc, tol, W, H);
  let np = 0, ng = 0, hp = 0, hg = 0;
  for (let k = 0; k < W * H; k++) {
    if (pc[k]) { np++; if (gNear[k]) hp++; }
    if (gc[k]) { ng++; if (pNear[k]) hg++; }
  }
  const precision = np ? hp / np : ng ? 0 : 1, recall = ng ? hg / ng : 1;
  return { f: precision + recall ? (2 * precision * recall) / (precision + recall) : 0, precision, recall };
}

// ---------------------------------------------------------------- evaluation of a predicted tree mask

export const BAND_D = 2; // Boundary IoU band width, px
export const BF_TOL = 2; // boundary F tolerance, px

export interface Eval {
  iou: number; biou: number; bf: number; bfP: number; bfR: number;
  thinRecall: number; fn: number; fp: number; errors: number;
}

let gCache: { band: Uint8Array; gc: Uint8Array; gNear: Uint8Array } | null = null;
export function evaluate(p: Uint8Array): Eval {
  const T = tree(), N = T.N;
  gCache ??= (() => { const gc = contour(T.gt, N); return { band: innerBand(T.gt, BAND_D, N), gc, gNear: dilateDisk(gc, BF_TOL, N) }; })();
  let fn = 0, fp = 0, thinHit = 0;
  for (let k = 0; k < N * N; k++) {
    const g = T.gt[k], q = p[k];
    if (g && !q) fn++; else if (q && !g) fp++;
    if (T.thin[k] && q) thinHit++;
  }
  const bf = boundaryF(T.gt, p, BF_TOL, N, N, gCache);
  return {
    iou: maskIoU(T.gt, p), biou: boundaryIoU(T.gt, p, BAND_D, N, N, gCache.band), bf: bf.f, bfP: bf.precision, bfR: bf.recall,
    thinRecall: T.thinCount ? thinHit / T.thinCount : 1, fn, fp, errors: fn + fp,
  };
}

// ---------------------------------------------------------------- strategy 1: low-resolution inference

export const FACTORS = [1, 2, 4, 8, 16] as const;

/** Bilinear upsampling by an integer factor, half-pixel centres (PyTorch align_corners = False; edges clamped). */
export function upsampleBilinear(lo: ArrayLike<number>, n: number, f: number): Float64Array {
  const N = n * f, out = new Float64Array(N * N);
  const idx = new Int32Array(N * 2), wt = new Float64Array(N);
  for (let x = 0; x < N; x++) {
    const u = Math.max(0, (x + 0.5) / f - 0.5);
    const i0 = Math.min(n - 1, Math.floor(u));
    idx[2 * x] = i0; idx[2 * x + 1] = Math.min(n - 1, i0 + 1); wt[x] = u - i0;
  }
  for (let y = 0; y < N; y++) {
    const r0 = idx[2 * y] * n, r1 = idx[2 * y + 1] * n, ty = wt[y];
    for (let x = 0; x < N; x++) {
      const c0 = idx[2 * x], c1 = idx[2 * x + 1], tx = wt[x];
      const a = lo[r0 + c0] + tx * (lo[r0 + c1] - lo[r0 + c0]); // lerp form: two equal values stay exactly equal
      const b = lo[r1 + c0] + tx * (lo[r1 + c1] - lo[r1 + c0]);
      out[y * N + x] = a + ty * (b - a);
    }
  }
  return out;
}

/** Area-downsampling: mean of each f × f block. */
export function areaDown(src: ArrayLike<number>, N: number, f: number): Float64Array {
  const n = N / f, out = new Float64Array(n * n);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) out[Math.floor(y / f) * n + Math.floor(x / f)] += src[y * N + x];
  for (let k = 0; k < n * n; k++) out[k] /= f * f;
  return out;
}

const probCache = new Map<number, Float64Array>();
/**
 * "A perfect model that only sees the low-res image": its probability for a low-res pixel is the true coverage of that
 * f × f block. Then it is upsampled bilinearly back to full size.
 */
export function lowresProb(f: number): Float64Array {
  let p = probCache.get(f);
  if (!p) {
    const T = tree();
    p = upsampleBilinear(areaDown(T.alpha, T.N, f), T.N / f, f);
    probCache.set(f, p);
  }
  return p;
}

/** p ≥ t, with a 1e-9 slack so that a weighted average of several exact 0.5 values does not round to just below 0.5. */
export const threshold = (p: ArrayLike<number>, t = 0.5) => { const m = new Uint8Array(p.length); for (let k = 0; k < p.length; k++) m[k] = p[k] >= t - 1e-9 ? 1 : 0; return m; };

export interface Result { mask: Uint8Array; processed: number; ev: Eval }
const memo = new Map<string, unknown>();
function cached<T>(key: string, make: () => T): T {
  if (!memo.has(key)) memo.set(key, make());
  return memo.get(key) as T;
}

export function lowres(f: number): Result {
  return cached(`lo${f}`, () => {
    const mask = threshold(lowresProb(f));
    return { mask, processed: (HN / f) ** 2, ev: evaluate(mask) };
  });
}

// ---------------------------------------------------------------- strategy 2: full-resolution tiles

export const TILE_SIZES = [64, 128, 256] as const;
export const OVERLAPS = [0, 0.25, 0.5] as const;
export const CONTEXT_PX = 16; // pixels this close to an inner tile edge lack context in the toy model
const BORDER_BLUR = 6; // ... and get a blurry guess (box blur of radius 6) ...
const BORDER_BIAS = 0.3; // ... shifted by a per-tile bias in [−0.3, 0.3] (some tiles over-predict, some under-predict)
export type Blend = "average" | "gaussian";
export const GAUSS_SIGMA = 1 / 8; // Gaussian blend weights: σ = T/8 around the tile centre

/** Tile start positions along one side: stride = T(1 − o), the last tile is moved back to end at the image edge. */
export function tileStarts(L: number, T: number, o: number): number[] {
  if (L <= T) return [0];
  const s = Math.max(1, Math.round(T * (1 - o)));
  const n = Math.ceil((L - T) / s) + 1;
  return Array.from({ length: n }, (_, i) => Math.min(i * s, L - T));
}

let blurCache: Float32Array | null = null;

export interface TileResult extends Result { tiles: { x: number; y: number }[]; T: number; seamErrors: number }

/**
 * Tiled full-resolution inference. Inside a tile the model sees full detail (probability = true coverage). Within
 * CONTEXT_PX of an inner tile edge it lacks context: the probability fades to a blurry, biased guess. Overlapping tiles
 * are merged by averaging their probabilities, either uniformly or with Gaussian weights (σ = T/8 around the tile
 * centre), so a pixel is decided mostly by the tile that sees it in the middle.
 */
export function tiles(T: number, o: number, blend: Blend): TileResult {
  return cached(`ti${T}|${o}|${blend}`, () => {
    const tr = tree(), N = tr.N;
    blurCache ??= boxBlur(tr.alpha, N, BORDER_BLUR);
    const xs = tileStarts(N, T, o);
    const acc = new Float64Array(N * N), wsum = new Float64Array(N * N);
    const sig2 = 2 * (GAUSS_SIGMA * T) ** 2, c0 = (T - 1) / 2;
    const list: { x: number; y: number }[] = [];
    for (const ty of xs)
      for (const tx of xs) {
        list.push({ x: tx, y: ty });
        const bias = (rng(tx * 7919 + ty * 104729 + T)() - 0.5) * 2 * BORDER_BIAS;
        for (let y = ty; y < ty + T; y++) {
          const dy = Math.min(ty > 0 ? y - ty + 0.5 : Infinity, ty + T < N ? ty + T - y - 0.5 : Infinity);
          for (let x = tx; x < tx + T; x++) {
            const dx = Math.min(tx > 0 ? x - tx + 0.5 : Infinity, tx + T < N ? tx + T - x - 0.5 : Infinity);
            const d = Math.min(dx, dy), k = y * N + x;
            const w = Math.min(1, d / CONTEXT_PX);
            const p = w * tr.alpha[k] + (1 - w) * Math.min(1, Math.max(0, blurCache![k] + bias));
            const bw = blend === "gaussian" && o > 0 ? Math.exp(-((x - tx - c0) ** 2 + (y - ty - c0) ** 2) / sig2) + 1e-12 : 1;
            acc[k] += bw * p; wsum[k] += bw;
          }
        }
      }
    const mask = new Uint8Array(N * N);
    for (let k = 0; k < N * N; k++) mask[k] = acc[k] / wsum[k] >= 0.5 - 1e-9 ? 1 : 0;
    const ev = evaluate(mask);
    return { mask, processed: list.length * T * T, ev, tiles: list, T, seamErrors: ev.errors };
  });
}

// ---------------------------------------------------------------- strategy 3: low-res + refine the uncertain pixels

export const BUDGETS = [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3] as const;

/** Pixel indices sorted by uncertainty |p − 0.5| (most uncertain first; ties by index). Counting sort on 2^16 bins. */
function uncertaintyOrder(p: Float64Array): Uint32Array {
  const B = 1 << 16, cnt = new Uint32Array(B + 1), bin = new Uint32Array(p.length);
  for (let k = 0; k < p.length; k++) { const b = Math.min(B - 1, Math.floor(Math.abs(p[k] - 0.5) * 2 * B)); bin[k] = b; cnt[b + 1]++; }
  for (let b = 0; b < B; b++) cnt[b + 1] += cnt[b];
  const out = new Uint32Array(p.length);
  for (let k = 0; k < p.length; k++) out[cnt[bin[k]]++] = k;
  return out;
}

export interface RefineStep { n: number; k: number; uncertain: number }
export interface RefineResult extends Result {
  k: number; // points recomputed in total
  share: number; // k / all full-resolution pixels
  steps: RefineStep[]; // per resolution level, coarse to fine
  refined: Uint8Array; // full-resolution pixels recomputed in the last step (for the picture)
}

const levelTruth = new Map<number, Float64Array>();
/** What a point head that sees full detail returns for a cell of an n × n grid: the true coverage of that cell. */
function truthAt(n: number): ArrayLike<number> {
  const T = tree();
  if (n === T.N) return T.alpha;
  let v = levelTruth.get(n);
  if (!v) { v = areaDown(T.alpha, T.N, T.N / n); levelTruth.set(n, v); }
  return v;
}

/**
 * PointRend-like refinement (coarse to fine). Start from the low-res prediction (N/f per side). Then, log2(f) times:
 * upsample the prediction 2× bilinearly, find the `kAt(...)` cells whose probability is closest to 0.5, and recompute only
 * those from full detail. The last step works at full resolution. Cells with probability exactly 0 or 1 are "certain".
 */
export function refineSteps(f: number, kAt: (step: number, n: number, uncertain: number) => number): RefineResult {
  const T = tree(), N = T.N;
  let n = N / f;
  let p: Float64Array = Float64Array.from(truthAt(n));
  const steps: RefineStep[] = [];
  let refined = new Uint8Array(N * N), total = 0;
  for (let s = 0; n < N; s++) {
    p = upsampleBilinear(p, n, 2);
    n *= 2;
    let uncertain = 0;
    for (let q = 0; q < p.length; q++) if (p[q] > 0 && p[q] < 1) uncertain++;
    const k = Math.min(n * n, Math.max(0, Math.round(kAt(s, n, uncertain))));
    const order = uncertaintyOrder(p), truth = truthAt(n);
    if (n === N) refined = new Uint8Array(N * N);
    for (let q = 0; q < k; q++) { const i = order[q]; p[i] = truth[i]; if (n === N) refined[i] = 1; }
    steps.push({ n, k, uncertain });
    total += k;
  }
  const mask = threshold(p);
  return { mask, processed: (N / f) ** 2 + total, ev: evaluate(mask), k: total, share: total / (N * N), steps, refined };
}

/** The same point budget (share × all pixels) split equally over the log2(f) steps, as PointRend uses N points per step. */
export function refine(f: number, share: number): RefineResult {
  return cached(`re${f}|${share}`, () => {
    const N = tree().N, nSteps = Math.log2(f);
    return refineSteps(f, () => (share * N * N) / nSteps);
  });
}

/** Refine every uncertain cell at every step: recovers the full-resolution mask exactly (used by the tests). */
export const refineAll = (f: number) => refineSteps(f, (_, __, u) => u);

/** For comparison: one round only, straight from the f× upsampled map to full resolution, with the same budget. */
export function refineOnce(f: number, share: number): RefineResult {
  return cached(`ro${f}|${share}`, () => {
    const T = tree(), N = T.N, p = lowresProb(f);
    const k = Math.round(share * N * N), order = uncertaintyOrder(p);
    let uncertain = 0;
    for (let q = 0; q < p.length; q++) if (p[q] > 0 && p[q] < 1) uncertain++;
    const mask = threshold(p), refined = new Uint8Array(N * N);
    for (let q = 0; q < k; q++) { const i = order[q]; refined[i] = 1; mask[i] = T.gt[i]; }
    return { mask, processed: (N / f) ** 2 + k, ev: evaluate(mask), k, share, steps: [{ n: N, k, uncertain }], refined };
  });
}

// ---------------------------------------------------------------- strategy 4: soft alpha vs a hard mask

export interface AlphaStats {
  partial: number; // pixels with 0 < α < 1
  partialShareOfFg: number; // partial pixels / ground-truth pixels
  meanErrPartial: number; // mean |α − hard| over partial pixels
  sad: number; // Σ |α − hard| (sum of absolute differences, a standard matting error), in pixels
  dropped: number; // pixels with 0 < α < 0.5: the hard mask throws their coverage away
  droppedTwig: number; // ... of which on thin twigs (a twig narrower than a pixel can vanish from a perfect hard mask)
  maxErr: number;
}

/** Compare the true soft coverage α with the best possible hard mask (α ≥ 0.5). Compositing error = |α − hard| · |F − B|. */
export function alphaStats(): AlphaStats {
  return cached("alpha", () => {
    const T = tree();
    let partial = 0, sad = 0, errP = 0, dropped = 0, maxErr = 0;
    for (let k = 0; k < T.alpha.length; k++) {
      const a = T.alpha[k];
      if (a > 0 && a < 1) { partial++; const e = Math.abs(a - T.gt[k]); errP += e; sad += e; if (e > maxErr) maxErr = e; if (a < 0.5) dropped++; }
    }
    // twig pixels that vanish: coverage below one half next to a thin-twig pixel or on a twig drawn thinner than 1 px
    const twigNear = dilateDisk(T.thin, 1.5, T.N);
    let droppedTwig = 0;
    for (let k = 0; k < T.alpha.length; k++) if (T.alpha[k] > 0 && T.alpha[k] < 0.5 && twigNear[k]) droppedTwig++;
    return { partial, partialShareOfFg: partial / T.fg, meanErrPartial: partial ? errP / partial : 0, sad, dropped, droppedTwig, maxErr };
  });
}

// ---------------------------------------------------------------- the same strategy on a 4K photo (estimate)

export const K4 = { W: 3840, H: 2160, C: 19 } as const; // C = 19 classes, the Cityscapes evaluation label set
export const REF_PASS = 512 * 512;

export type Method =
  | { kind: "lowres"; f: number }
  | { kind: "tiles"; T: number; o: number; blend: Blend }
  | { kind: "refine"; f: number; share: number }
  | { kind: "alpha" };

export interface FourK {
  pixels: number; // pixels pushed through the network (a refined point counts as one pixel: a rough unit that ignores the cost of its fine features)
  computeX: number; // compute relative to one 512 × 512 pass (compute ∝ H·W)
  biggestPass: number; // pixels in the largest single forward pass (activation memory grows with it)
  bytes: number; // fp32 output tensors held at once, see `terms`
  terms: { what: string; bytes: number; expr: string }[];
  tiles?: number;
}

/** Back-of-envelope numbers for the same settings on a 3840 × 2160 photo. */
export function fourK(m: Method): FourK {
  const { W, H, C } = K4, HW = W * H;
  const lowTerms = (f: number) => {
    const lw = Math.ceil(W / f), lh = Math.ceil(H / f);
    return { lw, lh, t: { what: "lowres_logits", bytes: C * lw * lh * 4, expr: `${C}·${lw}·${lh}·4` } };
  };
  const maskTerm = { what: "mask_u8", bytes: HW, expr: `${W}·${H}·1` };
  if (m.kind === "lowres") {
    const { lw, lh, t } = lowTerms(m.f);
    return { pixels: lw * lh, computeX: (lw * lh) / REF_PASS, biggestPass: lw * lh, bytes: t.bytes + HW, terms: [t, maskTerm] };
  }
  if (m.kind === "refine") {
    const { lw, lh, t } = lowTerms(m.f);
    const K = Math.round(m.share * HW);
    const pts = { what: "points", bytes: K * C * 4, expr: `${K.toLocaleString("en-US")}·${C}·4` };
    return { pixels: lw * lh + K, computeX: (lw * lh + K) / REF_PASS, biggestPass: lw * lh, bytes: t.bytes + HW + pts.bytes, terms: [t, maskTerm, pts] };
  }
  if (m.kind === "tiles") {
    const nx = tileStarts(W, m.T, m.o).length, ny = tileStarts(H, m.T, m.o).length, n = nx * ny;
    const terms = m.o > 0
      ? [{ what: "accum", bytes: C * HW * 4, expr: `${C}·${W}·${H}·4` }, { what: "weights", bytes: HW * 4, expr: `${W}·${H}·4` }]
      : [{ what: "tile_logits", bytes: C * m.T * m.T * 4, expr: `${C}·${m.T}·${m.T}·4` }, maskTerm];
    return { pixels: n * m.T * m.T, computeX: (n * m.T * m.T) / REF_PASS, biggestPass: m.T * m.T, bytes: terms.reduce((a, b) => a + b.bytes, 0), terms, tiles: n };
  }
  // alpha: one full-resolution pass that outputs one fp32 alpha channel
  const t = { what: "alpha_map", bytes: HW * 4, expr: `${W}·${H}·4` };
  return { pixels: HW, computeX: HW / REF_PASS, biggestPass: HW, bytes: t.bytes, terms: [t] };
}

/** Compute multiplier of overlapping tiles on a large image: each pixel is covered 1/(1 − o)² times. */
export const overlapFactor = (o: number) => 1 / (1 - o) ** 2;
