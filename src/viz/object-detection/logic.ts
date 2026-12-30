// Pure maths for the object-detection visualisations (anchor matching, DETR matching). No DOM here, so it is unit-tested.
// Boxes are xyxy with continuous coordinates (width = x2 − x1, no +1), as on the IoU and NMS page.
import { iouParts, type Box } from "../iou-nms/logic";

export type { Box };

// ================================================================ anchors

export interface Anchor extends Box { i: number; j: number; size: number; ratio: number; cx: number; cy: number; w: number; h: number }

/**
 * Anchors for one feature-map level. Order: row i, then column j, then size, then ratio.
 * Centre of cell (i, j) = ((j + 0.5) · stride, (i + 0.5) · stride). ratio = height / width (torchvision's convention),
 * and every anchor of size s has area s²: w = s / √ratio, h = s · √ratio.
 */
export function generateAnchors(fh: number, fw: number, stride: number, sizes: number[], ratios: number[]): Anchor[] {
  const out: Anchor[] = [];
  for (let i = 0; i < fh; i++)
    for (let j = 0; j < fw; j++)
      for (const size of sizes)
        for (const ratio of ratios) {
          const cx = (j + 0.5) * stride, cy = (i + 0.5) * stride;
          const w = size / Math.sqrt(ratio), h = size * Math.sqrt(ratio);
          out.push({ i, j, size, ratio, cx, cy, w, h, x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2 });
        }
  return out;
}

export interface Deltas { dx: number; dy: number; dw: number; dh: number }
const cxcywh = (b: Box) => ({ cx: (b.x1 + b.x2) / 2, cy: (b.y1 + b.y2) / 2, w: b.x2 - b.x1, h: b.y2 - b.y1 });

/** Standard box encoding: centre shift in anchor widths/heights, log of the size ratio. */
export function encode(a: Box, g: Box): Deltas {
  const A = cxcywh(a), G = cxcywh(g);
  return { dx: (G.cx - A.cx) / A.w, dy: (G.cy - A.cy) / A.h, dw: Math.log(G.w / A.w), dh: Math.log(G.h / A.h) };
}

/** Inverse of encode. */
export function decode(a: Box, d: Deltas): Box {
  const A = cxcywh(a);
  const cx = A.cx + d.dx * A.w, cy = A.cy + d.dy * A.h, w = A.w * Math.exp(d.dw), h = A.h * Math.exp(d.dh);
  return { x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2 };
}

export const iou = (a: Box, b: Box) => iouParts(a, b).iou;

export type Label = 1 | 0 | -1;
export interface Match {
  labels: Label[];      // 1 positive, 0 negative, −1 ignored
  matched: number[];    // gt index for positives, −1 otherwise
  maxIou: number[];     // best IoU of each anchor over all gt (0 when there is no gt)
  argmax: number[];     // gt index with that best IoU (−1 when there is no gt)
  forced: boolean[];    // positive only because of the "best anchor for each gt" rule
}

/**
 * Faster R-CNN / RetinaNet style matching. For each anchor take its best gt:
 * IoU ≥ posThr → positive, IoU < negThr → negative, otherwise ignored.
 * bestRule: for each gt (in order) with a non-zero best IoU, the anchor with the highest IoU with it
 * (lowest index on ties) becomes positive and is matched to that gt; a later gt overwrites an earlier one.
 */
export function matchAnchors(anchors: Box[], gts: Box[], posThr: number, negThr: number, bestRule = true): Match {
  const n = anchors.length;
  const ious = anchors.map((a) => gts.map((g) => iou(a, g)));
  const maxIou = ious.map((r) => (r.length ? Math.max(...r) : 0));
  const argmax = ious.map((r) => (r.length ? r.indexOf(Math.max(...r)) : -1));
  const labels: Label[] = maxIou.map((v) => (gts.length && v >= posThr ? 1 : v < negThr || !gts.length ? 0 : -1));
  const matched = labels.map((l, k) => (l === 1 ? argmax[k] : -1));
  const forced = new Array<boolean>(n).fill(false);
  if (bestRule)
    gts.forEach((_, g) => {
      let best = -1, bv = 0;
      for (let k = 0; k < n; k++) if (ious[k][g] > bv) { bv = ious[k][g]; best = k; }
      if (best < 0) return;
      if (labels[best] !== 1 || matched[best] !== g) {
        if (labels[best] !== 1) forced[best] = true;
        labels[best] = 1;
        matched[best] = g;
      }
    });
  return { labels, matched, maxIou, argmax, forced };
}

/** Anchors per image for a square image: (side / stride)² locations × sizes × ratios. */
export const anchorCount = (side: number, stride: number, nSizes: number, nRatios: number) => (side / stride) ** 2 * nSizes * nRatios;

/** Toy scene for the anchor playground: a 256 × 256 image with a car, a person and a small ball. */
export const IMG = 256;
export const ANCHOR_SCENE: { cls: "car" | "person" | "ball"; box: Box }[] = [
  { cls: "car", box: { x1: 24, y1: 150, x2: 152, y2: 210 } },
  { cls: "person", box: { x1: 182, y1: 72, x2: 222, y2: 172 } },
  { cls: "ball", box: { x1: 98, y1: 40, x2: 118, y2: 60 } },
];

// ================================================================ DETR matching

/** Boxes in DETR's format: centre x, centre y, width, height, normalised to [0, 1]. */
export interface CBox { cx: number; cy: number; w: number; h: number }
export const toXyxy = (b: CBox): Box => ({ x1: b.cx - b.w / 2, y1: b.cy - b.h / 2, x2: b.cx + b.w / 2, y2: b.cy + b.h / 2 });
export const l1 = (a: CBox, b: CBox) => Math.abs(a.cx - b.cx) + Math.abs(a.cy - b.cy) + Math.abs(a.w - b.w) + Math.abs(a.h - b.h);
export const giou = (a: CBox, b: CBox) => iouParts(toXyxy(a), toXyxy(b)).giou;

export const CLASSES = ["person", "dog"] as const;
export const NO_OBJ = CLASSES.length; // index of "no object" (∅) in the probability vectors

export interface Pred { box: CBox; p: number[] } // p over [person, dog, ∅], sums to 1
export interface Gt { box: CBox; cls: number }

/** Toy scene: two people standing close together (A and B) and a dog. Six predictions (object queries), one of them a duplicate. */
export const DETR_GT: Gt[] = [
  { cls: 0, box: { cx: 0.3, cy: 0.45, w: 0.18, h: 0.56 } },  // person A
  { cls: 0, box: { cx: 0.44, cy: 0.47, w: 0.18, h: 0.54 } }, // person B
  { cls: 1, box: { cx: 0.78, cy: 0.74, w: 0.24, h: 0.2 } },  // dog
];
export const DETR_PRED: Pred[] = [
  { box: { cx: 0.35, cy: 0.46, w: 0.19, h: 0.55 }, p: [0.82, 0.02, 0.16] }, // P1: between A and B, confident "person"
  { box: { cx: 0.27, cy: 0.49, w: 0.14, h: 0.48 }, p: [0.72, 0.02, 0.26] }, // P2: on A, a bit small and low
  { box: { cx: 0.5, cy: 0.53, w: 0.14, h: 0.4 }, p: [0.35, 0.05, 0.6] },    // P3: weak box on B
  { box: { cx: 0.62, cy: 0.64, w: 0.46, h: 0.4 }, p: [0.2, 0.35, 0.45] },   // P4: wide box between B and the dog
  { box: { cx: 0.79, cy: 0.75, w: 0.25, h: 0.19 }, p: [0.02, 0.86, 0.12] }, // P5: good dog box
  { box: { cx: 0.76, cy: 0.72, w: 0.29, h: 0.23 }, p: [0.02, 0.74, 0.24] }, // P6: duplicate of the dog
];

export interface CostWeights { cls: number; l1: number; giou: number }
export const DETR_WEIGHTS: CostWeights = { cls: 1, l1: 5, giou: 2 }; // set_cost_class / bbox / giou in the DETR repo

export interface CostParts { cls: number; l1: number; giou: number; total: number }
/** DETR's matching cost for prediction i and object g: −w_cls·p_i(class_g) + w_L1·L1 − w_GIoU·GIoU. */
export function costParts(p: Pred, g: Gt, w: CostWeights = DETR_WEIGHTS): CostParts {
  const c = p.p[g.cls], d = l1(p.box, g.box), gi = giou(p.box, g.box);
  return { cls: c, l1: d, giou: gi, total: -w.cls * c + w.l1 * d - w.giou * gi };
}

/** Cost matrix with predictions as rows and objects as columns: (P, G). */
export const costMatrix = (preds: Pred[], gts: Gt[], w: CostWeights = DETR_WEIGHTS) => preds.map((p) => gts.map((g) => costParts(p, g, w).total));

/**
 * Optimal one-to-one assignment (Hungarian algorithm, potentials version), for a cost matrix with rows ≤ columns.
 * Returns, for each row, the column it gets. Callers with more rows than columns pass the transpose.
 */
export function hungarian(cost: number[][]): number[] {
  const n = cost.length, m = n ? cost[0].length : 0;
  if (n === 0) return [];
  if (n > m) throw new Error("hungarian: needs rows ≤ columns");
  const INF = Infinity;
  const u = new Array(n + 1).fill(0), v = new Array(m + 1).fill(0);
  const p = new Array(m + 1).fill(0), way = new Array(m + 1).fill(0);
  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Array(m + 1).fill(INF), used = new Array(m + 1).fill(false);
    do {
      used[j0] = true;
      const i0 = p[j0];
      let delta = INF, j1 = 0;
      for (let j = 1; j <= m; j++)
        if (!used[j]) {
          const cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
          if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
          if (minv[j] < delta) { delta = minv[j]; j1 = j; }
        }
      for (let j = 0; j <= m; j++)
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta;
      j0 = j1;
    } while (p[j0] !== 0);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const ans = new Array(n).fill(-1);
  for (let j = 1; j <= m; j++) if (p[j]) ans[p[j] - 1] = j - 1;
  return ans;
}

/** Brute force over all one-to-one assignments (rows ≤ columns). Only for tiny sizes; used to check hungarian. */
export function bruteForceAssign(cost: number[][]): { cols: number[]; total: number } {
  const n = cost.length, m = n ? cost[0].length : 0;
  let best: number[] = [], bestTotal = Infinity;
  const cur: number[] = [], used = new Array(m).fill(false);
  const rec = (i: number, acc: number) => {
    if (i === n) { if (acc < bestTotal - 1e-12) { bestTotal = acc; best = [...cur]; } return; }
    for (let j = 0; j < m; j++) if (!used[j]) { used[j] = true; cur.push(j); rec(i + 1, acc + cost[i][j]); cur.pop(); used[j] = false; }
  };
  rec(0, 0);
  return { cols: best, total: n ? bestTotal : 0 };
}

/** Naive alternative: repeatedly take the cheapest remaining (prediction, object) cell. Not optimal in general. */
export function greedyAssign(cost: number[][]): number[] {
  const P = cost.length, G = P ? cost[0].length : 0;
  const objToPred = new Array(G).fill(-1), usedP = new Array(P).fill(false);
  for (let k = 0; k < Math.min(P, G); k++) {
    let bi = -1, bg = -1, bv = Infinity;
    for (let i = 0; i < P; i++) if (!usedP[i]) for (let g = 0; g < G; g++) if (objToPred[g] < 0 && cost[i][g] < bv) { bv = cost[i][g]; bi = i; bg = g; }
    usedP[bi] = true;
    objToPred[bg] = bi;
  }
  return objToPred;
}

/** DETR matching for the toy: which prediction each object gets (Hungarian on the transposed P × G matrix). */
export function detrMatch(preds: Pred[], gts: Gt[], w: CostWeights = DETR_WEIGHTS): number[] {
  const c = costMatrix(preds, gts, w);
  const t = gts.map((_, g) => preds.map((_, i) => c[i][g])); // (G, P): rows ≤ columns
  return hungarian(t);
}

export const totalCost = (cost: number[][], objToPred: number[]) => objToPred.reduce((s, i, g) => s + cost[i][g], 0);

/** Training target of each prediction under one-to-one matching: the object's class, or ∅ when unmatched. */
export function oneToOneTargets(nPred: number, gts: Gt[], objToPred: number[]): number[] {
  const t = new Array(nPred).fill(NO_OBJ);
  objToPred.forEach((i, g) => { t[i] = gts[g].cls; });
  return t;
}

/** One-to-many baseline (anchor-style): prediction i is positive for its best object when IoU ≥ thr; −1 otherwise. */
export function oneToManyObjects(preds: Pred[], gts: Gt[], thr = 0.5): number[] {
  return preds.map((p) => {
    let bg = -1, bv = 0;
    gts.forEach((g, k) => { const v = iou(toXyxy(p.box), toXyxy(g.box)); if (v > bv) { bv = v; bg = k; } });
    return bg >= 0 && bv >= thr ? bg : -1;
  });
}

/** Training target class of each prediction under one-to-many assignment (∅ when not positive). */
export const oneToManyTargets = (preds: Pred[], gts: Gt[], thr = 0.5) => oneToManyObjects(preds, gts, thr).map((g) => (g < 0 ? NO_OBJ : gts[g].cls));

/** How many predictions are trained as positives for each object. */
export const positivesPerObject = (objOfPred: number[], nGt: number) => Array.from({ length: nGt }, (_, g) => objOfPred.filter((x) => x === g).length);

/** Object of each prediction under one-to-one matching (−1 = no object). */
export const oneToOneObjects = (nPred: number, objToPred: number[]) => {
  const o = new Array(nPred).fill(-1);
  objToPred.forEach((i, g) => { o[i] = g; });
  return o;
};

/** Cross-entropy term of one prediction for a target class: −log p(target). */
export const ce = (p: Pred, target: number) => -Math.log(p.p[target]);
