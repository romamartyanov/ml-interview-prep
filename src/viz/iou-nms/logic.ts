// Pure maths for the IoU / NMS visualisations. No DOM here, so it is unit-tested.
// Boxes are xyxy: (x1, y1) top-left, (x2, y2) bottom-right, continuous coordinates (width = x2 − x1, no +1).

export interface Box { x1: number; y1: number; x2: number; y2: number }

export const width = (b: Box) => Math.max(0, b.x2 - b.x1);
export const height = (b: Box) => Math.max(0, b.y2 - b.y1);
export const area = (b: Box) => width(b) * height(b);

/** Overlap rectangle, or null when the boxes do not overlap (touching edges = no overlap). */
export function intersection(a: Box, b: Box): Box | null {
  const r = { x1: Math.max(a.x1, b.x1), y1: Math.max(a.y1, b.y1), x2: Math.min(a.x2, b.x2), y2: Math.min(a.y2, b.y2) };
  return r.x2 > r.x1 && r.y2 > r.y1 ? r : null;
}

/** Smallest box that contains both (the "C" of GIoU). */
export const enclosing = (a: Box, b: Box): Box => ({
  x1: Math.min(a.x1, b.x1), y1: Math.min(a.y1, b.y1), x2: Math.max(a.x2, b.x2), y2: Math.max(a.y2, b.y2),
});

export interface IouParts { inter: number; areaA: number; areaB: number; union: number; iou: number; hull: number; giou: number }

/** IoU with all the pieces of its arithmetic. Zero union (two empty boxes) gives IoU 0, not NaN. */
export function iouParts(a: Box, b: Box): IouParts {
  const i = intersection(a, b);
  const inter = i ? area(i) : 0;
  const areaA = area(a), areaB = area(b);
  const union = areaA + areaB - inter;
  const iou = union > 0 ? inter / union : 0;
  const hull = area(enclosing(a, b));
  const giou = hull > 0 ? iou - (hull - union) / hull : iou;
  return { inter, areaA, areaB, union, iou, hull, giou };
}

export const iou = (a: Box, b: Box) => iouParts(a, b).iou;

// ---------------------------------------------------------------- dragging (IoU playground)

export interface Bounds { w: number; h: number; min: number; snap: number }

const snapTo = (v: number, s: number) => Math.round(v / s) * s;

/** Move a box by (dx, dy), snapped to the grid and kept fully inside the bounds. */
export function moveBox(b: Box, dx: number, dy: number, k: Bounds): Box {
  const w = b.x2 - b.x1, h = b.y2 - b.y1;
  const x1 = Math.min(Math.max(0, snapTo(b.x1 + dx, k.snap)), k.w - w);
  const y1 = Math.min(Math.max(0, snapTo(b.y1 + dy, k.snap)), k.h - h);
  return { x1, y1, x2: x1 + w, y2: y1 + h };
}

export type Corner = "nw" | "ne" | "sw" | "se";

/** Move one corner to (x, y), snapped, inside the bounds, keeping at least `min` width and height. */
export function resizeBox(b: Box, corner: Corner, x: number, y: number, k: Bounds): Box {
  const sx = Math.min(Math.max(0, snapTo(x, k.snap)), k.w);
  const sy = Math.min(Math.max(0, snapTo(y, k.snap)), k.h);
  const r = { ...b };
  if (corner === "nw" || corner === "sw") r.x1 = Math.min(sx, b.x2 - k.min);
  else r.x2 = Math.max(sx, b.x1 + k.min);
  if (corner === "nw" || corner === "ne") r.y1 = Math.min(sy, b.y2 - k.min);
  else r.y2 = Math.max(sy, b.y1 + k.min);
  return r;
}

// ---------------------------------------------------------------- NMS step-through

export interface Candidate extends Box { id: string; cls: string; obj: number; score: number }

export type Status = "cand" | "kept" | "supp";

export interface NmsStep {
  kind: "sorted" | "pick" | "suppress" | "done";
  /** Current scores (Soft-NMS lowers them; hard NMS never changes them). */
  scores: number[];
  status: Status[];
  /** Index of the box kept at this step. */
  current: number | null;
  /** Remaining boxes compared with `current` at a "suppress" step. */
  compared: { idx: number; iou: number; hit: boolean; before: number }[];
}

export interface NmsOpts {
  threshold: number;
  /** true: only boxes of the same class can suppress each other (batched / class-wise NMS). */
  perClass: boolean;
  /** Linear Soft-NMS: score × (1 − IoU) for overlaps above the threshold, instead of removing. */
  soft: boolean;
  /** Soft-NMS drops a box once its score falls below this value. */
  cutoff: number;
}

/**
 * Greedy NMS as a list of snapshots: sorted → (pick → suppress)* → done.
 * Ties in score go to the lower index. Suppression uses IoU > threshold (strict), like torchvision.
 */
export function nmsTrace(c: Candidate[], o: NmsOpts): NmsStep[] {
  const scores = c.map((x) => x.score);
  const status: Status[] = c.map(() => "cand");
  const steps: NmsStep[] = [];
  const snap = (kind: NmsStep["kind"], current: number | null, compared: NmsStep["compared"] = []) =>
    steps.push({ kind, scores: [...scores], status: [...status], current, compared });

  snap("sorted", null);
  for (;;) {
    let best = -1;
    for (let i = 0; i < c.length; i++)
      if (status[i] === "cand" && (best < 0 || scores[i] > scores[best])) best = i;
    if (best < 0) break;
    status[best] = "kept";
    snap("pick", best);
    const rest = c.map((_, j) => j).filter((j) => status[j] === "cand" && (!o.perClass || c[j].cls === c[best].cls));
    if (rest.length === 0) continue;
    const compared = rest.map((j) => {
      const v = iou(c[best], c[j]);
      const hit = v > o.threshold;
      const before = scores[j];
      if (hit) {
        if (o.soft) {
          scores[j] = scores[j] * (1 - v);
          if (scores[j] < o.cutoff) status[j] = "supp";
        } else status[j] = "supp";
      }
      return { idx: j, iou: v, hit, before };
    });
    snap("suppress", best, compared);
  }
  snap("done", null);
  return steps;
}

/** Kept boxes ordered by score (high first); ties keep the lower index first. */
export function keptOrder(step: NmsStep): number[] {
  return step.status
    .map((s, i) => [s, i] as const)
    .filter(([s]) => s === "kept")
    .map(([, i]) => i)
    .sort((a, b) => step.scores[b] - step.scores[a] || a - b);
}

/** How many real objects the kept boxes cover, and how many kept boxes are extra copies. */
export function outcome(c: Candidate[], step: NmsStep) {
  const kept = c.filter((_, i) => step.status[i] === "kept");
  const found = new Set(kept.map((x) => x.obj)).size;
  const objects = new Set(c.map((x) => x.obj)).size;
  return { kept: kept.length, found, objects, duplicates: kept.length - found };
}

/** Indices sorted by score, high first (stable). */
export const byScore = (scores: number[]) => scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b);

// The fixed scene: two people standing close, a person riding a bicycle. Coordinates in a 400 × 260 frame.
// obj = which real object a candidate belongs to (used only to count found objects and duplicates).
export const SCENE_OBJECTS: { obj: number; cls: string; box: Box }[] = [
  { obj: 0, cls: "person", box: { x1: 40, y1: 40, x2: 130, y2: 230 } },
  { obj: 1, cls: "person", box: { x1: 85, y1: 50, x2: 175, y2: 235 } },
  { obj: 2, cls: "person", box: { x1: 255, y1: 30, x2: 345, y2: 220 } },
  { obj: 3, cls: "bicycle", box: { x1: 245, y1: 100, x2: 355, y2: 230 } },
];

export const SCENE: Candidate[] = [
  { id: "A", cls: "person", obj: 0, score: 0.92, x1: 42, y1: 38, x2: 128, y2: 232 },
  { id: "B", cls: "person", obj: 2, score: 0.9, x1: 257, y1: 32, x2: 343, y2: 222 },
  { id: "C", cls: "person", obj: 1, score: 0.88, x1: 85, y1: 50, x2: 167, y2: 225 },
  { id: "D", cls: "bicycle", obj: 3, score: 0.85, x1: 247, y1: 102, x2: 353, y2: 232 },
  { id: "E", cls: "person", obj: 0, score: 0.81, x1: 29, y1: 14, x2: 123, y2: 200 },
  { id: "F", cls: "person", obj: 2, score: 0.76, x1: 252, y1: 20, x2: 330, y2: 206 },
  { id: "G", cls: "person", obj: 1, score: 0.71, x1: 80, y1: 50, x2: 154, y2: 217 },
  { id: "H", cls: "bicycle", obj: 3, score: 0.67, x1: 236, y1: 96, x2: 336, y2: 218 },
  { id: "I", cls: "person", obj: 0, score: 0.64, x1: 43, y1: 44, x2: 135, y2: 248 },
  { id: "J", cls: "person", obj: 2, score: 0.6, x1: 257, y1: 28, x2: 349, y2: 214 },
  { id: "K", cls: "person", obj: 1, score: 0.55, x1: 91, y1: 26, x2: 181, y2: 191 },
];
