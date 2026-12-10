import { describe, expect, it } from "vitest";
import {
  SCENE, area, byScore, intersection, iou, iouParts, keptOrder, moveBox, nmsTrace, outcome, resizeBox, type Box,
} from "./logic";

const close = (a: number, b: number, eps = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(eps);
const box = (x1: number, y1: number, x2: number, y2: number): Box => ({ x1, y1, x2, y2 });
const hard = { threshold: 0.5, perClass: true, soft: false, cutoff: 0.35 };
const ids = (idx: number[]) => idx.map((i) => SCENE[i].id).join("");

describe("IoU", () => {
  it("matches the worked example: (0,0,4,4) vs (2,2,6,6) = 4 / 28", () => {
    const p = iouParts(box(0, 0, 4, 4), box(2, 2, 6, 6));
    expect([p.inter, p.areaA, p.areaB, p.union]).toEqual([4, 16, 16, 28]);
    close(p.iou, 4 / 28);
  });
  it("is 1 for identical boxes, 0 for disjoint or touching boxes", () => {
    expect(iou(box(1, 1, 3, 5), box(1, 1, 3, 5))).toBe(1);
    expect(iou(box(0, 0, 2, 2), box(5, 5, 6, 6))).toBe(0);
    expect(intersection(box(0, 0, 2, 2), box(2, 0, 4, 2))).toBeNull();
  });
  it("gives 0, not NaN, for zero-area boxes", () => {
    expect(iou(box(1, 1, 1, 1), box(1, 1, 1, 1))).toBe(0);
    expect(area(box(3, 3, 1, 5))).toBe(0);
  });
  it("is scale-invariant and symmetric", () => {
    const a = box(0, 0, 10, 10), b = box(5, 0, 15, 10);
    close(iou(a, b), 1 / 3);
    close(iou(box(0, 0, 100, 100), box(50, 0, 150, 100)), 1 / 3);
    close(iou(b, a), iou(a, b));
  });
  it("punishes a 1-pixel shift far more on a small box", () => {
    close(iou(box(0, 0, 10, 10), box(1, 0, 11, 10)), 90 / 110);
    close(iou(box(0, 0, 100, 100), box(1, 0, 101, 100)), 9900 / 10100);
  });
  it("GIoU equals IoU when one box encloses the other, goes negative when far apart", () => {
    const inside = iouParts(box(0, 0, 10, 10), box(2, 2, 6, 6));
    close(inside.giou, inside.iou);
    const far = iouParts(box(0, 0, 2, 2), box(8, 0, 10, 2)); // hull 20, union 8
    close(far.giou, 0 - (20 - 8) / 20);
    expect(far.giou).toBeLessThan(iouParts(box(0, 0, 2, 2), box(4, 0, 6, 2)).giou);
  });
});

describe("dragging", () => {
  const k = { w: 20, h: 12, min: 1, snap: 0.5 };
  it("moves with snapping and stays inside the frame", () => {
    expect(moveBox(box(2, 2, 6, 5), 1.2, -0.3, k)).toEqual(box(3, 1.5, 7, 4.5));
    expect(moveBox(box(2, 2, 6, 5), 100, -100, k)).toEqual(box(16, 0, 20, 3));
  });
  it("resizes one corner and keeps a minimum size", () => {
    expect(resizeBox(box(2, 2, 6, 5), "se", 8.2, 7.9, k)).toEqual(box(2, 2, 8, 8));
    expect(resizeBox(box(2, 2, 6, 5), "nw", 10, 10, k)).toEqual(box(5, 4, 6, 5));
    expect(resizeBox(box(2, 2, 6, 5), "ne", 30, -4, k)).toEqual(box(2, 0, 20, 5));
  });
});

describe("NMS trace on the scene", () => {
  it("sorts by score, then alternates pick / suppress, and ends with done", () => {
    const tr = nmsTrace(SCENE, hard);
    expect(tr[0].kind).toBe("sorted");
    expect(tr.at(-1)!.kind).toBe("done");
    expect(tr.slice(1, -1).map((s) => s.kind)).toEqual(["pick", "suppress", "pick", "suppress", "pick", "suppress", "pick", "suppress"]);
    expect(ids(byScore(SCENE.map((c) => c.score)))).toBe("ABCDEFGHIJK");
  });
  it("default (per class, 0.5) keeps one box per object", () => {
    const done = nmsTrace(SCENE, hard).at(-1)!;
    expect(ids(keptOrder(done))).toBe("ABCD");
    expect(outcome(SCENE, done)).toEqual({ kept: 4, found: 4, objects: 4, duplicates: 0 });
  });
  it("suppresses only when IoU > threshold (strict)", () => {
    const tr = nmsTrace(SCENE, hard);
    for (const s of tr) for (const c of s.compared) expect(c.hit).toBe(c.iou > 0.5);
  });
  it("a too-low threshold merges the two people standing close", () => {
    const o = outcome(SCENE, nmsTrace(SCENE, { ...hard, threshold: 0.2 }).at(-1)!);
    expect(o.found).toBe(3);
  });
  it("a too-high threshold leaves duplicates", () => {
    const o = outcome(SCENE, nmsTrace(SCENE, { ...hard, threshold: 0.9 }).at(-1)!);
    expect(o).toMatchObject({ found: 4, duplicates: 7 });
  });
  it("class-agnostic NMS lets the rider remove the bicycle; per-class does not", () => {
    const agn = nmsTrace(SCENE, { ...hard, perClass: false }).at(-1)!;
    expect(ids(keptOrder(agn))).toBe("ABC");
    expect(outcome(SCENE, agn).found).toBe(3);
  });
  it("Soft-NMS keeps the crowded objects that hard NMS loses at a low threshold", () => {
    const opts = { ...hard, threshold: 0.2, perClass: false };
    expect(outcome(SCENE, nmsTrace(SCENE, opts).at(-1)!).found).toBe(2);
    const soft = nmsTrace(SCENE, { ...opts, soft: true });
    expect(outcome(SCENE, soft.at(-1)!)).toMatchObject({ found: 4, duplicates: 0 });
    // linear decay: C overlaps A with IoU ≈ 0.32, so 0.88 → 0.88 × (1 − IoU)
    const s = soft.find((x) => x.kind === "suppress" && SCENE[x.current!].id === "A")!;
    const c = s.compared.find((x) => SCENE[x.idx].id === "C")!;
    close(s.scores[c.idx], 0.88 * (1 - c.iou));
  });
  it("hard NMS never changes scores", () => {
    for (const s of nmsTrace(SCENE, hard)) expect(s.scores).toEqual(SCENE.map((c) => c.score));
  });
});
