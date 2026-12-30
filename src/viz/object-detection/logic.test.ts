import { describe, expect, it } from "vitest";
import {
  ANCHOR_SCENE, DETR_GT, DETR_PRED, IMG, NO_OBJ, anchorCount, bruteForceAssign, ce, costMatrix, costParts, decode, detrMatch,
  encode, generateAnchors, greedyAssign, hungarian, iou, matchAnchors, oneToManyObjects, oneToManyTargets, oneToOneObjects, oneToOneTargets,
  positivesPerObject, totalCost,
} from "./logic";

describe("anchors", () => {
  it("one anchor: centre of the cell, area = size²", () => {
    const [a] = generateAnchors(1, 1, 16, [32], [1]);
    expect([a.x1, a.y1, a.x2, a.y2]).toEqual([-8, -8, 24, 24]);
    const [b] = generateAnchors(1, 1, 16, [32], [2]);
    expect(b.w).toBeCloseTo(32 / Math.SQRT2, 12); // 22.63
    expect(b.h).toBeCloseTo(32 * Math.SQRT2, 12); // 45.25, ratio = h / w = 2
    expect(b.w * b.h).toBeCloseTo(1024, 9);
  });

  it("order: row, column, size, ratio", () => {
    const A = generateAnchors(2, 3, 10, [10, 20], [0.5, 1]);
    expect(A.length).toBe(2 * 3 * 2 * 2);
    const k = ((1 * 3 + 2) * 2 + 1) * 2 + 1; // i = 1, j = 2, size 20, ratio 1
    expect(k).toBe(23);
    expect(A[23]).toMatchObject({ i: 1, j: 2, size: 20, ratio: 1, cx: 25, cy: 15 });
    expect(A[1]).toMatchObject({ i: 0, j: 0, size: 10, ratio: 1 });
    expect(A[2]).toMatchObject({ i: 0, j: 0, size: 20, ratio: 0.5 });
  });

  it("anchor count per image", () => {
    expect(anchorCount(640, 32, 3, 3)).toBe(3600);
    expect(anchorCount(IMG, 32, 3, 3)).toBe(576);
    expect(generateAnchors(IMG / 16, IMG / 16, 16, [32, 64, 128], [0.5, 1, 2]).length).toBe(anchorCount(IMG, 16, 3, 3));
  });

  it("encode matches the worked example on the page", () => {
    const d = encode({ x1: 0, y1: 0, x2: 64, y2: 64 }, { x1: 24, y1: 20, x2: 104, y2: 60 });
    expect(d.dx).toBeCloseTo(0.5, 12);   // (64 − 32) / 64
    expect(d.dy).toBeCloseTo(0.125, 12); // (40 − 32) / 64
    expect(d.dw).toBeCloseTo(Math.log(1.25), 12);  // 0.2231
    expect(d.dh).toBeCloseTo(Math.log(0.625), 12); // −0.4700
    expect(d.dw).toBeCloseTo(0.2231, 4);
    expect(d.dh).toBeCloseTo(-0.47, 4);
  });

  it("decode inverts encode", () => {
    const anchors = generateAnchors(3, 3, 32, [32, 64], [0.5, 1, 2]);
    for (const a of anchors) {
      const g = { x1: a.x1 + 7, y1: a.y1 - 3, x2: a.x2 + 20, y2: a.y2 + 5 };
      const b = decode(a, encode(a, g));
      expect(b.x1).toBeCloseTo(g.x1, 9); expect(b.y1).toBeCloseTo(g.y1, 9);
      expect(b.x2).toBeCloseTo(g.x2, 9); expect(b.y2).toBeCloseTo(g.y2, 9);
    }
    expect(decode({ x1: 0, y1: 0, x2: 10, y2: 10 }, { dx: 0, dy: 0, dw: 0, dh: 0 })).toEqual({ x1: 0, y1: 0, x2: 10, y2: 10 });
  });
});

describe("anchor matching", () => {
  const anchors = [{ x1: 0, y1: 0, x2: 10, y2: 10 }, { x1: 5, y1: 0, x2: 15, y2: 10 }, { x1: 20, y1: 20, x2: 30, y2: 30 }];
  const gt = [{ x1: 0, y1: 0, x2: 10, y2: 10 }];

  it("positive / ignored / negative by the anchor's best IoU", () => {
    expect(iou(anchors[1], gt[0])).toBeCloseTo(1 / 3, 12); // 50 / 150
    expect(matchAnchors(anchors, gt, 0.5, 0.4).labels).toEqual([1, 0, 0]);
    expect(matchAnchors(anchors, gt, 0.5, 0.3).labels).toEqual([1, -1, 0]);
    expect(matchAnchors(anchors, gt, 0.5, 0.3).matched).toEqual([0, -1, -1]);
  });

  it("threshold boundaries: IoU = pos is positive, IoU = neg is ignored", () => {
    const a = [{ x1: 0, y1: 0, x2: 2, y2: 1 }];
    const g = [{ x1: 0, y1: 0, x2: 1, y2: 1 }]; // IoU exactly 0.5
    expect(matchAnchors(a, g, 0.5, 0.3, false).labels).toEqual([1]);
    expect(matchAnchors(a, g, 0.6, 0.5, false).labels).toEqual([-1]);
    expect(matchAnchors(a, g, 0.7, 0.6, false).labels).toEqual([0]);
  });

  it("no ground truth: every anchor is negative", () => {
    const m = matchAnchors(anchors, [], 0.5, 0.4);
    expect(m.labels).toEqual([0, 0, 0]);
    expect(m.matched).toEqual([-1, -1, -1]);
  });

  it("best-anchor rule rescues a small object", () => {
    const small = [{ x1: 2, y1: 2, x2: 5, y2: 5 }]; // IoU 9 / 100 with anchor 0
    expect(matchAnchors(anchors, small, 0.5, 0.4, false).labels).toEqual([0, 0, 0]);
    const m = matchAnchors(anchors, small, 0.5, 0.4, true);
    expect(m.labels).toEqual([1, 0, 0]);
    expect(m.matched).toEqual([0, -1, -1]);
    expect(m.forced).toEqual([true, false, false]);
  });

  it("toy scene defaults: the ball gets exactly one positive, only from the rule", () => {
    const A = generateAnchors(IMG / 32, IMG / 32, 32, [32, 64, 128], [0.5, 1, 2]);
    const gts = ANCHOR_SCENE.map((s) => s.box);
    const ball = ANCHOR_SCENE.findIndex((s) => s.cls === "ball");
    const m = matchAnchors(A, gts, 0.5, 0.4, true);
    const ballPos = m.matched.map((g, k) => (g === ball ? k : -1)).filter((k) => k >= 0);
    expect(ballPos.length).toBe(1);
    expect(m.forced[ballPos[0]]).toBe(true);
    expect(Math.max(...A.map((a) => iou(a, gts[ball])))).toBeLessThan(0.4);
    const off = matchAnchors(A, gts, 0.5, 0.4, false);
    expect(off.matched.filter((g) => g === ball).length).toBe(0);
    // every object has at least one positive with the rule on
    gts.forEach((_, g) => expect(m.matched.filter((x) => x === g).length).toBeGreaterThan(0));
  });
});

describe("DETR matching", () => {
  it("hungarian equals brute force on random matrices", () => {
    let seed = 7;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (const [n, m] of [[1, 5], [3, 6], [4, 4], [3, 3], [2, 7]]) {
      for (let r = 0; r < 30; r++) {
        const c = Array.from({ length: n }, () => Array.from({ length: m }, () => Math.round(rnd() * 200 - 100) / 10));
        const h = hungarian(c);
        expect(new Set(h).size).toBe(n);
        const tot = h.reduce((s, j, i) => s + c[i][j], 0);
        expect(tot).toBeCloseTo(bruteForceAssign(c).total, 9);
      }
    }
    expect(hungarian([])).toEqual([]);
  });

  it("cost of the good dog box, by hand", () => {
    const c = costParts(DETR_PRED[4], DETR_GT[2]);
    expect(c.l1).toBeCloseTo(0.04, 12);
    // inter 0.235 × 0.185, union 0.0475 + 0.048 − inter, hull 0.255 × 0.205
    const inter = 0.235 * 0.185, union = 0.0475 + 0.048 - inter, hull = 0.255 * 0.205;
    expect(c.giou).toBeCloseTo(inter / union - (hull - union) / hull, 12);
    expect(c.total).toBeCloseTo(-0.86 + 5 * 0.04 - 2 * c.giou, 12);
    expect(c.total).toBeCloseTo(-2.32, 2);
  });

  it("toy: Hungarian beats the greedy cheapest-cell-first assignment", () => {
    const C = costMatrix(DETR_PRED, DETR_GT);
    const h = detrMatch(DETR_PRED, DETR_GT);
    const g = greedyAssign(C);
    expect(h).toEqual([1, 0, 4]); // A ← P2, B ← P1, dog ← P5
    expect(g).toEqual([0, 2, 4]); // A ← P1 (cheapest cell), then B is left with the weak P3
    expect(totalCost(C, h)).toBeLessThan(totalCost(C, g) - 0.5);
    const bf = bruteForceAssign(DETR_GT.map((_, k) => C.map((r) => r[k])));
    expect(bf.cols).toEqual(h);
  });

  it("toy: one-to-one sends the duplicate to 'no object', one-to-many keeps it positive", () => {
    const h = detrMatch(DETR_PRED, DETR_GT);
    const one = oneToOneTargets(DETR_PRED.length, DETR_GT, h);
    const many = oneToManyTargets(DETR_PRED, DETR_GT, 0.5);
    expect(one).toEqual([0, 0, NO_OBJ, NO_OBJ, 1, NO_OBJ]);
    expect(many).toEqual([0, 0, NO_OBJ, NO_OBJ, 1, 1]);
    // positives per object: A, B, dog
    expect(positivesPerObject(oneToOneObjects(DETR_PRED.length, h), 3)).toEqual([1, 1, 1]);
    expect(oneToOneObjects(DETR_PRED.length, h)).toEqual([1, 0, -1, -1, 2, -1]);
    expect(oneToManyObjects(DETR_PRED, DETR_GT, 0.5)).toEqual([0, 0, -1, -1, 2, 2]);
    expect(positivesPerObject(oneToManyObjects(DETR_PRED, DETR_GT, 0.5), 3)).toEqual([2, 0, 2]);
    expect(ce(DETR_PRED[5], NO_OBJ)).toBeCloseTo(-Math.log(0.24), 12); // 1.43
    expect(ce(DETR_PRED[5], 1)).toBeCloseTo(-Math.log(0.74), 12);      // 0.30
    for (const p of DETR_PRED) expect(p.p.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 12);
  });
});
