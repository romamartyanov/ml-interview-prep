import { describe, expect, it } from "vitest";
import {
  ALL_ERRORS, CLASSES, HN, IGNORE, K4, NO_ERRORS, alphaStats, boundaryF, boundaryIoU, buildTree, chessDist, confusion,
  contour, fourK, innerBand, iouPerClass, lowres, maskIoU, meanIoU, overlapFactor, panoptic, pixelAccuracy, pqFromMatches,
  refine, refineAll, refineOnce, rng, segPrediction, segReport, segScene, tileStarts, tiles, tree, upsampleBilinear,
} from "./logic";

const CAR = CLASSES.indexOf("car"), POLE = CLASSES.indexOf("pole");

/** A W × H mask with an axis-aligned filled rectangle (inclusive bounds). */
function rectMask(W: number, H: number, x0: number, y0: number, x1: number, y1: number) {
  const m = new Uint8Array(W * H);
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) m[y * W + x] = 1;
  return m;
}

describe("semantic metrics", () => {
  // gt / pred over 8 pixels, 3 classes (checked by hand)
  const gt = [0, 0, 1, 1, 2, 2, 1, 0], pred = [0, 1, 1, 1, 2, 0, 1, 0];

  it("confusion matrix: rows = truth, columns = prediction", () => {
    expect(confusion(gt, pred, 3)).toEqual([[2, 1, 0], [0, 3, 0], [1, 0, 1]]);
  });

  it("IoU_c = TP / (TP + FP + FN), mIoU, pixel accuracy", () => {
    const cm = confusion(gt, pred, 3);
    const ious = iouPerClass(cm);
    expect(ious.map((c) => [c.tp, c.fp, c.fn])).toEqual([[2, 1, 1], [3, 1, 0], [1, 0, 1]]);
    expect(ious[0].iou).toBeCloseTo(0.5, 12); // 2 / (2 + 1 + 1)
    expect(ious[1].iou).toBeCloseTo(0.75, 12); // 3 / (3 + 1 + 0)
    expect(ious[2].iou).toBeCloseTo(0.5, 12); // 1 / (1 + 0 + 1)
    expect(meanIoU(cm)).toBeCloseTo(1.75 / 3, 12);
    expect(pixelAccuracy(cm)).toBeCloseTo(6 / 8, 12);
  });

  it("the ignore label (255) is skipped; a class absent from both is left out of the mean", () => {
    const cm = confusion([0, IGNORE, 1, IGNORE], [0, 1, 1, 0], 3);
    expect(cm).toEqual([[1, 0, 0], [0, 1, 0], [0, 0, 0]]);
    expect(Number.isNaN(iouPerClass(cm)[2].iou)).toBe(true);
    expect(meanIoU(cm)).toBe(1);
    expect(pixelAccuracy(cm)).toBe(1);
  });
});

describe("panoptic quality", () => {
  it("hand example: 2 TP with IoU 0.8 and 0.6, 1 FP, 1 FN", () => {
    const r = pqFromMatches([0.8, 0.6], 1, 1);
    expect(r.sq).toBeCloseTo(0.7, 12);
    expect(r.rq).toBeCloseTo(2 / 3, 12); // 2 / (2 + ½ + ½)
    expect(r.pq).toBeCloseTo(0.4667, 4);
    expect(r.pq).toBeCloseTo((0.8 + 0.6) / 3, 12); // PQ = ΣIoU / (TP + ½FP + ½FN)
  });

  it("merging two touching objects: semantic IoU stays 1, PQ drops through RQ", () => {
    // a 1 × 10 strip of class 1 (a thing): instance A = 6 px, instance B = 4 px; the prediction makes one instance
    const sem = new Array(10).fill(1), gi = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2], pi = new Array(10).fill(7);
    expect(iouPerClass(confusion(sem, sem, 2))[1].iou).toBe(1);
    const r = panoptic(sem, gi, sem, pi, 2, new Set([1]));
    expect(r.matches).toHaveLength(1);
    expect(r.matches[0].iou).toBeCloseTo(0.6, 12); // 6 / 10 > 0.5: matches A
    expect(r.missed.map((s) => s.area)).toEqual([4]); // B: IoU 4 / 10 ≤ 0.5, a false negative
    expect(r.perClass[1]).toMatchObject({ tp: 1, fp: 0, fn: 1 });
    expect(r.perClass[1].rq).toBeCloseTo(1 / 1.5, 12);
    expect(r.perClass[1].pq).toBeCloseTo(0.4, 12); // 0.6 × 2/3
    expect(r.perClass[0].present).toBe(false);
    expect(r.pq).toBeCloseTo(0.4, 12);
  });

  it("IoU must be strictly above 0.5; unmatched segments become FP and FN", () => {
    // stuff class 0 everywhere in the truth; the prediction paints half of it as stuff class 1
    const g = [0, 0, 0, 0], p = [0, 0, 1, 1], z = [0, 0, 0, 0];
    const r = panoptic(g, z, p, z, 2, new Set());
    expect(r.matches).toHaveLength(0); // IoU = 2 / 4 = 0.5 is not enough
    expect(r.perClass[0]).toMatchObject({ tp: 0, fn: 1, fp: 1 }); // the half-size class-0 segment is a FP too
    expect(r.perClass[1]).toMatchObject({ tp: 0, fn: 0, fp: 1 });
    expect(r.pq).toBe(0);
  });

  it("void pixels: removed from predicted segments; a mostly-void prediction is not a false positive", () => {
    const g = [0, 0, 0, IGNORE, IGNORE, IGNORE], p = [0, 0, 0, 0, 1, 1], z = new Array(6).fill(0);
    const r = panoptic(g, z, p, z, 2, new Set());
    expect(r.matches[0].iou).toBe(1); // the void pixel of the class-0 prediction does not count against it
    expect(r.extra).toHaveLength(0); // class-1 prediction lies entirely on void
    expect(r.pq).toBe(1);
  });
});

describe("toy street scene", () => {
  it("perfect prediction scores 1 everywhere", () => {
    const r = segReport(NO_ERRORS);
    expect(r.acc).toBe(1);
    expect(r.miou).toBe(1);
    expect(r.pan.pq).toBe(1);
    expect(r.pan.gtSegs).toHaveLength(5 + 4); // 5 stuff classes + 2 cars + 2 people
  });

  it("pixel accuracy stays high while the thin pole's IoU is poor", () => {
    const r = segReport({ ...NO_ERRORS, blur: true, pole: true });
    expect(r.acc).toBeGreaterThan(0.85);
    expect(r.ious[POLE].iou).toBe(0);
    expect(r.miou).toBeLessThan(r.acc - 0.1);
    expect(r.classPixels[POLE] / segScene().sem.length).toBeLessThan(0.02);
  });

  it("merging the two cars: car IoU unchanged, car PQ lower (RQ)", () => {
    const a = segReport({ ...NO_ERRORS, blur: true }), b = segReport({ ...NO_ERRORS, blur: true, merge: true });
    expect(b.ious[CAR].iou).toBe(a.ious[CAR].iou);
    expect(b.miou).toBe(a.miou);
    expect(b.pan.perClass[CAR].rq).toBeLessThan(a.pan.perClass[CAR].rq);
    expect(b.pan.perClass[CAR].pq).toBeLessThan(a.pan.perClass[CAR].pq);
    expect(b.pan.perClass[CAR]).toMatchObject({ tp: 1, fn: 1, fp: 0 }); // the merged mask still matches the bigger car
  });

  it("missing the small person: one FN for the person class", () => {
    const r = segReport(ALL_ERRORS);
    expect(r.pan.perClass[CLASSES.indexOf("person")].fn).toBe(1);
  });

  it("deterministic", () => {
    expect(segPrediction(ALL_ERRORS).sem).toEqual(segPrediction(ALL_ERRORS).sem);
    const a = rng(5), b = rng(5);
    expect([a(), a(), a()]).toEqual([b(), b(), b()]);
  });
});

describe("boundary metrics", () => {
  const W = 32;
  const G = rectMask(W, W, 6, 6, 25, 25); // 20 × 20 square

  it("inner band = mask minus the mask eroded d times (3 × 3 square)", () => {
    expect(chessDist(G, W)[6 * W + 6]).toBe(1);
    expect(chessDist(G, W)[15 * W + 15]).toBe(10);
    const band = innerBand(G, 2, W);
    expect(band.reduce((a, b) => a + b, 0)).toBe(400 - 16 * 16);
    expect(contour(G, W).reduce((a, b) => a + b, 0)).toBe(4 * 19);
  });

  it("identical masks: Boundary IoU = 1, boundary F = 1", () => {
    expect(boundaryIoU(G, G, 2, W)).toBe(1);
    expect(boundaryF(G, G, 2, W).f).toBe(1);
  });

  it("a one-pixel shift of a big square hurts Boundary IoU much more than mask IoU (hand-checked)", () => {
    const P = rectMask(W, W, 7, 6, 26, 25);
    expect(maskIoU(G, P)).toBeCloseTo(380 / 420, 12); // 0.905
    // bands: 144 px each; shared: 4 full rows × 19 + 16 rows × 2 columns = 108; union = 288 − 108 = 180
    expect(boundaryIoU(G, P, 2, W)).toBeCloseTo(108 / 180, 12); // 0.6
    expect(boundaryF(G, P, 2, W).f).toBe(1); // within the 2 px tolerance
    const P3 = rectMask(W, W, 9, 6, 28, 25);
    expect(boundaryF(G, P3, 2, W).f).toBeLessThan(1);
  });
});

describe("high-resolution tree", () => {
  const T = tree();

  it("drawing: thin twigs, partial pixels, deterministic", () => {
    expect(T.N).toBe(HN);
    expect(T.thinCount).toBeGreaterThan(1000);
    expect(T.partial).toBeGreaterThan(T.thinCount);
    const again = buildTree();
    expect(again.alpha).toEqual(T.alpha);
    expect(again.zoom).toEqual(T.zoom);
  });

  it("bilinear upsampling: identity at f = 1, constants stay constant", () => {
    const lo = Float64Array.from([0.1, 0.9, 0.4, 0.6]);
    expect(Array.from(upsampleBilinear(lo, 2, 1))).toEqual(Array.from(lo));
    expect(Array.from(upsampleBilinear(Float64Array.from([1, 1, 1, 1]), 2, 4)).every((v) => v === 1)).toBe(true);
    // align_corners = False: the first output pixel of a 2× upsample copies the edge sample, the next one is ¾·a + ¼·b
    const up = upsampleBilinear(Float64Array.from([0, 1, 0, 1]), 2, 2);
    expect(up[0]).toBe(0);
    expect(up[1]).toBeCloseTo(0.25, 12);
  });

  it("lowres(f = 1) equals the ground truth", () => {
    expect(lowres(1).mask).toEqual(T.gt);
    expect(lowres(1).ev).toMatchObject({ iou: 1, biou: 1, bf: 1, thinRecall: 1, errors: 0 });
  });

  it("thin-branch recall falls as the downscale factor grows; Boundary IoU falls faster than mask IoU", () => {
    const r = [2, 4, 8, 16].map((f) => lowres(f).ev);
    for (let i = 1; i < r.length; i++) {
      expect(r[i].thinRecall).toBeLessThan(r[i - 1].thinRecall);
      expect(r[i].biou).toBeLessThan(r[i - 1].biou);
    }
    expect(r[2].iou - r[2].biou).toBeGreaterThan(0.3); // f = 8: mask IoU hides the damage
  });

  it("refining every uncertain pixel at every step recovers the full-resolution mask", () => {
    for (const f of [2, 4, 8, 16]) expect(refineAll(f).mask).toEqual(T.gt);
  });

  it("refinement: more points → better; coarse-to-fine beats one round with the same budget", () => {
    const a = refine(8, 0.02).ev, b = refine(8, 0.08).ev;
    expect(b.biou).toBeGreaterThan(a.biou);
    expect(b.errors).toBeLessThan(a.errors);
    expect(refine(8, 0.08).ev.biou).toBeGreaterThan(refineOnce(8, 0.08).ev.biou);
    expect(refine(8, 0.08).k).toBe(3 * Math.round((0.08 * HN * HN) / 3));
  });

  it("tiles: overlap + Gaussian blending has no more seam errors than no overlap", () => {
    for (const t of [64, 128, 256]) {
      const none = tiles(t, 0, "average").ev.errors;
      expect(tiles(t, 0.25, "gaussian").ev.errors).toBeLessThanOrEqual(none);
      expect(tiles(t, 0.5, "gaussian").ev.errors).toBeLessThanOrEqual(none);
      expect(tiles(t, 0.5, "gaussian").ev.errors).toBeLessThanOrEqual(tiles(t, 0.5, "average").ev.errors);
    }
    expect(tiles(128, 0, "average").ev.errors).toBeGreaterThan(0);
  });

  it("tile layout and compute", () => {
    expect(tileStarts(512, 128, 0)).toEqual([0, 128, 256, 384]);
    expect(tileStarts(512, 128, 0.5)).toEqual([0, 64, 128, 192, 256, 320, 384]);
    expect(tiles(128, 0.5, "gaussian").processed).toBe(49 * 128 * 128); // 3.06× the image here (edges), 4× on a large one
    expect(overlapFactor(0.5)).toBe(4);
    expect(overlapFactor(0.25)).toBeCloseTo(16 / 9, 12);
  });

  it("soft alpha: the best hard mask still errs on every partial pixel", () => {
    const a = alphaStats();
    expect(a.partial).toBe(T.partial);
    expect(a.meanErrPartial).toBeGreaterThan(0);
    expect(a.maxErr).toBeLessThan(0.5); // 25 samples: α is never exactly 0.5
    expect(a.dropped).toBeGreaterThan(0);
  });
});

describe("4K estimate", () => {
  it("arithmetic", () => {
    expect(K4.W * K4.H).toBe(8_294_400);
    const full = fourK({ kind: "alpha" });
    expect(full.computeX).toBeCloseTo(8_294_400 / 262_144, 12); // ≈ 31.6× a 512 × 512 pass
    expect(full.bytes).toBe(8_294_400 * 4);
    const t = fourK({ kind: "tiles", T: 128, o: 0.5, blend: "gaussian" });
    expect(t.terms[0].bytes).toBe(19 * 8_294_400 * 4); // 630,374,400 B of fp32 logits for 19 classes
    expect(t.tiles).toBe(59 * 33);
    const lo = fourK({ kind: "lowres", f: 8 });
    expect(lo.pixels).toBe(480 * 270);
  });
});
