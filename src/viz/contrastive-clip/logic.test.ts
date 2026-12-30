import { describe, expect, it } from "vitest";
import { clipLoss, cosineMatrix, hardestNegative, l2normalize, softmaxCols, softmaxRows, TOY } from "./logic";

describe("contrastive-clip logic", () => {
  it("l2normalize gives unit norm", () => {
    for (const v of [...TOY.img, ...TOY.txt, [3, 4]]) expect(Math.hypot(...l2normalize(v))).toBeCloseTo(1, 12);
    expect(l2normalize([3, 4])).toEqual([0.6, 0.8]);
  });

  it("toy batch: diagonal is the row and column max, dog/puppy is the close negative", () => {
    const s = cosineMatrix(TOY.img, TOY.txt);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) {
      expect(s[i][i]).toBeGreaterThan(s[i][j]);
      expect(s[j][j]).toBeGreaterThan(s[i][j]);
    }
    expect(s[1][0]).toBeGreaterThan(0.9);
    const l = clipLoss(s, 0.07);
    expect(l.accI2t).toBe(1);
    expect(l.accT2i).toBe(1);
  });

  it("orthogonal matched pairs: loss → 0 as τ → small", () => {
    const I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const s = cosineMatrix(I, I);
    expect(clipLoss(s, 1).sym).toBeGreaterThan(0.5);
    expect(clipLoss(s, 0.01).sym).toBeLessThan(1e-30);
  });

  it("uniform logits give ln N", () => {
    const s = Array.from({ length: 4 }, () => [0.3, 0.3, 0.3, 0.3]);
    const l = clipLoss(s, 0.07);
    expect(l.i2t).toBeCloseTo(Math.log(4), 12);
    expect(l.t2i).toBeCloseTo(Math.log(4), 12);
  });

  it("symmetric loss is the average of the two directions", () => {
    const s = [[0.9, 0.2, 0.1], [0.8, 0.7, 0.0], [0.1, 0.3, 0.6]];
    const l = clipLoss(s, 0.1);
    expect(l.i2t).not.toBeCloseTo(l.t2i, 3);
    expect(l.sym).toBeCloseTo((l.i2t + l.t2i) / 2, 12);
  });

  it("hand-checked 2×2 example", () => {
    // sim = I, τ = 1: each row CE = −log(e/(e+1)) = log(1 + e^−1) ≈ 0.31326
    const s = [[1, 0], [0, 1]];
    const l = clipLoss(s, 1);
    expect(l.i2t).toBeCloseTo(Math.log(1 + Math.exp(-1)), 12);
    expect(l.i2t).toBeCloseTo(0.31326, 5);
    expect(l.sym).toBeCloseTo(l.i2t, 12);
    // asymmetric: sim = [[1, 0.5], [0, 1]], τ = 1
    const a = [[1, 0.5], [0, 1]];
    const la = clipLoss(a, 1);
    const r0 = Math.log(Math.E + Math.exp(0.5)) - 1, r1 = Math.log(1 + Math.E) - 1;
    const c0 = Math.log(Math.E + 1) - 1, c1 = Math.log(Math.exp(0.5) + Math.E) - 1;
    expect(la.i2t).toBeCloseTo((r0 + r1) / 2, 12);
    expect(la.t2i).toBeCloseTo((c0 + c1) / 2, 12);
  });

  it("softmax rows/cols sum to 1 in their direction", () => {
    const s = cosineMatrix(TOY.img, TOY.txt);
    for (const r of softmaxRows(s, 0.07)) expect(r.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    const c = softmaxCols(s, 0.07);
    for (let j = 0; j < 4; j++) expect(c.reduce((a, r) => a + r[j], 0)).toBeCloseTo(1, 12);
  });

  it("τ never changes top-1 accuracy; large τ pushes the loss towards ln N", () => {
    const s = cosineMatrix(TOY.img, TOY.txt);
    for (const tau of [0.01, 0.07, 0.3, 1]) {
      expect(clipLoss(s, tau).accI2t).toBe(1);
      expect(clipLoss(s, tau).accT2i).toBe(1);
    }
    expect(clipLoss(s, 1e4).sym).toBeCloseTo(Math.log(4), 3);
    // loss decreases monotonically as τ shrinks when every positive is the max
    const taus = [1, 0.5, 0.2, 0.07, 0.03, 0.01];
    const ls = taus.map((tau) => clipLoss(s, tau).sym);
    for (let k = 1; k < ls.length; k++) expect(ls[k]).toBeLessThan(ls[k - 1]);
  });

  it("a negative scored above the positive costs ≈ margin/τ", () => {
    const s = [[0.5, 0.6], [0.0, 1.0]]; // image 0 prefers the wrong text by 0.1
    const tau = 0.01;
    const rowTerm0 = Math.log(Math.exp(0.5 / tau) + Math.exp(0.6 / tau)) - 0.5 / tau;
    expect(rowTerm0).toBeCloseTo(10, 3);
    expect(clipLoss(s, tau).accI2t).toBe(0.5);
  });

  it("gradient w.r.t. a negative similarity is p_ij/(τN) — matches finite differences", () => {
    const s = cosineMatrix(TOY.img, TOY.txt);
    const tau = 0.07, h = 1e-6, N = 4;
    const P = softmaxRows(s, tau);
    for (const [i, j] of [[1, 0], [0, 1], [2, 3]]) {
      const sp = s.map((r) => [...r]); sp[i][j] += h;
      const sm = s.map((r) => [...r]); sm[i][j] -= h;
      const g = (clipLoss(sp, tau).i2t - clipLoss(sm, tau).i2t) / (2 * h);
      expect(g).toBeCloseTo(P[i][j] / (tau * N), 5);
    }
  });

  it("hardestNegative: dog/puppy is the hard pair; share sharpens as τ drops", () => {
    const s = cosineMatrix(TOY.img, TOY.txt);
    const at = (tau: number) => hardestNegative(softmaxRows(s, tau)[1], 1);
    expect(at(0.07).index).toBe(0);
    expect(at(0.01).share).toBeGreaterThan(0.99);
    expect(at(1).share).toBeLessThan(0.6);
    expect(at(0.01).share).toBeGreaterThan(at(0.07).share);
    expect(at(0.07).share).toBeGreaterThan(at(1).share);
    expect(hardestNegative([0.5, 0.3, 0.2], 0)).toEqual({ index: 1, p: 0.3, share: 0.6 });
  });
});
