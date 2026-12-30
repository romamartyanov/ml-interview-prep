import { describe, expect, it } from "vitest";
import {
  CLS1_SEED, CLS1_TRAIN, CLS_SEED, CLS_TEST, CLS_TRAIN, DEPTHS, LRS, MAX_TREES, REG_SEED, REG_TRAIN, allNodes, bestSplit,
  bestSplit1D, boost, depthCurve, fitRegTree, growTree, impurity, leaves, logLoss, lossCurve, make1D, makeClsData, mse,
  newtonLeaves, predictReg, predictTree, regLeaves, residuals, rng, scoreAt, sigmoid, treeAccuracy, type Pt,
} from "./logic";

describe("impurity", () => {
  it("Gini and entropy by hand", () => {
    expect(impurity(5, 5, "gini")).toBeCloseTo(0.5, 12);
    expect(impurity(5, 5, "entropy")).toBeCloseTo(1, 12);
    // 4 vs 1: Gini 1 − 0.8² − 0.2² = 0.32; entropy −0.8 log2 0.8 − 0.2 log2 0.2 ≈ 0.7219
    expect(impurity(1, 4, "gini")).toBeCloseTo(0.32, 12);
    expect(impurity(1, 4, "entropy")).toBeCloseTo(0.721928, 6);
    expect(impurity(0, 7, "gini")).toBe(0);
    expect(impurity(7, 0, "entropy")).toBe(0);
  });

  it("the page's worked example: 10 points 5/5 split into 4/1 and 1/4", () => {
    // Gini gain = 0.5 − 0.32 = 0.18; information gain = 1 − 0.7219 = 0.278
    const gain = (crit: "gini" | "entropy") => impurity(5, 5, crit) - 0.5 * impurity(1, 4, crit) - 0.5 * impurity(4, 1, crit);
    expect(gain("gini")).toBeCloseTo(0.18, 12);
    expect(gain("entropy")).toBeCloseTo(0.278072, 6);
    // a worse split, 3/2 and 2/3, gains far less: Gini 0.5 − 0.48 = 0.02
    expect(impurity(5, 5, "gini") - impurity(2, 3, "gini")).toBeCloseTo(0.02, 12);
    // and on points laid out that way, bestSplit finds the cut between the two groups
    const pts: Pt[] = [
      ...[0.1, 0.2, 0.3, 0.4, 0.45].map((x, i) => ({ x, y: i === 4 ? 0.9 : 0.5, c: (i === 4 ? 0 : 1) as 0 | 1 })),
      ...[0.55, 0.6, 0.7, 0.8, 0.9].map((x, i) => ({ x, y: i === 0 ? 0.9 : 0.1, c: (i === 0 ? 1 : 0) as 0 | 1 })),
    ];
    const g = bestSplit(pts, "gini")!;
    expect(g.gain).toBeGreaterThanOrEqual(0.18 - 1e-12);
  });
});

describe("tree split explorer", () => {
  const train = makeClsData(CLS_SEED, CLS_TRAIN);
  const test = makeClsData(CLS_SEED + 1000, CLS_TEST);

  it("bestSplit matches a brute-force search over every midpoint", () => {
    const r = rng(9);
    const pts: Pt[] = Array.from({ length: 30 }, () => ({ x: r(), y: r(), c: r() < 0.5 ? 1 : 0 }) as Pt);
    for (const crit of ["gini", "entropy"] as const) {
      const n = pts.length, n1 = pts.reduce((s, p) => s + p.c, 0);
      let bestGain = -1;
      for (const f of [0, 1]) {
        const vals = [...new Set(pts.map((p) => (f === 0 ? p.x : p.y)))].sort((a, b) => a - b);
        for (let i = 0; i < vals.length - 1; i++) {
          const thr = (vals[i] + vals[i + 1]) / 2;
          const L = pts.filter((p) => (f === 0 ? p.x : p.y) <= thr);
          const l1 = L.reduce((s, p) => s + p.c, 0), nl = L.length, nr = n - nl;
          const g = impurity(n - n1, n1, crit) - (nl / n) * impurity(nl - l1, l1, crit) - (nr / n) * impurity(nr - (n1 - l1), n1 - l1, crit);
          bestGain = Math.max(bestGain, g);
        }
      }
      expect(bestSplit(pts, crit)!.gain).toBeCloseTo(bestGain, 12);
    }
  });

  it("growing one level deeper keeps every split of the shallower tree (greedy)", () => {
    for (let d = 1; d < 8; d++) {
      const a = allNodes(growTree(train, d, "gini")).filter((t) => t.split);
      const b = new Map(allNodes(growTree(train, d + 1, "gini")).map((t) => [t.id, t]));
      for (const t of a) {
        expect(b.get(t.id)!.split).toEqual(t.split);
      }
    }
  });

  it("each child's impurity, weighted, sums to less than the parent's", () => {
    for (const t of allNodes(growTree(train, 6, "gini")).filter((x) => x.split)) {
      const n = t.n0 + t.n1, L = t.left!, R = t.right!;
      const w = ((L.n0 + L.n1) / n) * L.imp + ((R.n0 + R.n1) / n) * R.imp;
      expect(t.imp - w).toBeCloseTo(t.split!.gain, 12);
      expect(w).toBeLessThan(t.imp);
    }
  });

  it("leaf boxes tile the unit square and predictions follow the boxes", () => {
    const tree = growTree(train, 5, "gini");
    const area = leaves(tree).reduce((s, l) => s + (l.box[1] - l.box[0]) * (l.box[3] - l.box[2]), 0);
    expect(area).toBeCloseTo(1, 12);
    for (const l of leaves(tree)) {
      const cx = (l.box[0] + l.box[1]) / 2, cy = (l.box[2] + l.box[3]) / 2;
      expect(predictTree(tree, cx, cy)).toBe(l.pred);
    }
  });

  it("a deep tree fits the training set perfectly but test accuracy falls (the numbers in the caption)", () => {
    const c = depthCurve(train, test, "gini");
    expect(c[0].leaves).toBe(1);
    expect(c[1].leaves).toBe(2);
    expect(+(c[1].test * 100).toFixed(1)).toBe(81.4);
    expect(+(c[3].train * 100).toFixed(1)).toBe(91.7);
    expect(+(c[3].test * 100).toFixed(1)).toBe(88.1);
    expect(c[3].leaves).toBe(8);
    expect(c[8].train).toBe(1);
    expect(+(c[8].test * 100).toFixed(1)).toBe(80.7);
    expect(c[8].leaves).toBe(23);
    // best test accuracy is at depth 3, below the 90% ceiling set by 10% label noise
    const best = c.reduce((a, b) => (b.test > a.test ? b : a));
    expect(best.d).toBe(3);
    expect(best.test).toBeLessThan(0.9);
    // training accuracy never falls as the tree grows
    for (let d = 1; d < c.length; d++) expect(c[d].train).toBeGreaterThanOrEqual(c[d - 1].train);
    expect(treeAccuracy(growTree(train, 8, "gini"), train)).toBe(1);
  });
});

describe("1D regression tree", () => {
  it("bestSplit1D by hand: y = 1, 2, 3, 10, 11, 12 splits between 3 and 10 with gain 121.5", () => {
    const xs = [1, 2, 3, 4, 5, 6], ys = [1, 2, 3, 10, 11, 12];
    const s = bestSplit1D(xs, ys)!;
    expect(s.thr).toBe(3.5);
    // parent SSE: mean 6.5 → 2 × (5.5² + 4.5² + 3.5²) = 125.5; children 2 + 2 = 4
    expect(s.gain).toBeCloseTo(121.5, 10);
  });

  it("bestSplit1D matches brute force on random data and works on unsorted x", () => {
    const r = rng(2);
    const xs = Array.from({ length: 25 }, () => r()), ys = xs.map(() => r() * 4 - 2);
    const sse = (v: number[]) => { const m = v.reduce((a, b) => a + b, 0) / v.length; return v.reduce((a, b) => a + (b - m) ** 2, 0); };
    const sorted = [...xs].sort((a, b) => a - b);
    let best = -Infinity, bestThr = NaN;
    for (let i = 0; i < sorted.length - 1; i++) {
      const thr = (sorted[i] + sorted[i + 1]) / 2;
      const L = ys.filter((_, k) => xs[k] <= thr), R = ys.filter((_, k) => xs[k] > thr);
      const g = sse(ys) - sse(L) - sse(R);
      if (g > best + 1e-12) { best = g; bestThr = thr; }
    }
    const s = bestSplit1D(xs, ys)!;
    expect(s.gain).toBeCloseTo(best, 10);
    expect(s.thr).toBe(bestThr);
  });

  it("a depth-d tree has at most 2^d leaves, and leaf values are leaf means", () => {
    const { x, y } = make1D("reg", REG_SEED, REG_TRAIN);
    for (const d of [1, 2, 3]) {
      const t = fitRegTree(x, y, d);
      expect(regLeaves(t).length).toBeLessThanOrEqual(2 ** d);
      const total = regLeaves(t).reduce((s, l) => s + l.n * l.value, 0);
      expect(total).toBeCloseTo(y.reduce((a, b) => a + b, 0), 10); // means × counts add back to Σy
    }
  });
});

describe("gradient boosting, squared error", () => {
  const tr = make1D("reg", REG_SEED, REG_TRAIN);
  const te = make1D("reg", REG_SEED + 100, 400);

  it("hand example: x = 1…4, y = 1, 2, 6, 7, one stump with η = 0.5", () => {
    const run = boost([1, 2, 3, 4], [1, 2, 6, 7], 1, 0.5, 1, "reg");
    expect(run.f0).toBe(4); // mean
    // residuals −3, −2, 2, 3 → split at 2.5, leaf means −2.5 and 2.5 → F = 4 ∓ 1.25
    expect(run.trees[0].thr).toBe(2.5);
    const F = [1, 2, 3, 4].map((x) => scoreAt(run, 1, x));
    expect(F).toEqual([2.75, 2.75, 5.25, 5.25]);
    expect(mse([1, 2, 6, 7], [4, 4, 4, 4])).toBe(6.5);
    expect(mse([1, 2, 6, 7], F)).toBe(1.8125);
  });

  it("pseudo-residuals are y − F_m, and each tree was fitted to exactly those", () => {
    const run = boost(tr.x, tr.y, 30, 0.3, 2, "reg");
    for (const m of [0, 1, 5, 29]) {
      const F = tr.x.map((x) => scoreAt(run, m, x));
      const r = residuals(tr.y, F, "reg");
      r.forEach((v, i) => expect(v).toBeCloseTo(tr.y[i] - F[i], 12));
      const refit = fitRegTree(tr.x, r, 2);
      tr.x.forEach((x) => expect(predictReg(run.trees[m], x)).toBeCloseTo(predictReg(refit, x), 9));
    }
  });

  it("with η = 1, the first tree's prediction equals a regression tree fitted to y itself", () => {
    for (const d of DEPTHS) {
      const run = boost(tr.x, tr.y, 1, 1, d, "reg");
      const direct = fitRegTree(tr.x, tr.y, d);
      for (const x of [...tr.x, 0.013, 0.5, 0.987]) expect(scoreAt(run, 1, x)).toBeCloseTo(predictReg(direct, x), 9);
    }
  });

  it("training MSE never increases, for every η and depth in the sliders", () => {
    for (const lr of LRS) for (const d of DEPTHS) {
      const c = lossCurve(boost(tr.x, tr.y, MAX_TREES, lr, d, "reg"), tr, te);
      for (let m = 1; m < c.length; m++) expect(c[m].train).toBeLessThanOrEqual(c[m - 1].train + 1e-12);
    }
  });

  it("the numbers in the caption (seeded toy data)", () => {
    const c = lossCurve(boost(tr.x, tr.y, MAX_TREES, 0.3, 2, "reg"), tr, te);
    expect(+c[0].test.toFixed(3)).toBe(0.516);
    const best = c.reduce((a, b) => (b.test < a.test ? b : a));
    expect(best.m).toBe(9);
    expect(+best.test.toFixed(3)).toBe(0.132);
    expect(+c[200].test.toFixed(3)).toBe(0.175);
    expect(c[200].train).toBeLessThan(0.001);
    const slow = lossCurve(boost(tr.x, tr.y, MAX_TREES, 0.05, 1, "reg"), tr, te);
    expect(+slow[200].test.toFixed(3)).toBe(0.14);
    const fast = lossCurve(boost(tr.x, tr.y, MAX_TREES, 1, 3, "reg"), tr, te);
    expect(+fast[1].train.toFixed(3)).toBe(0.054);
    expect(+fast[200].test.toFixed(3)).toBe(0.175);
  });
});

describe("gradient boosting, log-loss", () => {
  it("F0 is the log-odds of the base rate, and pseudo-residuals are y − p", () => {
    const ys = [0, 1, 1, 1];
    const run = boost([1, 2, 3, 4], ys, 1, 0.1, 1, "cls");
    expect(run.f0).toBeCloseTo(Math.log(3), 12);
    const r = residuals(ys, ys.map(() => run.f0), "cls");
    expect(r[0]).toBeCloseTo(-0.75, 12);
    expect(r[1]).toBeCloseTo(0.25, 12);
  });

  it("Newton leaf value = Σ(y − p) / (Σ p(1 − p) + λ): the page's example", () => {
    // y = 0, 0, 1, 1 at p = 0.5: right leaf G = Σ(y − p) = 1, H = 2 × 0.25 = 0.5
    const t = fitRegTree([1, 2, 3, 4], [-0.5, -0.5, 0.5, 0.5], 1);
    const g = [-0.5, -0.5, 0.5, 0.5], h = [0.25, 0.25, 0.25, 0.25];
    const plain = newtonLeaves(t, [1, 2, 3, 4], g, h, 0);
    expect(regLeaves(plain).map((l) => l.value)).toEqual([-2, 2]);
    const reg = newtonLeaves(t, [1, 2, 3, 4], g, h, 1);
    expect(regLeaves(reg)[1].value).toBeCloseTo(1 / 1.5, 12);
    // with η = 0.1 the right points move from logit 0 to 0.2 / 3 … plain: σ(0.2) ≈ 0.5498
    expect(sigmoid(0.1 * 2)).toBeCloseTo(0.549834, 6);
  });

  it("the log-loss matches the naive formula and training loss falls on the toy data", () => {
    const ys = [0, 1, 1], z = [-0.3, 0.2, 2];
    const naive = -ys.reduce((s, y, i) => s + y * Math.log(sigmoid(z[i])) + (1 - y) * Math.log(1 - sigmoid(z[i])), 0) / 3;
    expect(logLoss(ys, z)).toBeCloseTo(naive, 12);
    const tr = make1D("cls", CLS1_SEED, CLS1_TRAIN), te = make1D("cls", CLS1_SEED + 100, 600);
    for (const lr of LRS) for (const d of DEPTHS) {
      const c = lossCurve(boost(tr.x, tr.y, MAX_TREES, lr, d, "cls"), tr, te);
      for (let m = 1; m < c.length; m++) expect(c[m].train).toBeLessThanOrEqual(c[m - 1].train + 1e-12);
      expect(c[0].train).toBeCloseTo(Math.log(2), 2); // balanced toy: base log-loss ≈ ln 2
    }
    const c = lossCurve(boost(tr.x, tr.y, MAX_TREES, 0.3, 2, "cls"), tr, te);
    const best = c.reduce((a, b) => (b.test < a.test ? b : a));
    expect(best.m).toBe(6);
    expect(+best.test.toFixed(2)).toBe(0.34);
    expect(+c[200].test.toFixed(2)).toBe(0.6);
  });
});
