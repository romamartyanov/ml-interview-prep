import { describe, expect, it } from "vitest";
import {
  GRID, LAMBDAS, MAX_DEGREE, NOISE_SD, accuracy, biasVariance, contour, degreeCurve, evalPoly, features, fitLogReg, fitPoly,
  fitSvm, knnShare, logRegObjective, lstsq, makeDataset, makeSets, polyFeatures, rng, sigmoid, solve, supportVectors,
  svmObjectives, svmScore, truth, type Pt,
} from "./logic";

const SEED = 7;

describe("linear algebra helpers", () => {
  it("solve() and lstsq() agree with a hand-solved system", () => {
    // 2x + y = 5, x + 3y = 10 → x = 1, y = 3
    expect(solve([[2, 1], [1, 3]], [5, 10]).map((v) => +v.toFixed(12))).toEqual([1, 3]);
    expect(lstsq([[2, 1], [1, 3]], [5, 10]).map((v) => +v.toFixed(12))).toEqual([1, 3]);
  });

  it("lstsq() on an overdetermined system matches the normal equations", () => {
    const r = rng(1);
    const A = Array.from({ length: 12 }, () => [1, r(), r(), r()]);
    const b = A.map(() => r());
    const AtA = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => A.reduce((s, row) => s + row[i] * row[j], 0)));
    const Atb = [0, 1, 2, 3].map((i) => A.reduce((s, row, k) => s + row[i] * b[k], 0));
    const x1 = lstsq(A, b), x2 = solve(AtA, Atb);
    x1.forEach((v, i) => expect(v).toBeCloseTo(x2[i], 9));
  });

  it("a line through 3 points by hand: (0, 1), (1, 3), (2, 4) → y = 1.5x + 1.1667", () => {
    // normal equations: [[3, 3], [3, 5]] (b, w) = [8, 11] → w = 1.5, b = 7/6
    const [b, w] = lstsq([[1, 0], [1, 1], [1, 2]], [1, 3, 4]);
    expect(w).toBeCloseTo(1.5, 12);
    expect(b).toBeCloseTo(7 / 6, 12);
  });
});

describe("bias–variance playground", () => {
  it("Legendre features: P2(t) = (3t² − 1)/2 and P3(t) = (5t³ − 3t)/2", () => {
    const x = 0.8, t = 2 * x - 1;
    const f = polyFeatures(x, 3);
    expect(f[0]).toBe(1);
    expect(f[1]).toBeCloseTo(t, 12);
    expect(f[2]).toBeCloseTo((3 * t * t - 1) / 2, 12);
    expect(f[3]).toBeCloseTo((5 * t ** 3 - 3 * t) / 2, 12);
  });

  it("an exact polynomial is recovered at λ = 0", () => {
    const xs = [0, 0.1, 0.3, 0.5, 0.6, 0.9, 1];
    const f = (x: number) => 2 - 3 * x + 0.5 * x ** 3;
    const c = fitPoly(xs, xs.map(f), 3, 0);
    for (const x of [0.05, 0.42, 0.77]) expect(evalPoly(c, x)).toBeCloseTo(f(x), 10);
  });

  it("ridge solution satisfies (ΦᵀΦ + λD) c = Φᵀy with the constant not penalised", () => {
    const [s] = makeSets(SEED, 1);
    const d = 5, lam = 0.1;
    const c = fitPoly(s.x, s.y, d, lam);
    const Phi = s.x.map((x) => polyFeatures(x, d));
    for (let k = 0; k <= d; k++) {
      const lhs = Phi.reduce((a, row, i) => a + row[k] * (row.reduce((z, v, j) => z + v * c[j], 0) - s.y[i]), 0) + (k > 0 ? lam * c[k] : 0);
      expect(Math.abs(lhs)).toBeLessThan(1e-9);
    }
  });

  it("a huge λ shrinks the fit to the mean of y (the constant is free)", () => {
    const [s] = makeSets(SEED, 1);
    const c = fitPoly(s.x, s.y, 8, 1e9);
    const mean = s.y.reduce((a, v) => a + v, 0) / s.y.length;
    expect(c[0]).toBeCloseTo(mean, 6);
    for (const x of [0.1, 0.5, 0.9]) expect(evalPoly(c, x)).toBeCloseTo(mean, 5);
  });

  it("decomposition identity: average of (fit − f)² over sets = bias² + variance, at every x", () => {
    const sets = makeSets(SEED);
    const r = biasVariance(sets, 4, 0);
    let direct = 0;
    GRID.forEach((x, g) => r.fits.forEach((f) => (direct += (f[g] - truth(x)) ** 2 / r.fits.length)));
    direct /= GRID.length;
    expect(direct).toBeCloseTo(r.bias2 + r.variance, 10);
    expect(r.noise).toBeCloseTo(NOISE_SD ** 2, 12);
    expect(r.test).toBeCloseTo(r.bias2 + r.variance + r.noise, 12);
  });

  it("expected test error matches a Monte Carlo estimate on fresh noisy test points", () => {
    const sets = makeSets(SEED);
    const d = 3;
    const r = biasVariance(sets, d, 0);
    const rr = rng(99);
    let mc = 0, m = 0;
    for (const s of sets) {
      const c = fitPoly(s.x, s.y, d, 0);
      for (let i = 0; i < 4000; i++) {
        const x = rr();
        const u = Math.max(rr(), 1e-12), v = rr();
        const y = truth(x) + NOISE_SD * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
        mc += (evalPoly(c, x) - y) ** 2;
        m++;
      }
    }
    // the grid average approximates the integral over x; Monte Carlo has ~1% noise here
    expect(mc / m).toBeCloseTo(r.test, 1);
  });

  it("at λ = 0: train error never rises with degree; test error is U-shaped with its minimum at degree 3–5", () => {
    const curve = degreeCurve(makeSets(SEED), 0);
    expect(curve.length).toBe(MAX_DEGREE + 1);
    for (let d = 1; d <= MAX_DEGREE; d++) expect(curve[d].train).toBeLessThanOrEqual(curve[d - 1].train + 1e-12);
    const best = curve.reduce((a, c) => (c.test < a.test ? c : a));
    expect(best.d).toBeGreaterThanOrEqual(3);
    expect(best.d).toBeLessThanOrEqual(5);
    // underfit: degree 1 is dominated by bias; overfit: degree 12 is dominated by variance
    expect(curve[1].bias2).toBeGreaterThan(5 * curve[1].variance);
    expect(curve[12].variance).toBeGreaterThan(5 * curve[12].bias2);
    expect(curve[12].test).toBeGreaterThan(3 * best.test);
    // the best test error cannot go below the noise floor σ² = 0.09
    expect(best.test).toBeGreaterThan(NOISE_SD ** 2);
  });

  it("ridge at degree 12: more λ means less variance and more bias", () => {
    const sets = makeSets(SEED);
    const rs = [0, 1e-4, 1e-2, 1, 10].map((l) => biasVariance(sets, 12, l));
    for (let i = 1; i < rs.length; i++) {
      expect(rs[i].variance).toBeLessThan(rs[i - 1].variance);
      expect(rs[i].train).toBeGreaterThan(rs[i - 1].train);
    }
    expect(rs[4].bias2).toBeGreaterThan(rs[2].bias2);
    // a moderate λ rescues the degree-12 model
    expect(rs[2].test).toBeLessThan(rs[0].test / 3);
    expect(LAMBDAS[0]).toBe(0);
  });
});

describe("decision-boundary lab: logistic regression", () => {
  const pts = makeDataset("blobs", 3, 100);
  const X = pts.map((p) => features(p, false));
  const y = pts.map((p) => p.c);

  // independent reference: Newton's method on the same objective
  function newton(lam: number) {
    let w = [0, 0, 0]; // (w1, w2, b)
    for (let it = 0; it < 50; it++) {
      const g = [0, 0, 0], H = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      X.forEach((x, i) => {
        const a = [x[0], x[1], 1];
        const p = sigmoid(w[0] * a[0] + w[1] * a[1] + w[2]);
        for (let r = 0; r < 3; r++) {
          g[r] += ((p - y[i]) * a[r]) / X.length;
          for (let c = 0; c < 3; c++) H[r][c] += (p * (1 - p) * a[r] * a[c]) / X.length;
        }
      });
      for (let r = 0; r < 2; r++) { g[r] += lam * w[r]; H[r][r] += lam; }
      const step = solve(H, g);
      w = w.map((v, i) => v - step[i]);
    }
    return w;
  }

  it("gradient descent reaches the same optimum as Newton's method", () => {
    const lam = 0.01;
    const ref = newton(lam);
    const { w, b } = fitLogReg(X, y, lam, 0.5, 20000);
    expect(w[0]).toBeCloseTo(ref[0], 4);
    expect(w[1]).toBeCloseTo(ref[1], 4);
    expect(b).toBeCloseTo(ref[2], 4);
  });

  it("the gradient (p − y)·x matches finite differences of the objective", () => {
    const w = [0.3, -0.7], b = 0.2, lam = 0.05;
    const h = 1e-6;
    const num = [0, 1].map((k) => {
      const wp = [...w], wm = [...w];
      wp[k] += h; wm[k] -= h;
      return (logRegObjective(X, y, wp, b, lam) - logRegObjective(X, y, wm, b, lam)) / (2 * h);
    });
    const ana = [0, 1].map((k) => X.reduce((s, x, i) => s + (sigmoid(w[0] * x[0] + w[1] * x[1] + b) - y[i]) * x[k], 0) / X.length + lam * w[k]);
    num.forEach((v, k) => expect(v).toBeCloseTo(ana[k], 7));
  });

  it("a linear model fails on XOR but quadratic features fix it", () => {
    const xor = makeDataset("xor", 5, 200);
    const yx = xor.map((p) => p.c);
    const lin = fitLogReg(xor.map((p) => features(p, false)), yx);
    const quad = fitLogReg(xor.map((p) => features(p, true)), yx);
    const score = (m: { w: number[]; b: number }, q: boolean) => (p: Pt) => sigmoid(features(p, q).reduce((s, v, i) => s + v * m.w[i], m.b));
    expect(accuracy(xor, score(lin, false), 0.5)).toBeLessThan(0.65);
    expect(accuracy(xor, score(quad, true), 0.5)).toBeGreaterThan(0.9);
  });
});

describe("decision-boundary lab: SVM (SMO)", () => {
  it("two points (1, 0) and (−1, 0): w = (1, 0), b = 0, α = 0.5 each, margin width 2", () => {
    const m = fitSvm([[1, 0], [-1, 0]], [1, -1], 10, { type: "linear" }, 1e-9);
    expect(m.alpha[0]).toBeCloseTo(0.5, 9);
    expect(m.alpha[1]).toBeCloseTo(0.5, 9);
    expect(m.b).toBeCloseTo(0, 9);
    const { w } = svmObjectives(m, 10);
    expect(w[0]).toBeCloseTo(1, 9);
    expect(w[1]).toBeCloseTo(0, 9);
    expect(svmScore(m, [0.5, 3])).toBeCloseTo(0.5, 9);
  });

  it("four points by hand: support vectors (1, 1) and (−1, −1), the far points get α = 0", () => {
    // classes: +1 at (1, 1), (3, 3); −1 at (−1, −1), (−3, 0). Max margin: w = (0.5, 0.5), b = 0.
    const m = fitSvm([[1, 1], [3, 3], [-1, -1], [-3, 0]], [1, 1, -1, -1], 100, { type: "linear" }, 1e-10);
    const { w } = svmObjectives(m, 100);
    expect(w[0]).toBeCloseTo(0.5, 7);
    expect(w[1]).toBeCloseTo(0.5, 7);
    expect(m.b).toBeCloseTo(0, 7);
    expect(supportVectors(m)).toEqual([0, 2]);
  });

  const pts = makeDataset("blobs", 3, 100);
  const X = pts.map((p) => [p.x, p.y]);
  const y = pts.map((p) => (p.c ? 1 : -1));

  it("linear soft margin: primal = dual (no duality gap), Σ α y = 0 and the KKT conditions hold", () => {
    const C = 1;
    const m = fitSvm(X, y, C, { type: "linear" }, 1e-6);
    const { primal, dual } = svmObjectives(m, C);
    expect(Math.abs(primal - dual) / primal).toBeLessThan(1e-4);
    expect(Math.abs(m.alpha.reduce((s, a, i) => s + a * y[i], 0))).toBeLessThan(1e-9);
    m.alpha.forEach((a, i) => {
      const yf = y[i] * svmScore(m, X[i]);
      if (a < 1e-9) expect(yf).toBeGreaterThan(1 - 1e-3); // outside the margin
      else if (a > C - 1e-9) expect(yf).toBeLessThan(1 + 1e-3); // inside the margin or misclassified
      else expect(Math.abs(yf - 1)).toBeLessThan(1e-3); // exactly on the margin
    });
  });

  it("smaller C → wider margin and more support vectors", () => {
    const wNorm = (C: number) => Math.hypot(...svmObjectives(fitSvm(X, y, C, { type: "linear" }), C).w);
    const nSv = (C: number) => supportVectors(fitSvm(X, y, C, { type: "linear" })).length;
    expect(wNorm(0.01)).toBeLessThan(wNorm(1)); // margin width = 2 / ‖w‖
    expect(nSv(0.01)).toBeGreaterThan(nSv(10));
  });

  it("RBF kernel separates circles; a linear SVM cannot", () => {
    const c = makeDataset("circles", 4, 120);
    const Xc = c.map((p) => [p.x, p.y]), yc = c.map((p) => (p.c ? 1 : -1));
    const test = makeDataset("circles", 40, 400);
    const rbf = fitSvm(Xc, yc, 1, { type: "rbf", gamma: 2 });
    const lin = fitSvm(Xc, yc, 1, { type: "linear" });
    expect(accuracy(test, (p) => svmScore(rbf, [p.x, p.y]), 0)).toBeGreaterThan(0.95);
    expect(accuracy(test, (p) => svmScore(lin, [p.x, p.y]), 0)).toBeLessThan(0.75);
  });
});

describe("decision-boundary lab: k-NN", () => {
  const train = makeDataset("xor", 6, 60);
  const brute = (k: number, x: number, y: number) => {
    const d = train.map((p) => Math.hypot(p.x - x, p.y - y));
    const idx = d.map((_, i) => i).sort((a, b) => d[a] - d[b]).slice(0, k);
    return idx.filter((i) => train[i].c === 1).length / k;
  };

  it("matches a brute-force implementation", () => {
    const r = rng(8);
    for (let t = 0; t < 50; t++) {
      const x = 3.6 * r() - 1.8, y = 3.6 * r() - 1.8;
      for (const k of [1, 5, 15]) expect(knnShare(train, k, x, y)).toBeCloseTo(brute(k, x, y), 12);
    }
  });

  it("k = 1 fits the training set perfectly; k = n predicts the majority everywhere", () => {
    expect(accuracy(train, (p) => knnShare(train, 1, p.x, p.y), 0.5)).toBe(1);
    const all = train.length;
    const share = train.filter((p) => p.c === 1).length / all;
    expect(knnShare(train, all, 1.5, -1.5)).toBeCloseTo(share, 12);
    expect(knnShare(train, all, -0.2, 0.3)).toBeCloseTo(share, 12);
  });
});

describe("contour", () => {
  it("finds the line x = 0.5 for f(x, y) = x − 0.5", () => {
    const xs = Array.from({ length: 11 }, (_, i) => i / 10);
    const v = xs.map(() => xs.map((x) => x - 0.55));
    const segs = contour(v, xs, xs, 0);
    expect(segs.length).toBe(10);
    for (const s of segs) { expect(s[0]).toBeCloseTo(0.55, 12); expect(s[2]).toBeCloseTo(0.55, 12); }
  });

  it("a circle gives a closed set of segments at radius ≈ r", () => {
    const xs = Array.from({ length: 41 }, (_, i) => -1 + i / 20);
    const v = xs.map((y) => xs.map((x) => x * x + y * y - 0.36));
    const segs = contour(v, xs, xs, 0);
    expect(segs.length).toBeGreaterThan(20);
    for (const s of segs) expect(Math.hypot(s[0], s[1])).toBeCloseTo(0.6, 1);
  });
});
