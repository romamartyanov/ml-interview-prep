import { describe, expect, it } from "vitest";
import {
  KL_PRESETS, SEEDS, STUDENTS, STUDENT_KEYS, TEACHERS, TOY, V, accuracy, discGauss, entropy, fitKL, forwardKL, gradVsT, kdGrad,
  kdLoss, kl, l1, massWhereTeacherLow, mixture, moments, reverseKL, runToy, softGrad, softLoss, softmaxT, spiral, rng, teacherMassCovered,
  toyData,
} from "./logic";

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(tol);

// The worked example on the page: teacher (6, 4, 2, −2), student (3, 3, 1, 0), true class 0.
const ZT = [6, 4, 2, -2], ZS = [3, 3, 1, 0];

describe("softmax with temperature", () => {
  it("matches hand values: (6, 4, 2, −2) at T = 4 → e^1.5, e^1, e^0.5, e^−0.5 over 9.455", () => {
    const e = [Math.exp(1.5), Math.exp(1), Math.exp(0.5), Math.exp(-0.5)];
    const s = e.reduce((a, b) => a + b, 0);
    close(s, 9.4552, 1e-4);
    softmaxT(ZT, 4).forEach((p, i) => close(p, e[i] / s, 1e-12));
    expect(softmaxT(ZT, 4).map((p) => +p.toFixed(3))).toEqual([0.474, 0.287, 0.174, 0.064]);
    expect(softmaxT(ZT, 1).map((p) => +p.toFixed(3))).toEqual([0.867, 0.117, 0.016, 0]);
  });
  it("T = 1 is the plain softmax; large logits are stable; order is kept; T → ∞ goes uniform", () => {
    const z = [1000, 999, 998];
    const p = softmaxT(z, 1);
    p.forEach((v) => expect(Number.isFinite(v)).toBe(true));
    close(p[0] / p[1], Math.E, 1e-9);
    const p10 = softmaxT([2, 1, 0, -1], 10);
    expect(p10[0]).toBeGreaterThan(p10[1]);
    softmaxT([2, 1, 0, -1], 1e6).forEach((v) => close(v, 0.25, 1e-5));
    expect(() => softmaxT([1, 2], 0)).toThrow();
  });
  it("entropy of the worked example: 0.44 nats at T = 1, 1.19 at T = 4 (max ln 4 = 1.386)", () => {
    close(entropy(softmaxT(ZT, 1)), 0.444, 1e-3);
    close(entropy(softmaxT(ZT, 4)), 1.193, 1e-3);
    close(entropy([0.25, 0.25, 0.25, 0.25]), Math.log(4), 1e-12);
  });
});

describe("KL divergence", () => {
  it("is ≥ 0, and 0 exactly when the distributions are equal", () => {
    const r = rng(5);
    for (let t = 0; t < 200; t++) {
      const a = softmaxT(Array.from({ length: 6 }, () => 4 * r() - 2));
      const b = softmaxT(Array.from({ length: 6 }, () => 4 * r() - 2));
      expect(kl(a, b)).toBeGreaterThanOrEqual(0);
      close(kl(a, a), 0, 1e-15);
    }
    expect(kl([0.5, 0.5], [0.9, 0.1])).toBeGreaterThan(0);
  });
  it("is not symmetric, and equals CE(p, q) − H(p)", () => {
    const p = [0.7, 0.2, 0.1], q = [0.3, 0.3, 0.4];
    expect(Math.abs(kl(p, q) - kl(q, p))).toBeGreaterThan(0.01);
    const ce = -p.reduce((s, v, i) => s + v * Math.log(q[i]), 0);
    close(kl(p, q), ce - entropy(p), 1e-12);
  });
  it("worked example: KL = 0.371 at T = 1, 0.067 at T = 4, T²·KL = 1.07", () => {
    close(softLoss(ZS, ZT, 1), 0.3707, 1e-4);
    close(kl(softmaxT(ZT, 4), softmaxT(ZS, 4)), 0.0669, 1e-4);
    close(softLoss(ZS, ZT, 4), 1.0702, 1e-4);
  });
});

describe("gradients", () => {
  const fd = (f: (z: number[]) => number, z: number[], h = 1e-6) =>
    z.map((_, i) => { const a = z.slice(), b = z.slice(); a[i] += h; b[i] -= h; return (f(a) - f(b)) / (2 * h); });

  it("the gradient of T²·KL is T·(p_S − p_T), checked by finite differences at several T", () => {
    for (const T of [1, 2, 4, 7.5]) {
      const num = fd((z) => softLoss(z, ZT, T), ZS);
      const ana = softGrad(ZS, ZT, T).map((g) => T * T * g);
      num.forEach((v, i) => close(v, ana[i], 1e-6));
    }
  });
  it("the full kdGrad matches finite differences of kdLoss, for several α", () => {
    for (const alpha of [0, 0.1, 0.5, 1]) {
      const num = fd((z) => kdLoss(z, ZT, 0, 3, alpha), ZS);
      kdGrad(ZS, ZT, 0, 3, alpha).forEach((g, i) => close(g, num[i], 1e-6));
    }
  });
  it("T = 1 and α = 1 reduce to plain cross-entropy with gradient p − onehot", () => {
    const p = softmaxT(ZS, 1);
    close(kdLoss(ZS, ZT, 0, 1, 1), -Math.log(p[0]), 1e-12);
    kdGrad(ZS, ZT, 0, 1, 1).forEach((g, i) => close(g, p[i] - (i === 0 ? 1 : 0), 1e-12));
  });
  it("worked example: raw gradients (−0.409, 0.340, 0.046, 0.022) at T = 1 and ×16 = (−0.597, 0.149, 0.090, 0.357) at T = 4", () => {
    expect(softGrad(ZS, ZT, 1).map((g) => +g.toFixed(3))).toEqual([-0.409, 0.34, 0.046, 0.022]);
    expect(softGrad(ZS, ZT, 4).map((g) => +(16 * g).toFixed(3))).toEqual([-0.597, 0.149, 0.09, 0.357]);
    close(l1(softGrad(ZS, ZT, 1)), 0.818, 1e-3);
    close(l1(softGrad(ZS, ZT, 4)), 0.075, 1e-3);
    close(16 * l1(softGrad(ZS, ZT, 4)), 1.19, 5e-3);
  });
  it("without T² the soft gradient falls roughly like 1/T²; with T² it stays of the same order", () => {
    for (const [tk, sk] of [["cat", "close"], ["truck", "untrained"], ["unsure", "hard"]] as const) {
      const g = gradVsT(STUDENTS[sk], TEACHERS[tk]);
      const g1 = g[0], g10 = g[g.length - 1];
      expect(g10.raw).toBeLessThan(g1.raw / 20); // T = 10: far below
      expect(g10.scaled / g1.scaled).toBeGreaterThan(0.2);
      expect(g10.scaled / g1.scaled).toBeLessThan(5);
    }
    // the high-T limit (z − v)/(K T²) for zero-mean logits (Hinton et al., eq. 4)
    const zt = [2, 0, -1, -1], zs = [1, 1, -1, -1], T = 200;
    const scale = 1 / (4 * T * T); // the largest |z − v| is 1
    softGrad(zs, zt, T).forEach((g, i) => close(g, (zs[i] - zt[i]) * scale, 0.02 * scale));
  });
  it("tour step 3 (cat teacher, wrong-runner-up student): from T = 5 to 10 the raw gradient drops 3–4× (1/T² gives 4×); with T² it levels off", () => {
    const g = gradVsT(STUDENTS.wrongRank, TEACHERS.cat), at = (T: number) => g.find((c) => c.T === T)!;
    const r = at(5).raw / at(10).raw;
    expect(r).toBeGreaterThan(3);
    expect(r).toBeLessThan(4);
    expect(at(10).scaled / at(6).scaled).toBeLessThan(1.1); // 2.85 → 3.06
    expect(at(10).scaled).toBeGreaterThan(at(6).scaled);
    close(at(1).raw, at(1).scaled, 1e-15); // T² = 1 at T = 1
  });
});

describe("toy experiment (Part B)", () => {
  it("is deterministic by seed: same seed → same data and same accuracies; another seed → different data", () => {
    const a = toyData(3), b = toyData(3), c = toyData(4);
    expect(Array.from(a.labelled.X)).toEqual(Array.from(b.labelled.X));
    expect(Array.from(a.labelled.X)).not.toEqual(Array.from(c.labelled.X));
    const r1 = runToy(3, 2, a), r2 = runToy(3, 2, b);
    expect(r1.acc).toEqual(r2.acc);
  });
  it("the data has the stated sizes and about 20% wrong labels in the labelled set", () => {
    const d = toyData(1);
    expect([d.labelled.n, d.transfer.n, d.test.n, d.teacherSet.n]).toEqual([TOY.nLabelled, TOY.nTransfer, TOY.nTest, TOY.nTeacher]);
    expect(Array.from(d.test.y)).toEqual(Array.from(d.test.clean)); // clean test labels
    const big = spiral(20000, rng(9), TOY.noise);
    let wrong = 0;
    for (let i = 0; i < big.n; i++) if (big.y[i] !== big.clean[i]) wrong++;
    close(wrong / big.n, TOY.noise * (2 / 3), 0.01); // a random class equals the true one 1/3 of the time
  });

  // Reproduces the six-seed averages quoted on the page (see.after) and checked per seed.
  const runs = SEEDS.map((s) => runToy(s, 2));
  const mean = (k: keyof (typeof runs)[0]["acc"]) => runs.reduce((s, r) => s + r.acc[k], 0) / runs.length;

  it("six-seed averages at T = 2: labels 81.8%, teacher's hard labels 88.6%, soft 92.7%, soft + transfer 96.3%, teacher 98.1%", () => {
    expect((100 * mean("hard")).toFixed(1)).toBe("81.8");
    expect((100 * mean("teacherHard")).toFixed(1)).toBe("88.6");
    expect((100 * mean("soft")).toFixed(1)).toBe("92.7");
    expect((100 * mean("softTransfer")).toFixed(1)).toBe("96.3");
    expect((100 * mean("teacher")).toFixed(1)).toBe("98.1");
  });
  it("per seed: the teacher's labels beat the noisy labels, and transfer points beat soft labels alone", () => {
    for (const r of runs) {
      expect(r.acc.teacherHard).toBeGreaterThan(r.acc.hard);
      expect(r.acc.softTransfer).toBeGreaterThan(r.acc.soft);
      expect(r.acc.teacher).toBeGreaterThan(r.acc.softTransfer);
    }
    // soft beats teacher-hard on 5 of 6 seeds (seed 3 is the exception), as the page says
    const wins = runs.filter((r) => r.acc.soft > r.acc.teacherHard).length;
    expect(wins).toBe(5);
    expect(runs[2].acc.soft).toBeLessThan(runs[2].acc.teacherHard);
  });
  it("the teacher fixes almost all wrong labels of the 60 labelled points", () => {
    for (const r of runs) expect(r.teacherFixes).toBeGreaterThanOrEqual(r.labelNoise - 1);
  });
  it("accuracy counts are exact fractions of the test set", () => {
    const d = toyData(1), r = runToy(1, 2, d);
    for (const k of STUDENT_KEYS) close(r.acc[k] * TOY.nTest, Math.round(r.acc[k] * TOY.nTest), 1e-9);
    close(accuracy(r.students.hard, d.test), r.acc.hard, 0);
  });
});

describe("forward vs reverse KL (KlFit)", () => {
  it("discretised Gaussians and the teacher mixture are normalised", () => {
    close(discGauss(20, 3).reduce((a, b) => a + b, 0), 1, 1e-12);
    for (const m of Object.values(KL_PRESETS)) {
      const p = mixture(m);
      expect(p.length).toBe(V);
      close(p.reduce((a, b) => a + b, 0), 1, 1e-12);
      expect(Math.min(...p)).toBeGreaterThan(0); // the floor keeps reverse KL finite
    }
  });
  it("forward-KL optimum matches the teacher's mean and std (continuous approximation: a wide domain, no truncation)", () => {
    const n = 160, modes = [{ mu: 60, sigma: 3, w: 0.55 }, { mu: 95, sigma: 4, w: 0.45 }];
    const p = mixture(modes, n);
    const mus = Array.from({ length: 161 }, (_, i) => 70 + i * 0.1); // 70 … 86
    const sigmas = Array.from({ length: 151 }, (_, i) => 10 + i * 0.1); // 10 … 25
    const f = fitKL(p, "forward", mus, sigmas);
    const m = moments(p);
    close(f.mu, m.mean, 0.11);
    close(f.sigma, m.std, 0.11);
  });
  it("on the 60-id preset, forward KL sits between the modes and is wide; its mean is near the teacher's mean", () => {
    const p = mixture(KL_PRESETS.apart), f = fitKL(p, "forward"), m = moments(p);
    close(f.mu, m.mean, 0.5);
    expect(f.sigma).toBeGreaterThan(9);
    expect(massWhereTeacherLow(p, discGauss(f.mu, f.sigma))).toBeGreaterThan(0.3);
  });
  it("reverse KL picks one mode for well-separated modes (the larger one), with that mode's width", () => {
    for (const key of ["apart", "three"] as const) {
      const modes = KL_PRESETS[key], p = mixture(modes), r = fitKL(p, "reverse");
      const big = modes.reduce((a, b) => (b.w > a.w ? b : a));
      close(r.mu, big.mu, 0.5);
      close(r.sigma, big.sigma, 0.3);
      expect(massWhereTeacherLow(p, discGauss(r.mu, r.sigma))).toBeLessThan(0.05);
      // and each fit is worse in the other direction
      const f = fitKL(p, "forward");
      expect(forwardKL(p, discGauss(r.mu, r.sigma))).toBeGreaterThan(f.value);
      expect(reverseKL(p, discGauss(f.mu, f.sigma))).toBeGreaterThan(r.value);
    }
  });
  it("tour steps 1–2 ('two modes apart'): the caption numbers", () => {
    const p = mixture(KL_PRESETS.apart), f = fitKL(p, "forward"), r = fitKL(p, "reverse"), m = moments(p);
    close(f.mu, 28.5, 1e-9);
    close(f.sigma, 11.1, 1e-9);
    close(m.mean, 28.5, 0.05);
    close(m.std, 10.8, 0.05);
    close(massWhereTeacherLow(p, discGauss(f.mu, f.sigma)), 0.451, 0.001); // "45% in the valley"
    close(r.mu, 19, 1e-9);
    close(r.sigma, 2.5, 1e-9);
    close(massWhereTeacherLow(p, discGauss(r.mu, r.sigma)), 0.027, 0.001); // "3%"
    // reverse KL of a bump sitting on one mode ≈ −ln(weight of that mode) = −ln 0.55 = 0.598
    close(r.value, -Math.log(0.55), 0.002);
    // "covers 54% of the teacher's mass" counts the teacher mass within ±2σ of the bump's centre: 0.55 × ≈0.97
    close(teacherMassCovered(p, r), 0.535, 0.002);
  });
  it("when the modes overlap, both directions give almost the same student", () => {
    const p = mixture(KL_PRESETS.close), f = fitKL(p, "forward"), r = fitKL(p, "reverse");
    close(f.mu, r.mu, 0.5);
    close(f.sigma, r.sigma, 0.5);
  });
});
