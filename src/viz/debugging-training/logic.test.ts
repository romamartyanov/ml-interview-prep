import { describe, expect, it } from "vitest";
import {
  C, DOUBLE_SOFTMAX_FLOOR, FAULTS, INIT_STD, LN_C, NAN_STEP, PRIOR, PRIOR_H, STEPS, WIDTH,
  entropy, gradOf, health, logSoftmax, lossWithShift, makeData, perLayerFactor, quizRound, runSummary, simulate, smooth, softmax, spread, weightsOf,
  type HealthCfg,
} from "./logic";

const SEEDS = [1, 2, 3, 4, 5, 6, 7, 8];
const after = (run: ReturnType<typeof simulate>, step: number) => run.val.filter((_, i) => run.valSteps[i] >= step);

describe("constants", () => {
  it("ln C, the prior entropy and the double-softmax floor match hand values", () => {
    expect(LN_C).toBeCloseTo(1.386294, 6); // ln 4
    // −(0.55 ln 0.55 + 0.25 ln 0.25 + 0.12 ln 0.12 + 0.08 ln 0.08) = 0.32881 + 0.34657 + 0.25443 + 0.20206
    expect(PRIOR_H).toBeCloseTo(1.131874, 5);
    expect(PRIOR.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    // a perfect one-hot "probability" fed to CrossEntropyLoss as logits: −log(e / (e + C − 1))
    expect(DOUBLE_SOFTMAX_FLOOR).toBeCloseTo(-logSoftmax([1, 0, 0, 0])[0], 12);
    expect(DOUBLE_SOFTMAX_FLOOR).toBeCloseTo(0.743668, 5);
    // for 10 classes the same floor is ln(e + 9) − 1 ≈ 1.461
    expect(Math.log(Math.E + 9) - 1).toBeCloseTo(1.46115, 4);
    expect(entropy([0.25, 0.25, 0.25, 0.25])).toBeCloseTo(LN_C, 12);
    expect(softmax([1000, 0]).every(Number.isFinite)).toBe(true);
  });

  it("the data follow the prior", () => {
    const d = makeData(20000, 1);
    const fr = new Array(C).fill(0);
    d.forEach((s) => fr[s.y]++);
    fr.forEach((c, k) => expect(Math.abs(c / d.length - PRIOR[k])).toBeLessThan(0.015));
  });
});

describe("LossDoctor: a real training run per fault", () => {
  it("is deterministic and has one loss per step", () => {
    for (const f of FAULTS) {
      const a = simulate(f, 2), b = simulate(f, 2);
      expect(a.train).toEqual(b.train);
      expect(a.train.length).toBe(STEPS);
      expect(a.val.length).toBe(a.valSteps.length);
    }
  });

  it("the loss at initialisation is ≈ ln C (small last layer, zero bias)", () => {
    for (const seed of SEEDS) for (const f of FAULTS) expect(Math.abs(simulate(f, seed).initLoss - LN_C)).toBeLessThan(0.05);
  });

  it("the backward pass matches central finite differences (correct and double-softmax losses)", () => {
    const data = makeData(16, 42);
    for (const f of ["healthy", "double_softmax"] as const) {
      const { grad } = gradOf(f, data);
      // directional derivative along a fixed direction: (L(θ + h·d) − L(θ − h·d)) / 2h  vs  ∇L · d
      const eps = 1e-6;
      const dir = grad.map((_, i) => Math.sin(i * 12.9898) * 0.5);
      const shifted = (s: number) => lossWithShift(f, data, dir, s);
      const num = (shifted(eps) - shifted(-eps)) / (2 * eps);
      const ana = grad.reduce((t, g, i) => t + g * dir[i], 0);
      expect(Math.abs(num - ana) / Math.max(1e-12, Math.abs(num) + Math.abs(ana))).toBeLessThan(1e-6);
    }
  });

  it("healthy: the validation loss gets well below the prior entropy", () => {
    for (const seed of SEEDS) {
      const s = runSummary(simulate("healthy", seed));
      expect(s.valEnd).toBeLessThan(0.35);
      expect(s.nanAt).toBe(-1);
    }
  });

  it("shuffled labels: after a short transient the validation loss never goes clearly below the prior entropy", () => {
    for (const seed of SEEDS) {
      const run = simulate("shuffled", seed);
      const late = after(run, 50);
      // it can sit a little below the line: the common class is also where inputs are dense (see the caption)
      expect(Math.min(...late)).toBeGreaterThan(PRIOR_H - 0.2);
      const mean = late.reduce((a, b) => a + b, 0) / late.length;
      expect(Math.abs(mean - PRIOR_H)).toBeLessThan(0.12);
      expect(runSummary(run).valEnd).toBeGreaterThan(runSummary(simulate("healthy", seed)).valEnd + 0.6);
    }
  });

  it("no zero_grad: the update grows step after step and the loss blows up", () => {
    for (const seed of SEEDS) {
      const bad = simulate("no_zero_grad", seed), ok = simulate("healthy", seed);
      expect(runSummary(bad).stepGrowth).toBeGreaterThan(10);
      expect(runSummary(ok).stepGrowth).toBeLessThan(2);
      expect(bad.gradNorm[199]).toBeGreaterThan(10 * bad.gradNorm[9]);
      expect(runSummary(bad).trainMax).toBeGreaterThan(5);
    }
  });

  it("softmax before CrossEntropyLoss: learns slowly and never goes below the floor", () => {
    for (const seed of SEEDS) {
      const run = simulate("double_softmax", seed);
      expect(Math.min(...run.val)).toBeGreaterThan(DOUBLE_SOFTMAX_FLOOR);
      expect(Math.min(...run.train)).toBeGreaterThan(DOUBLE_SOFTMAX_FLOOR);
      expect(runSummary(run).valEnd).toBeGreaterThan(runSummary(simulate("healthy", seed)).valEnd + 0.4);
    }
  });

  it("log(0): finite until the corrupted batch, NaN from that step on", () => {
    for (const seed of SEEDS) {
      const run = simulate("nan", seed);
      expect(run.nanAt).toBe(NAN_STEP);
      expect(run.train.slice(0, NAN_STEP - 1).every(Number.isFinite)).toBe(true);
      expect(run.train.slice(NAN_STEP - 1).every((v) => !Number.isFinite(v))).toBe(true);
      // before the bad batch it is the same run as "healthy" (same data and order; only float32 rounding differs)
      const ok = simulate("healthy", seed).train;
      for (let i = 0; i < NAN_STEP - 1; i++) expect(Math.abs(run.train[i] - ok[i])).toBeLessThan(1e-4);
    }
  });

  it("LR too high ends far worse than healthy; LR too low is still falling slowly at the end", () => {
    for (const seed of SEEDS) {
      const ok = runSummary(simulate("healthy", seed));
      const hi = runSummary(simulate("lr_high", seed)).valEnd;
      expect(hi).toBeGreaterThan(ok.valEnd + 0.5);
      // caption: "in the range of just guessing the class frequencies" (not claimed to be above that line)
      expect(Math.abs(hi - PRIOR_H)).toBeLessThan(0.4);
      const low = simulate("lr_low", seed), sl = runSummary(low);
      expect(sl.valEnd).toBeGreaterThan(ok.valEnd + 0.2);
      expect(sl.valEnd).toBeLessThan(sl.init);
      const v = low.val;
      expect(v[v.length - 1]).toBeLessThan(v[v.length - 11]); // still going down over the last 50 steps
    }
  });

  it("overfitting: train loss ends far below val loss, and val rises after an early minimum", () => {
    for (const seed of SEEDS) {
      const s = runSummary(simulate("overfit", seed));
      expect(s.valMinStep).toBeLessThan(100);
      expect(s.valEnd).toBeGreaterThan(s.valMin + 0.15);
      expect(s.trainEnd).toBeLessThan(s.valEnd - 0.2);
    }
  });

  it("smooth skips NaN and is exact on a constant", () => {
    expect(smooth([2, 2, 2])).toEqual([2, 2, 2].map(() => expect.closeTo(2, 12)));
    expect(Number.isNaN(smooth([1, NaN, 1])[1])).toBe(true);
  });

  it("quiz rounds: 4 distinct options that include the answer", () => {
    for (let r = 0; r < 40; r++) {
      const q = quizRound(r);
      expect(q.options).toHaveLength(4);
      expect(new Set(q.options).size).toBe(4);
      expect(q.options).toContain(q.fault);
    }
    for (let b = 0; b < 3; b++) {
      const seen = new Set(Array.from({ length: FAULTS.length }, (_, i) => quizRound(b * FAULTS.length + i).fault));
      expect(seen.size).toBe(FAULTS.length); // each block of 8 rounds shows every fault once
    }
  });
});

describe("HealthMonitor: deep MLP at initialisation", () => {
  const cfg = (o: Partial<HealthCfg>): HealthCfg => ({ depth: 30, init: "he", act: "relu", residual: false, norm: false, ...o });

  it("init std constants", () => {
    expect(INIT_STD.xavier).toBeCloseTo(0.125, 12);
    expect(INIT_STD.he).toBeCloseTo(Math.sqrt(2) / 8, 12);
    expect(WIDTH).toBe(64);
  });

  it("He init + ReLU, no residual: activation std stays roughly constant over 30 layers", () => {
    // one draw at width 64 drifts a little (the log of the scale does a random walk); on average it is flat
    const seeds = [1, 2, 3, 4, 5, 6, 7, 8];
    const logK = seeds.map((seed) => Math.log(perLayerFactor(health(cfg({ seed })).actStd)));
    const meanK = Math.exp(logK.reduce((a, b) => a + b, 0) / logK.length);
    expect(meanK).toBeGreaterThan(0.97);
    expect(meanK).toBeLessThan(1.03);
    const spreads = seeds.map((seed) => spread(health(cfg({ seed })).actStd)).sort((a, b) => a - b);
    expect(spreads[Math.floor(spreads.length / 2)]).toBeLessThan(3); // median draw: within 3× over 30 layers
    expect(spread(health(cfg({})).actStd)).toBeLessThan(2); // the default draw shown on the page
    // compare: Xavier with ReLU shrinks by more than 10,000× over the same 30 layers
    expect(spread(health(cfg({ init: "xavier" })).actStd)).toBeGreaterThan(1e4);
  });

  it("Xavier + ReLU loses about 1/√2 of the activation std per layer", () => {
    const k = perLayerFactor(health(cfg({ init: "xavier" })).actStd);
    expect(k).toBeGreaterThan(0.62);
    expect(k).toBeLessThan(0.8);
  });

  it("too small init: the backward signal shrinks geometrically toward the input", () => {
    for (const act of ["relu", "tanh"] as const) {
      const g = health(cfg({ init: "small", act })).gradH; // index 0 = nearest the input
      const k = 1 / perLayerFactor(g); // shrink factor per layer going backwards
      // ReLU: 0.01 · √64 · √(1/2) ≈ 0.057 per layer; tanh (slope ≈ 1 near 0): 0.01 · √64 = 0.08
      expect(k).toBeGreaterThan(0.03);
      expect(k).toBeLessThan(0.12);
      for (let l = 1; l < g.length; l++) expect(g[l - 1]).toBeLessThan(g[l]);
      // and every weight gradient is tiny
      expect(Math.max(...health(cfg({ init: "small", act })).gradW)).toBeLessThan(1e-20);
    }
  });

  it("LayerNorm keeps the activation std flat and removes the dead units; residual + LayerNorm keeps gradients within 10×", () => {
    for (const seed of [3, 4, 5, 6]) for (const init of ["small", "xavier", "he", "large"] as const) {
      const h = health(cfg({ init, norm: true, seed }));
      expect(spread(h.actStd)).toBeLessThan(1.3);
      expect(Math.max(...h.dead)).toBe(0);
    }
    expect(spread(health(cfg({ init: "he", norm: true, residual: true })).gradW)).toBeLessThan(10);
  });

  it("captions: pre-norm residual keeps weight gradients within 10× for Xavier/He; tanh with N(0, 1) roughly doubles the backward signal per layer", () => {
    // several seeds: the page has a "new random weights" button
    for (const seed of [3, 4, 5]) for (const depth of [4, 12, 20, 30]) for (const act of ["relu", "tanh"] as const) for (const init of ["xavier", "he"] as const)
      expect(spread(health(cfg({ depth, act, init, residual: true, norm: true, seed })).gradW)).toBeLessThan(10);
    for (const depth of [12, 20, 30]) {
      const k = 1 / perLayerFactor(health(cfg({ depth, act: "tanh", init: "large" })).gradH);
      expect(k).toBeGreaterThan(1.6);
      expect(k).toBeLessThan(2.5);
    }
    // ReLU with N(0, 1): about 1 · √64 · √½ ≈ 5.7 per layer, so ≈ 10¹⁵ after 20 layers
    const big = health(cfg({ depth: 20, init: "large" })).actStd;
    expect(Math.log10(big[19] / big[0])).toBeGreaterThan(13);
    expect(Math.log10(big[19])).toBeGreaterThan(14);
    expect(Math.log10(big[19])).toBeLessThan(16);
  });

  it("deep ReLU without normalisation: a large share of units is dead for the whole batch in the top layers", () => {
    const h = health(cfg({}));
    expect(h.dead[0]).toBe(0);
    expect(Math.max(...h.dead.slice(20))).toBeGreaterThan(0.2);
  });

  it("residual without normalisation: the activation std explodes with depth", () => {
    expect(health(cfg({ residual: true })).actStd[29]).toBeGreaterThan(1e4);
  });

  it("tanh with N(0, 1) weights saturates most units", () => {
    const h = health(cfg({ act: "tanh", init: "large" }));
    expect(Math.min(...h.saturated)).toBeGreaterThan(0.6);
  });

  it("backward matches central finite differences on a small net (all switches)", () => {
    const eps = 1e-6;
    for (const act of ["relu", "tanh"] as const) for (const residual of [false, true]) for (const norm of [false, true]) {
      const c: HealthCfg = { depth: 3, init: act === "relu" ? "he" : "xavier", act, residual, norm, seed: 5 };
      for (const [l, i, j] of [[0, 3, 7], [1, 10, 2], [2, 63, 63]] as const) {
        const ana = health(c, undefined, l).dW![i][j];
        const plus = weightsOf(c), minus = weightsOf(c);
        plus[l][i][j] += eps;
        minus[l][i][j] -= eps;
        const num = (health(c, plus).loss - health(c, minus).loss) / (2 * eps);
        const rel = Math.abs(num - ana) / Math.max(1e-10, Math.abs(num) + Math.abs(ana));
        expect(rel).toBeLessThan(1e-5);
      }
    }
  });
});
