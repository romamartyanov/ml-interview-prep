import { describe, expect, it } from "vitest";
import {
  BASE, DD_N, DD_PS, PRESETS, cholSolve, ddCurve, ddData, ddOne, dropout, earlyStop, featRow, fitFeatures, initNet, lossGrad,
  makeFeats, mean, mse, rng, sgdDecoupledStep, sgdL2Step, summary, train, trainData, valData, type Net,
} from "./logic";

describe("inverted dropout", () => {
  it("keeps the expectation: the Monte Carlo average of the output ≈ the input", () => {
    const x = [1.5, -2, 0.3, 4];
    const r = rng(1), T = 200_000, p = 0.3;
    const acc = x.map(() => 0);
    for (let t = 0; t < T; t++) dropout(x, p, r).out.forEach((v, i) => (acc[i] += v));
    acc.forEach((s, i) => expect(s / T).toBeCloseTo(x[i], 1));
  });

  it("zeros about p of the entries and scales the rest by 1/(1 − p)", () => {
    const x = new Array(100_000).fill(1);
    const { out, mask } = dropout(x, 0.2, rng(2));
    const zeros = out.filter((v) => v === 0).length / x.length;
    expect(zeros).toBeCloseTo(0.2, 2);
    expect(out.find((v) => v !== 0)).toBeCloseTo(1.25, 12);
    expect(mask.every((m) => m === 0 || Math.abs(m - 1.25) < 1e-12)).toBe(true);
  });

  it("is the identity in eval mode or with p = 0", () => {
    const x = [1, 2, 3];
    expect(dropout(x, 0.5, rng(3), false).out).toEqual(x);
    expect(dropout(x, 0, rng(3)).out).toEqual(x);
  });
});

describe("L2 vs decoupled weight decay under SGD", () => {
  it("one step is identical: w − η(g + λw) = (1 − ηλ)w − ηg", () => {
    const w = [100, -3, 0.5], g = [0, 2, -1], lr = 0.1, lam = 0.1;
    const a = sgdL2Step(w, g, lr, lam), b = sgdDecoupledStep(w, g, lr, lam);
    a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 12));
    expect(a[0]).toBeCloseTo(99, 12); // 100·(1 − 0.01) with g = 0, as on the optimizers page
  });

  it("stays identical over many steps on a quadratic loss", () => {
    let a = [2, -1], b = [2, -1];
    const grad = (w: number[]) => [3 * (w[0] - 1), 0.5 * (w[1] + 2)];
    for (let t = 0; t < 200; t++) { a = sgdL2Step(a, grad(a), 0.05, 0.3); b = sgdDecoupledStep(b, grad(b), 0.05, 0.3); }
    a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 10));
  });
});

describe("MLP gradient", () => {
  const flat = (p: Net) => [...p.W1, ...p.b1, ...p.W2.flat(), ...p.b2, ...p.W3, p.b3];
  const setFlat = (p: Net, i: number, v: number) => {
    const H = p.b1.length;
    if (i < H) p.W1[i] = v;
    else if ((i -= H) < H) p.b1[i] = v;
    else if ((i -= H) < H * H) p.W2[Math.floor(i / H)][i % H] = v;
    else if ((i -= H * H) < H) p.b2[i] = v;
    else if ((i -= H) < H) p.W3[i] = v;
    else p.b3 = v;
  };

  for (const withDropout of [false, true]) {
    it(`matches central finite differences${withDropout ? " with fixed dropout masks" : ""}`, () => {
      const p = initNet(9, 6);
      const xs = [-0.8, -0.1, 0.4, 0.9], ys = [0.3, -0.2, 0.5, 0.1];
      const r = rng(4);
      const masks = withDropout
        ? xs.map(() => [dropout(new Array(6).fill(1), 0.3, r).mask, dropout(new Array(6).fill(1), 0.3, r).mask] as [number[], number[]])
        : null;
      const { g } = lossGrad(p, xs, ys, masks);
      const ga = flat(g), base = flat(p), h = 1e-6;
      for (let i = 0; i < base.length; i++) {
        const q = initNet(9, 6);
        setFlat(q, i, base[i] + h);
        const lp = lossGrad(q, xs, ys, masks).loss;
        setFlat(q, i, base[i] - h);
        const lm = lossGrad(q, xs, ys, masks).loss;
        expect(ga[i]).toBeCloseTo((lp - lm) / (2 * h), 6);
      }
    });
  }
});

describe("early stopping", () => {
  it("hand example: 1.00, 0.90, 0.85, 0.86, 0.87 with patience 2 → best 2, stop 4", () => {
    expect(earlyStop([1.0, 0.9, 0.85, 0.86, 0.87, 0.5], 2)).toEqual({ best: 2, stop: 4 });
  });
  it("a tie is not an improvement, so the earliest minimum wins", () => {
    expect(earlyStop([1, 0.5, 0.5, 0.5, 0.4], 2)).toEqual({ best: 1, stop: 3 });
  });
  it("never improving stops after `patience` epochs; never stalling runs to the end", () => {
    expect(earlyStop([1, 1.1, 1.2, 1.3, 1.4], 3)).toEqual({ best: 0, stop: 3 });
    expect(earlyStop([5, 4, 3, 2, 1], 2)).toEqual({ best: 4, stop: 4 });
  });

  it("the trainer stops by the same rule and reports the best checkpoint", () => {
    const run = train({ ...BASE, es: true, patience: 300 });
    const rule = earlyStop(run.val, 300 / 10);
    expect(run.stopped).toBe(true);
    expect(run.best).toBe(rule.best);
    expect(run.stop).toBe(rule.stop);
    // the reported net is the best checkpoint: its validation loss equals the best logged value
    expect(summary(run, true).val).toBeCloseTo(run.val[run.best], 12);
  });
});

describe("overfitting lab: the presets tell the story the captions claim", () => {
  const runs = Object.fromEntries(PRESETS.map((p) => [p.key, summary(train(p.cfg), p.cfg.es)]));

  it("training data grows by adding points to the same pool", () => {
    const a = trainData(20, 0.3), b = trainData(80, 0.3);
    expect(b.x.slice(0, 20)).toEqual(a.x);
    expect(b.y.slice(0, 20)).toEqual(a.y);
  });

  it("no regularisation memorises: train loss far below the noise floor σ² = 0.09, validation well above it", () => {
    expect(runs.overfit.train).toBeLessThan(0.01);
    expect(runs.overfit.val).toBeGreaterThan(2 * 0.09);
    expect(runs.overfit.bestEpoch).toBeLessThan(200); // validation was best early, then got worse
  });

  it("each regulariser lowers the final validation loss and the train–validation gap", () => {
    for (const k of ["wd", "dropout", "noise", "es", "data"]) {
      expect(runs[k].val).toBeLessThan(0.7 * runs.overfit.val);
      expect(runs[k].gap).toBeLessThan(0.6 * runs.overfit.gap);
    }
  });

  it("more data plus early stopping is the best of all presets", () => {
    for (const k of Object.keys(runs)) if (k !== "combo") expect(runs.combo.val).toBeLessThan(runs[k].val);
  });

  it("combo caption: the realised label noise is below σ² on the validation set and above it on the 80 training points", () => {
    const noiseMse = (d: { x: number[]; y: number[] }) => mean(d.x.map((x, i) => (Math.sin(Math.PI * x) - d.y[i]) ** 2));
    expect(noiseMse(valData(0.3))).toBeLessThan(0.09);
    expect(noiseMse(trainData(80, 0.3))).toBeGreaterThan(0.09);
    expect(runs.combo.val).toBeLessThan(runs.combo.train);
  });

  it("weight decay shrinks the weights", () => {
    const a = train(PRESETS[0].cfg), b = train(PRESETS[1].cfg);
    expect(b.wNorm).toBeLessThan(0.5 * a.wNorm);
  });

  it("the clean training loss is measured without dropout or input noise", () => {
    const run = train({ ...BASE, drop: 0.1 });
    const tr = trainData(BASE.n, BASE.noise);
    expect(mse(run.net, tr)).toBeCloseTo(run.train[run.stop], 12);
  });
});

describe("double descent (random ReLU features)", () => {
  it("Cholesky solve matches a hand-solved system", () => {
    // [[4, 2], [2, 3]] x = [2, 1] → x = (0.5, 0)
    const x = cholSolve([[4, 2], [2, 3]], [2, 1]);
    expect(x[0]).toBeCloseTo(0.5, 12);
    expect(x[1]).toBeCloseTo(0, 12);
  });

  it("the n × n and p × p ridge formulas give the same weights", () => {
    const f = makeFeats(30, 1), d = ddData(12, 2);
    const Phi = d.x.map((x) => featRow(f, x));
    const lam = 0.05;
    const a = fitFeatures(Phi, d.y, lam); // p ≥ n: kernel form
    // direct p × p form: (ΦᵀΦ + λI) a = Φᵀ y
    const p = 30, A = Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => Phi.reduce((s, r) => s + r[i] * r[j], 0) + (i === j ? lam : 0)));
    const b = Array.from({ length: p }, (_, i) => Phi.reduce((s, r, k) => s + r[i] * d.y[k], 0));
    const a2 = cholSolve(A, b);
    a.forEach((v, i) => expect(v).toBeCloseTo(a2[i], 6));
  });

  it("the min-norm solution interpolates the training data when p is comfortably above n", () => {
    for (const p of [50, 100, 200]) for (const s of [0, 1, 2]) expect(ddOne(p, s).trainMinNorm).toBeLessThan(1e-8);
  });

  it("at p = n every draw has 1–3 dead ReLU features, so the min-norm fit cannot quite interpolate (as the captions say)", () => {
    for (let s = 0; s < 8; s++) {
      const f = makeFeats(DD_N, 1000 + s), d = ddData(DD_N, 3000 + s);
      const Phi = d.x.map((x) => featRow(f, x));
      const dead = Array.from({ length: DD_N }, (_, k) => Phi.every((r) => r[k] === 0)).filter(Boolean).length;
      expect(dead).toBeGreaterThanOrEqual(1);
      expect(dead).toBeLessThanOrEqual(3);
      expect(ddOne(DD_N, s).trainMinNorm).toBeGreaterThan(1e-6);
    }
  });

  const curve = ddCurve();
  const at = (p: number) => curve.find((c) => c.p === p)!;

  it("the averaged test error peaks near p = n and is higher there than at n/2 and at 5n", () => {
    const peak = curve.reduce((a, c) => (c.minNorm > a.minNorm ? c : a));
    expect(peak.p).toBeGreaterThanOrEqual(DD_N - 4);
    expect(peak.p).toBeLessThanOrEqual(DD_N + 7);
    expect(at(DD_N).minNorm).toBeGreaterThan(5 * at(DD_N / 2 + 2).minNorm); // p = 22 is the grid point next to n/2
    expect(at(DD_N).minNorm).toBeGreaterThan(5 * at(5 * DD_N).minNorm);
    expect(at(5 * DD_N).minNorm).toBeLessThan(at(10).minNorm); // the second descent goes below the first minimum region
  });

  it("tuned ridge removes the peak: no bump near p = n and lower error everywhere", () => {
    for (const c of curve) expect(c.ridge).toBeLessThanOrEqual(c.minNorm * 1.0001);
    expect(at(DD_N).ridge).toBeLessThan(0.05 * at(DD_N).minNorm);
    // with λ tuned for every p, more features never hurt by more than seed noise (a few per cent)
    const r = curve.map((c) => c.ridge);
    for (let i = 1; i < r.length; i++) expect(r[i]).toBeLessThan(1.05 * Math.min(...r.slice(0, i)));
  });

  it("the min-norm weight norm also peaks near the threshold", () => {
    const peak = curve.reduce((a, c) => (c.normMinNorm > a.normMinNorm ? c : a));
    expect(Math.abs(peak.p - DD_N)).toBeLessThanOrEqual(7);
    expect(DD_PS).toContain(DD_N);
    expect(mean([1, 2, 3])).toBe(2);
  });
});
