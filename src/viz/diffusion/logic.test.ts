import { describe, expect, it } from "vitest";
import {
  alphaBarsFromBetas, cfg, cosineBetas, ddimStep, epsExact, linearBetas, noise, predictX0, qSample, quality, restrict,
  ringMixture, sample, sampleData, schedule, snr, timesteps, tinyImage, vTarget, x0FromV, type Mixture,
} from "./logic";

const close = (a: number, b: number, eps = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(eps);
const rel = (a: number, b: number, r = 1e-6) => expect(Math.abs(a - b) / Math.abs(b)).toBeLessThan(r);

describe("schedules", () => {
  it("linear betas run from 1e-4 to 0.02", () => {
    const b = linearBetas(1000);
    expect(b.length).toBe(1000);
    close(b[0], 1e-4);
    close(b[999], 0.02);
  });
  it("ᾱ is the running product of (1 − β)", () => {
    const ab = alphaBarsFromBetas([0.1, 0.2, 0.5]);
    close(ab[0], 0.9);
    close(ab[1], 0.9 * 0.8);
    close(ab[2], 0.9 * 0.8 * 0.5);
  });
  it("linear ᾱ matches numpy reference values", () => {
    const ab = schedule("linear");
    close(ab[0], 0.9999);
    rel(ab[249], 0.524085374, 1e-6);
    rel(ab[499], 0.0785872429, 1e-6);
    rel(ab[999], 4.03582977e-5, 1e-5);
  });
  it("cosine ᾱ falls more slowly than linear in the middle", () => {
    const ab = schedule("cosine");
    rel(ab[249], 0.847012161, 1e-6);
    rel(ab[499], 0.49384359, 1e-6);
    expect(ab[499]).toBeGreaterThan(schedule("linear")[499]);
    expect(cosineBetas().every((b) => b <= 0.999)).toBe(true);
  });
  it("Stable Diffusion's scaled-linear schedule leaves signal at the last step", () => {
    const ab = schedule("scaled");
    rel(ab[999], 0.0046601, 1e-4);
    rel(Math.sqrt(ab[999]), 0.068265, 1e-4); // √ᾱ_T ≈ 0.068, so the terminal SNR is not zero
  });
  it("SNR = ᾱ / (1 − ᾱ); 1 at ᾱ = 0.5", () => {
    close(snr(0.5), 1);
    close(snr(0.9), 9);
  });
});

describe("forward process and targets", () => {
  it("worked example on the page: x₀ = 0.8, ε = 0.5 at linear t = 500", () => {
    const ab = schedule("linear")[499];
    close(qSample(0.8, ab, 0.5), Math.sqrt(ab) * 0.8 + Math.sqrt(1 - ab) * 0.5);
    close(qSample(0.8, ab, 0.5), 0.70422, 1e-4); // 0.280 × 0.8 + 0.960 × 0.5
  });
  it("predictX0 inverts qSample when ε is exact", () => {
    for (const ab of [0.999, 0.5, 0.01]) close(predictX0(qSample(0.37, ab, -1.2), -1.2, ab), 0.37, 1e-9);
  });
  it("v-prediction round-trips to x₀", () => {
    for (const ab of [0.99, 0.3, 1e-4]) {
      const xt = qSample(-0.6, ab, 0.9);
      close(x0FromV(xt, vTarget(-0.6, 0.9, ab), ab), -0.6, 1e-9);
    }
  });
});

describe("exact denoiser on a mixture", () => {
  const one: Mixture = { means: [[0.5, -0.3]], std: 0.2, weights: [1], cls: [0] };
  it("one Gaussian: ε̂ = √(1 − ᾱ)(x − √ᾱ μ) / (ᾱσ² + 1 − ᾱ)", () => {
    const ab = 0.4, x: [number, number] = [1.1, 0.2];
    const v = ab * 0.04 + 0.6;
    const e = epsExact(x, ab, one);
    close(e[0], (Math.sqrt(0.6) * (1.1 - Math.sqrt(ab) * 0.5)) / v);
    close(e[1], (Math.sqrt(0.6) * (0.2 - Math.sqrt(ab) * -0.3)) / v);
  });
  it("two copies of the same blob give the same answer as one", () => {
    const two: Mixture = { means: [[0.5, -0.3], [0.5, -0.3]], std: 0.2, weights: [0.5, 0.5], cls: [0, 1] };
    const a = epsExact([0.3, 0.9], 0.7, one), b = epsExact([0.3, 0.9], 0.7, two);
    close(a[0], b[0]);
    close(a[1], b[1]);
  });
  it("at pure noise (ᾱ → 0) ε̂ ≈ x", () => {
    const e = epsExact([1.3, -0.4], 1e-8, ringMixture());
    close(e[0], 1.3, 1e-3);
    close(e[1], -0.4, 1e-3);
  });
  it("restrict keeps one class and renormalises", () => {
    const a = restrict(ringMixture(), 0);
    expect(a.means.length).toBe(4);
    close(a.weights.reduce((s, w) => s + w, 0), 1);
  });
  it("CFG: w = 0 is unconditional, w = 1 is conditional, w = 3 extrapolates", () => {
    const u: [number, number] = [1, 2], c: [number, number] = [2, 0];
    expect(cfg(u, c, 0)).toEqual(u);
    expect(cfg(u, c, 1)).toEqual(c);
    expect(cfg(u, c, 3)).toEqual([4, -4]);
  });
});

describe("samplers", () => {
  it("timesteps: S evenly spread steps from T−1 down", () => {
    expect(timesteps(1000, 1)).toEqual([999]);
    expect(timesteps(1000, 4)).toEqual([999, 749, 499, 249]);
    const all = timesteps(1000, 1000);
    expect(all[0]).toBe(999);
    expect(all.at(-1)).toBe(0);
  });
  it("a DDIM step with the exact ε of a single point lands on it in one step", () => {
    const ab = 0.2, x0 = 0.7, e = -0.4;
    close(ddimStep(qSample(x0, ab, e), e, ab, 1, 0), x0, 1e-12);
  });
  it("η = 0 keeps the same noise direction: DDIM step formula", () => {
    const ab = 0.3, abPrev = 0.6, x = 0.9, e = 0.25;
    const x0 = predictX0(x, e, ab);
    close(ddimStep(x, e, ab, abPrev, 0), Math.sqrt(abPrev) * x0 + Math.sqrt(1 - abPrev) * e);
  });
  it("η = 1 uses the DDPM posterior variance β̃", () => {
    const ab = 0.3, abPrev = 0.6, x = 0.9, e = 0.25;
    const beta = 1 - ab / abPrev;
    const tilde = ((1 - abPrev) / (1 - ab)) * beta;
    const noisy = ddimStep(x, e, ab, abPrev, 1, 1), clean = ddimStep(x, e, ab, abPrev, 1, 0);
    close(noisy - clean, Math.sqrt(tilde));
  });
  it("one DDIM step from pure noise collapses to the mean of the data (the blur problem)", () => {
    const m = ringMixture();
    const frames = sample(m, schedule("linear"), noise(200, 1), { steps: 1, eta: 0, cls: null, w: 1 });
    const last = frames.at(-1)!.x;
    const r = last.reduce((s, p) => s + Math.hypot(p[0], p[1]), 0) / last.length;
    expect(r).toBeLessThan(0.1); // the ring has radius 1, but every point lands near the centre
  });
  it("DDIM: 50 steps (linear) or 20 steps (cosine) put nearly all points on the data; 4 steps do not", () => {
    const m = ringMixture();
    const frames = sample(m, schedule("cosine"), noise(300, 2), { steps: 20, eta: 0, cls: null, w: 1 });
    expect(frames.length).toBe(21);
    expect(quality(frames.at(-1)!.x, m).onData).toBeGreaterThan(0.95);
    expect(quality(sample(m, schedule("linear"), noise(300, 2), { steps: 50, eta: 0, cls: null, w: 1 }).at(-1)!.x, m).onData).toBeGreaterThan(0.95);
    expect(quality(sample(m, schedule("linear"), noise(300, 2), { steps: 4, eta: 0, cls: null, w: 1 }).at(-1)!.x, m).onData).toBeLessThan(0.2);
  });
  it("DDPM with 1000 steps also lands on the data", () => {
    const m = ringMixture();
    const frames = sample(m, schedule("linear"), noise(200, 3), { steps: 1000, eta: 1, cls: null, w: 1 });
    expect(quality(frames.at(-1)!.x, m).onData).toBeGreaterThan(0.9);
  });
  it("a single Gaussian target: DDIM 50 steps recovers its mean and spread", () => {
    const g: Mixture = { means: [[0.6, -0.4]], std: 0.3, weights: [1], cls: [0] };
    const pts = sample(g, schedule("linear"), noise(2000, 4), { steps: 50, eta: 0, cls: null, w: 1 }).at(-1)!.x;
    const mx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
    const sx = Math.sqrt(pts.reduce((s, p) => s + (p[0] - mx) ** 2, 0) / pts.length);
    close(mx, 0.6, 0.03);
    close(sx, 0.3, 0.03);
  });
  it("guidance towards class A: almost all points on class A blobs", () => {
    const m = ringMixture();
    const pts = sample(m, schedule("linear"), noise(300, 5), { steps: 20, eta: 0, cls: 0, w: 1 }).at(-1)!.x;
    expect(quality(pts, m, 0).onData).toBeGreaterThan(0.9);
  });
  it("strong guidance (w = 4) squeezes the points: less spread than w = 1", () => {
    const m = ringMixture();
    const run = (w: number) => quality(sample(m, schedule("linear"), noise(300, 5), { steps: 50, eta: 0, cls: 0, w }).at(-1)!.x, m, 0).spread;
    expect(run(4)).toBeLessThan(0.8 * run(1));
  });
  it("data samples sit on the ring", () => {
    const m = ringMixture();
    const q = quality(sampleData(m, 500, 1), m);
    expect(q.onData).toBeGreaterThan(0.97);
    close(q.spread, 1, 0.15);
  });
});

describe("tiny image", () => {
  it("is 16 × 16 with values in [−1, 1]", () => {
    const img = tinyImage();
    expect(img.length).toBe(16);
    expect(img.every((r) => r.length === 16 && r.every((v) => v >= -1 && v <= 1))).toBe(true);
  });
});
