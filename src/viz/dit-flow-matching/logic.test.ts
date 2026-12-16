import { describe, expect, it } from "vitest";
import {
  BASELINE, BASELINE_TOKENS, MODES, PRESETS, attnFlops, coefs, curvature, dataMean, dist, euler, linearFlops, noiseSamples,
  pathStats, reflowLine, rk4, tokenCount, velocity, type Mode, type Vec,
} from "./logic";

const close = (a: number, b: number, eps = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(eps);
const closeV = (p: Vec, q: Vec, eps = 1e-9) => { close(p[0], q[0], eps); close(p[1], q[1], eps); };

describe("path coefficients", () => {
  it("all paths go from data (t = 0) to noise (t = 1)", () => {
    for (const k of ["rf", "cos", "ddpm"] as const) {
      close(coefs(k, 0).a, 1); close(coefs(k, 0).b, 0);
    }
    for (const k of ["rf", "cos"] as const) { close(coefs(k, 1).a, 0); close(coefs(k, 1).b, 1); }
    // DDPM-style schedule never reaches pure noise: a(1) = exp(−0.25·19.9 − 0.05) = exp(−5.025) ≈ 0.0066
    close(coefs("ddpm", 1).a, Math.exp(-5.025), 1e-12);
  });
  it("diffusion paths keep a² + b² = 1; the straight one has a + b = 1 instead", () => {
    for (const t of [0.1, 0.5, 0.9]) {
      for (const k of ["cos", "ddpm"] as const) { const v = coefs(k, t); close(v.a * v.a + v.b * v.b, 1); }
      const r = coefs("rf", t);
      close(r.a + r.b, 1);
    }
  });
  it("derivatives match finite differences; b·b' is finite at t = 0", () => {
    for (const k of ["rf", "cos", "ddpm"] as const) {
      const t = 0.37, h = 1e-6;
      close(coefs(k, t).da, (coefs(k, t + h).a - coefs(k, t - h).a) / (2 * h), 1e-6);
      close(coefs(k, t).db, (coefs(k, t + h).b - coefs(k, t - h).b) / (2 * h), 1e-5);
      close(coefs(k, t).bdb, coefs(k, t).b * coefs(k, t).db, 1e-12);
    }
    expect(Number.isFinite(coefs("ddpm", 0).bdb)).toBe(true);
  });
});

describe("exact velocity", () => {
  const point: Mode[] = [{ mu: [1.5, -0.5], s: 0, w: 1 }];
  it("point mass, straight path: v(x, t) = (x − mu) / t, so one Euler step from t = 1 lands on mu", () => {
    const x: Vec = [0.3, 0.8];
    closeV(velocity(x, 0.5, "rf", point), [(0.3 - 1.5) / 0.5, (0.8 + 0.5) / 0.5]);
    const p = euler([0.7, -1.2], 1, "rf", point);
    closeV(p[1], [1.5, -0.5]);
  });
  it("at t = 1 the straight-path velocity is x − data mean, so 1 Euler step gives the data mean for every start", () => {
    const m = dataMean();
    closeV(m, [0, (0.96 + 0.96 - 1.44) / 3]);
    for (const x of noiseSamples(5)) {
      closeV(velocity(x, 1, "rf"), [x[0] - m[0], x[1] - m[1]]);
      closeV(euler(x, 1, "rf")[1], m);
    }
  });
  it("at t = 1 the cosine-path velocity is −(π/2)·mean, so 1 Euler step only shifts the noise", () => {
    const m = dataMean();
    const x: Vec = [0.4, -1.1];
    closeV(velocity(x, 1, "cos"), [-(Math.PI / 2) * m[0], -(Math.PI / 2) * m[1]]);
    closeV(euler(x, 1, "cos")[1], [x[0] + (Math.PI / 2) * m[0], x[1] + (Math.PI / 2) * m[1]]);
  });
  it("single Gaussian: the exact flow maps x1 to mu + s·(x1 − a1·mu)/sigma1 on every path", () => {
    const g: Mode[] = [{ mu: [1, 2], s: 0.5, w: 1 }];
    const x1: Vec = [0.8, -1.3];
    for (const k of ["rf", "cos", "ddpm"] as const) {
      const { a, b } = coefs(k, 1);
      const sig = Math.sqrt(a * a * 0.25 + b * b);
      const end = rk4(x1, 400, k, g).at(-1)!;
      closeV(end, [1 + (0.5 * (x1[0] - a * 1)) / sig, 2 + (0.5 * (x1[1] - a * 2)) / sig], 1e-5);
    }
  });
  it("velocity matches the derivative of a trajectory (consistency of the ODE)", () => {
    const x1: Vec = [0.5, 0.5];
    const p = rk4(x1, 1000, "rf");
    // around t = 0.5 (index 500): (x(t − h) − x(t + h)) / (2h) ≈ −dx/dt reversed; time decreases with the index
    const h = 1 / 1000;
    const fd: Vec = [(p[499][0] - p[501][0]) / (2 * h), (p[499][1] - p[501][1]) / (2 * h)];
    closeV(fd, velocity(p[500], 0.5, "rf"), 1e-3);
  });
});

describe("sampling error and curvature", () => {
  const starts = noiseSamples(24);
  it("Euler error shrinks with more steps, on both paths", () => {
    for (const k of ["rf", "cos", "ddpm"] as const) {
      const e1 = pathStats(starts, 1, k).err, e4 = pathStats(starts, 4, k).err, e50 = pathStats(starts, 50, k).err;
      expect(e4).toBeLessThan(e1);
      expect(e50).toBeLessThan(e4);
      expect(e50).toBeLessThan(0.1);
    }
  });
  it("straight path: smaller Euler error than the DDPM-style diffusion path at few steps (2–8)", () => {
    for (const n of [2, 3, 4, 6, 8]) expect(pathStats(starts, n, "rf").err).toBeLessThan(pathStats(starts, n, "ddpm").err);
  });
  it("first-flow marginal paths are not straight: they bend more than the diffusion ones (length / chord)", () => {
    expect(pathStats(starts, 4, "rf").curv).toBeGreaterThan(1.3);
    expect(pathStats(starts, 4, "rf").curv).toBeGreaterThan(pathStats(starts, 4, "ddpm").curv);
  });
  it("but the cosine schedule is also easy for Euler in this toy (the schedule matters)", () => {
    for (const n of [4, 8, 20]) expect(pathStats(starts, n, "cos").err).toBeLessThan(pathStats(starts, n, "ddpm").err);
  });
  it("idealised reflow: straight lines, so every step count lands exactly on the end point", () => {
    const x1: Vec = [0.3, -0.7], end: Vec = [1.3, 0.9];
    for (const n of [1, 3, 50]) closeV(reflowLine(x1, end, n).at(-1)!, end);
    close(curvature(reflowLine(x1, end, 7)), 1);
  });
  it("reference endpoints land near a data mode", () => {
    for (const k of ["rf", "cos", "ddpm"] as const) {
      const ends = pathStats(starts, 10, k).ref.map((p) => p.at(-1)!);
      for (const e of ends) expect(Math.min(...MODES.map((m) => dist(e, m.mu)))).toBeLessThan(0.8);
    }
  });
  it("curvature of a straight polyline is 1, of a right angle √2", () => {
    close(curvature([[0, 0], [1, 1], [2, 2]]), 1);
    close(curvature([[0, 0], [1, 0], [1, 1]]), 2 / Math.SQRT2);
  });
  it("noise samples look standard normal", () => {
    const s = noiseSamples(4000, 3);
    const mx = s.reduce((a, p) => a + p[0], 0) / s.length;
    const vx = s.reduce((a, p) => a + p[0] * p[0], 0) / s.length;
    expect(Math.abs(mx)).toBeLessThan(0.06);
    expect(Math.abs(vx - 1)).toBeLessThan(0.08);
  });
});

describe("token counts", () => {
  it("baseline 512² image, VAE ×8, patch 2: 32 × 32 = 1,024 tokens", () => {
    const c = tokenCount(BASELINE);
    expect([c.latH, c.latW, c.tokens, c.exact]).toEqual([64, 64, BASELINE_TOKENS, true]);
  });
  it("DiT-XL/2 at 256²: 32 × 32 latent, 16 × 16 = 256 tokens", () => {
    const c = tokenCount(PRESETS.dit);
    expect([c.latH, c.tokens]).toEqual([32, 256]);
  });
  it("SD3 / FLUX at 1024²: 128 × 128 latent, 4,096 tokens", () => {
    expect(tokenCount(PRESETS.sd3).tokens).toBe(4096);
  });
  it("CogVideoX-5B: 49 frames → 13 latent frames; 60 × 90 latent → 30 × 45; 17,550 tokens", () => {
    const c = tokenCount(PRESETS.cog);
    expect([c.latT, c.latH, c.latW, c.gH, c.gW, c.tokens, c.exact]).toEqual([13, 60, 90, 30, 45, 17550, true]);
  });
  it("Wan 2.1 720p, 81 frames: 21 × 45 × 80 = 75,600 tokens", () => {
    const c = tokenCount(PRESETS.wan);
    expect([c.latT, c.gH, c.gW, c.tokens]).toEqual([21, 45, 80, 75600]);
  });
  it("HunyuanVideo 720p, 129 frames: 33 × 45 × 80 = 118,800 tokens", () => {
    const c = tokenCount(PRESETS.hunyuan);
    expect([c.latT, c.perFrame, c.tokens]).toEqual([33, 3600, 118800]);
  });
  it("LTX-Video 768 × 512, 121 frames: 16 × 16 × 24 = 6,144 tokens (8,192 pixels per token)", () => {
    const c = tokenCount(PRESETS.ltx);
    expect([c.latT, c.latH, c.latW, c.tokens]).toEqual([16, 16, 24, 6144]);
    close((768 * 512 * 121) / c.tokens, 8192 * (121 / 128));
  });
  it("flags sizes that do not divide evenly", () => {
    expect(tokenCount({ ...PRESETS.hunyuan, vaeS: 32, patchS: 1 }).exact).toBe(false); // 720 / 32 = 22.5
    expect(tokenCount({ ...PRESETS.wan, frames: 80 }).exact).toBe(false);
  });
  it("attention cost ratio vs baseline: HunyuanVideo ≈ 13,460×", () => {
    const r = (tokenCount(PRESETS.hunyuan).tokens / BASELINE_TOKENS) ** 2;
    expect(Math.round(r)).toBe(13460); // (118,800 / 1,024)² = 116.02² ≈ 13,460
  });
  it("FLOP helpers", () => {
    expect(attnFlops(4096, 3072)).toBe(4 * 4096 * 4096 * 3072); // ≈ 2.06e11 per layer
    close(attnFlops(118800, 3072) / 1e12, 173.4, 0.1);
    close(linearFlops(12e9, 4096) / 1e12, 98.3, 0.1);
  });
});
