import { describe, expect, it } from "vitest";
import {
  argmin, ce, dCe, dFocal, dHuber, dSmoothedCe, focal, huber, mae, mse, sample, smoothTarget, smoothedCe,
} from "./logic";

const num = (f: (x: number) => number, x: number, h = 1e-6) => (f(x + h) - f(x - h)) / (2 * h);

describe("classification losses", () => {
  it("cross-entropy by hand", () => {
    expect(ce(0.9)).toBeCloseTo(0.10536, 5);
    expect(ce(0.1)).toBeCloseTo(2.30259, 5);
    expect(ce(1)).toBeCloseTo(0, 9);
  });

  it("focal = (1 − p)^γ · CE", () => {
    expect(focal(0.9, 2)).toBeCloseTo(0.01 * 0.10536, 6);
    expect(focal(0.1, 2)).toBeCloseTo(0.81 * 2.30259, 5);
    expect(focal(0.3, 0)).toBeCloseTo(ce(0.3), 12);
    expect(focal(0.9, 2, 0.25)).toBeCloseTo(0.25 * 0.01 * 0.10536, 6);
    // easy example: 100× less loss than CE at γ = 2, p = 0.9
    expect(ce(0.9) / focal(0.9, 2)).toBeCloseTo(100, 6);
  });

  it("label smoothing: ε = 0 is plain CE", () => {
    expect(smoothedCe(0.7, 0, 10)).toBeCloseTo(ce(0.7), 12);
  });

  it("label smoothing by hand (ε = 0.1, K = 10, p = 0.9)", () => {
    // 0.91·(−ln 0.9) + 0.09·(−ln(0.1/9))
    const want = 0.91 * 0.1053605 + 0.09 * Math.log(90);
    expect(smoothedCe(0.9, 0.1, 10)).toBeCloseTo(want, 6);
  });

  it("smoothed CE minimum sits at p = 1 − ε + ε/K, not at 1", () => {
    for (const [eps, K] of [[0.1, 10], [0.3, 10], [0.2, 5]]) {
      const pmin = argmin((p) => smoothedCe(p, eps, K), 0.01, 0.9999);
      expect(pmin).toBeCloseTo(smoothTarget(eps, K), 3);
      expect(smoothedCe(0.9999, eps, K)).toBeGreaterThan(smoothedCe(pmin, eps, K));
    }
    expect(smoothTarget(0.1, 10)).toBeCloseTo(0.91, 12);
  });

  it("derivatives match finite differences", () => {
    for (const p of [0.05, 0.3, 0.9]) {
      expect(dCe(p)).toBeCloseTo(num(ce, p), 4);
      expect(dFocal(p, 2)).toBeCloseTo(num((x) => focal(x, 2), p), 4);
      expect(dFocal(p, 0)).toBeCloseTo(dCe(p), 9);
      expect(dSmoothedCe(p, 0.1, 10)).toBeCloseTo(num((x) => smoothedCe(x, 0.1, 10), p), 4);
    }
  });
});

describe("regression losses", () => {
  it("by hand", () => {
    expect(mse(3)).toBe(9);
    expect(mae(-3)).toBe(3);
    expect(huber(0.5, 1)).toBeCloseTo(0.125, 12);
    expect(huber(3, 1)).toBeCloseTo(2.5, 12);
    expect(huber(-3, 1)).toBeCloseTo(2.5, 12);
    expect(huber(1, 1)).toBeCloseTo(0.5, 12); // continuous at |e| = δ
    expect(huber(2, 0.5)).toBeCloseTo(0.5 * 1.75, 12);
  });

  it("Huber gradient is clipped to ±δ", () => {
    expect(dHuber(0.4, 1)).toBeCloseTo(0.4, 12);
    expect(dHuber(5, 1)).toBe(1);
    expect(dHuber(-5, 0.5)).toBe(-0.5);
    expect(dHuber(2, 1)).toBeCloseTo(num((x) => huber(x, 1), 2), 5);
  });

  it("sample gives n + 1 points spanning the interval", () => {
    const s = sample(mse, -3, 3, 6);
    expect(s).toHaveLength(7);
    expect(s[0]).toEqual([-3, 9]);
    expect(s[6]).toEqual([3, 9]);
  });
});
