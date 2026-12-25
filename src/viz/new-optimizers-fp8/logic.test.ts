import { describe, expect, it } from "vitest";
import {
  BASELINE, DEMO_SV, MUON, amax, band, demoGradient, demoTensor, fixedPoints, matmul, newtonSchulz, orthoError, phi,
  polar, pow2Scale, quantize, roundTo, singularValues, transpose, window,
} from "./logic";

const close = (a: number[], b: number[], tol = 1e-9) => a.forEach((x, i) => expect(x).toBeCloseTo(b[i], -Math.log10(tol)));

describe("Newton–Schulz maths", () => {
  it("matmul and transpose by hand", () => {
    expect(matmul([[1, 2], [3, 4]], [[5], [6]])).toEqual([[17], [39]]);
    expect(transpose([[1, 2, 3]])).toEqual([[1], [2], [3]]);
  });

  it("phi: Muon's quintic leaves 1 at 0.701, the baseline fixes 1", () => {
    expect(phi(1, MUON)).toBeCloseTo(3.4445 - 4.775 + 2.0315, 12);
    expect(phi(1, MUON)).toBeCloseTo(0.701, 12);
    expect(phi(1, BASELINE)).toBe(1);
    expect(phi(0.5, BASELINE)).toBeCloseTo(1 - 0.1875 + 0.015625, 12);
  });

  it("fixed points: baseline 1 and √2, Muon ≈ 0.868 (unstable) and ≈ 1.264", () => {
    close(fixedPoints(BASELINE), [1, Math.SQRT2]);
    const [p, q] = fixedPoints(MUON);
    expect(p).toBeCloseTo(0.868, 3);
    expect(q).toBeCloseTo(1.2637, 3);
    expect(phi(p, MUON)).toBeCloseTo(p, 10);
  });

  it("Muon's iteration keeps singular values in a band around 1 instead of converging", () => {
    const [lo, hi] = band(MUON, 30, 0.05);
    expect(lo).toBeGreaterThan(0.67);
    expect(hi).toBeLessThan(1.14);
    const [lo5, hi5] = band(MUON, 5, 0.002); // page text: 5 iterations take σ ≥ 0.002 into about 0.68–1.2
    expect(lo5).toBeGreaterThan(0.67);
    expect(hi5).toBeLessThan(1.21);
    const [blo, bhi] = band(BASELINE, 30, 0.05);
    expect(blo).toBeCloseTo(1, 6);
    expect(bhi).toBeCloseTo(1, 6);
  });

  it("the demo gradient has the chosen singular values (checked by the tested SVD)", () => {
    close(singularValues(demoGradient()), DEMO_SV, 1e-8);
    expect(demoGradient().length).toBe(8);
    expect(demoGradient()[0].length).toBe(6);
  });

  it("step 0 is G / ‖G‖_F; each step applies phi to every singular value", () => {
    const G = demoGradient();
    const f = Math.hypot(...DEMO_SV);
    const its = newtonSchulz(G, 5);
    let s = DEMO_SV.map((x) => x / f);
    close(singularValues(its[0]), s, 1e-9);
    for (let k = 1; k <= 5; k++) {
      s = s.map((x) => phi(x, MUON));
      const want = [...s].sort((a, b) => b - a);
      close(singularValues(its[k]), want, 1e-7);
    }
  });

  it("after 5 Muon steps every singular value is in [0.68, 1.14]: condition number 120 → under 1.7", () => {
    const sv = singularValues(newtonSchulz(demoGradient(), 5)[5]);
    for (const x of sv) { expect(x).toBeGreaterThan(0.68); expect(x).toBeLessThan(1.14); }
    expect(sv[0] / sv[sv.length - 1]).toBeLessThan(1.7);
  });

  it("orthogonality error drops; the baseline reaches U Vᵀ itself", () => {
    const G = demoGradient();
    const m = newtonSchulz(G, 5);
    expect(orthoError(m[5], G)).toBeLessThan(orthoError(m[0], G) / 3);
    const b = newtonSchulz(G, 12, BASELINE);
    expect(orthoError(b[12], G)).toBeLessThan(1e-6);
    close(singularValues(polar(G)), [1, 1, 1, 1, 1, 1], 1e-9);
  });

  it("works on wide matrices: NS(Gᵀ) = NS(G)ᵀ, shapes kept", () => {
    const G = demoGradient();
    const a = newtonSchulz(G, 3)[3], b = newtonSchulz(transpose(G), 3)[3];
    expect(b.length).toBe(6);
    expect(b[0].length).toBe(8);
    a.forEach((r, i) => r.forEach((x, j) => expect(b[j][i]).toBeCloseTo(x, 10)));
  });

  it("scale invariance: NS(5G) = NS(G)", () => {
    const G = demoGradient();
    const a = newtonSchulz(G, 5)[5], b = newtonSchulz(G.map((r) => r.map((x) => 5 * x)), 5)[5];
    a.forEach((r, i) => r.forEach((x, j) => expect(b[i][j]).toBeCloseTo(x, 9)));
  });
});

describe("FP8 / FP4 rounding, hand values", () => {
  it("E4M3: round to nearest even, subnormals, saturation to 448", () => {
    const cases: [number, number][] = [
      [0.1, 0.1015625], // 13/128: step 2^-7 between 1/16 and 1/8
      [1.07, 1.125], // step 1/8 in [1, 2)
      [-3.3, -3.25],
      [0.017, 0.017578125], // 9 · 2^-9
      [2 ** -9, 2 ** -9], // smallest subnormal
      [0.0029, 2 ** -9], // 1.48 · 2^-9 → 1 · 2^-9
      [2 ** -10, 0], // exactly half the smallest subnormal: tie → 0 (even)
      [3e-4, 0],
      [464, 448], // between 448 and (unrepresentable) 480: tie → even mantissa
      [480, 448],
      [500, 448], // saturate, not NaN
    ];
    for (const [x, y] of cases) expect(roundTo(x, "e4m3")).toBe(y);
  });

  it("E5M2 and E2M1 hand values", () => {
    expect(roundTo(0.1, "e5m2")).toBe(0.09375);
    expect(roundTo(60000, "e5m2")).toBe(57344);
    expect(roundTo(2 ** -16, "e5m2")).toBe(2 ** -16);
    const fp4: [number, number][] = [[2.5, 2], [5, 4], [0.25, 0], [0.75, 1], [1.25, 1], [7, 6], [-0.6, -0.5]];
    for (const [x, y] of fp4) expect(roundTo(x, "e2m1")).toBe(y);
  });

  it("representable window without scaling", () => {
    expect(window("e4m3", 1)).toEqual([2 ** -10, 448]);
    expect(window("e2m1", 2)).toEqual([0.125, 3]);
  });
});

describe("scaling modes", () => {
  it("power-of-two block scale: the block max lands in (max/2, max]", () => {
    expect(pow2Scale(300, 448)).toBe(1);
    expect(pow2Scale(3, 448)).toBe(128);
    expect(pow2Scale(0, 448)).toBe(1);
    for (const a of [1e-6, 0.37, 5, 449, 1e4]) {
      const s = pow2Scale(a, 448);
      expect(a * s).toBeLessThanOrEqual(448);
      expect(a * s).toBeGreaterThan(224);
      expect(Number.isInteger(Math.log2(s))).toBe(true);
    }
  });

  it("per-tensor scale maps amax exactly to 448: nothing saturates", () => {
    const x = demoTensor("act", 100);
    const q = quantize(x, "e4m3", "tensor");
    expect(q.nSat).toBe(0);
    expect(q.scale[0]).toBeCloseTo(448 / amax(x), 12);
    expect(Math.max(...q.deq.map(Math.abs))).toBeCloseTo(amax(x), 10);
  });

  it("delayed scaling with a stale amax: history 300, new outlier 1200 → clipped to 300 (75% error)", () => {
    const x = [1200, 300, 1];
    const q = quantize(x, "e4m3", "delayed", 300 / 1200);
    expect(q.scale[0]).toBeCloseTo(448 / 300, 12);
    expect(q.saturated).toEqual([true, false, false]);
    expect(q.deq[0]).toBeCloseTo(300, 9);
    expect(Math.abs(q.deq[0] - 1200) / 1200).toBeCloseTo(0.75, 9);
  });

  it("gradients span ~7 decades: E4M3 without a scale flushes almost all to 0, E5M2 + per-tensor keeps all", () => {
    const g = demoTensor("grad", 0);
    expect(quantize(g, "e4m3", "none").nZero).toBeGreaterThan(200);
    expect(quantize(g, "e5m2", "tensor").nZero).toBe(0);
    expect(quantize(g, "e4m3", "tensor").nZero).toBeGreaterThan(0);
  });

  it("FP4 with outliers: blocks keep far more values than one per-tensor scale", () => {
    const x = demoTensor("act", 100);
    const t = quantize(x, "e2m1", "tensor"), mx = quantize(x, "e2m1", "mx32"), nv = quantize(x, "e2m1", "nv16");
    expect(t.nZero).toBeGreaterThan(240);
    expect(mx.nZero).toBeLessThan(t.nZero - 50);
    expect(nv.nZero).toBeLessThan(mx.nZero);
    expect(nv.relErr).toBeLessThan(t.relErr);
  });

  it("NVFP4 style: block scales are E4M3 numbers times one FP32 scale; a rounded-down scale clips by < 1/16", () => {
    const x = demoTensor("act", 10);
    const q = quantize(x, "e2m1", "nv16");
    const g = amax(x) / (6 * 448);
    for (let b = 0; b < x.length; b += 16) {
      const d = 1 / (q.scale[b] * g);
      expect(roundTo(d, "e4m3")).toBeCloseTo(d, 9);
    }
    x.forEach((v, i) => { if (q.saturated[i]) expect(Math.abs(q.deq[i] - v) / Math.abs(v)).toBeLessThan(1 / 16); });
  });

  it("an all-zero block stays zero and does not count as flushed", () => {
    const x = new Array(64).fill(0);
    x[40] = 3;
    const q = quantize(x, "e4m3", "mx32");
    expect(q.scale[0]).toBe(1);
    expect(q.nZero).toBe(0);
    expect(q.deq[40]).toBe(3);
  });
});
