import { describe, expect, it } from "vitest";
import {
  STREAM, binShares, binomialBand, cuped, cupedFactor, daysNeeded, eventStart, expectedAccuracy, ksCritical, ksPValue, ksStat,
  makeStream, meanVar, nMeans, nProportions, normInv, normals, psi, psiNoise, psiShares, quantileEdges, rng, runMonitor, simulateAA,
  sortNum, srm,
} from "./logic";

const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
const DEF = { window: 7, bins: 10, threshold: 0.1, delay: 7 };

describe("PSI", () => {
  it("matches a hand computation on four equal reference bins", () => {
    // (0.10−0.25)ln(0.4) + (0.20−0.25)ln(0.8) + (0.30−0.25)ln(1.2) + (0.40−0.25)ln(1.6) = 0.1374 + 0.0112 + 0.0091 + 0.0705
    expect(psiShares([0.25, 0.25, 0.25, 0.25], [0.1, 0.2, 0.3, 0.4])).toBeCloseTo(0.228217, 5);
  });

  it("uses numpy-style quantile edges, left-closed bins, and is not symmetric when edges come from the reference", () => {
    expect(quantileEdges(range(1, 10), 2)).toEqual([5.5]);
    expect(binShares(range(1, 20), [5.5])).toEqual([0.25, 0.75]);
    // ref 1..10 → edge 5.5; cur 1..20 → shares (0.25, 0.75): 0.25 ln 2 + 0.25 ln 1.5
    expect(psi(range(1, 10), range(1, 20), 2)).toBeCloseTo(0.25 * Math.log(2) + 0.25 * Math.log(1.5), 9);
    // swapped: ref 1..20 → edge 10.5; cur 1..10 → shares (1, 0): the empty bin is floored at ε = 1e-4 and dominates
    const swapped = 0.5 * Math.log(2) + (1e-4 - 0.5) * Math.log(1e-4 / 0.5);
    expect(psi(range(1, 20), range(1, 10), 2)).toBeCloseTo(swapped, 9);
    expect(swapped).toBeCloseTo(4.6043, 3);
    // a value exactly on an edge goes to the upper bin
    expect(binShares([5.5], [5.5])).toEqual([0, 1]);
  });

  it("is 0 for identical samples, also with ties that merge duplicate edges", () => {
    const ties = sortNum([0, 0, 0, 0, 0, 0, 1, 2, 3, 4]);
    const e = quantileEdges(ties, 5); // numpy: [0, 0, 0.4, 2.2] → duplicates merged
    expect(e.length).toBe(3);
    [0, 0.4, 2.2].forEach((v, i) => expect(e[i]).toBeCloseTo(v, 12));
    expect(psi(ties, ties, 5)).toBe(0);
    expect(psi(sortNum([3, 3, 3]), sortNum([3, 3, 3]), 10)).toBe(0);
  });

  it("noise floor ≈ (B − 1)(1/n + 1/m) when nothing changed", () => {
    const z = normals(rng(5));
    for (const [n, B] of [[1000, 10], [500, 20]] as const) {
      let s = 0;
      const reps = 300;
      for (let r = 0; r < reps; r++) {
        const a = sortNum(Array.from({ length: n }, z)), b = sortNum(Array.from({ length: n }, z));
        s += psi(a, b, B);
      }
      expect(s / reps / psiNoise(B, n, n)).toBeGreaterThan(0.85);
      expect(s / reps / psiNoise(B, n, n)).toBeLessThan(1.2);
    }
  });

  it("a normal mean shift of d standard deviations gives PSI ≈ d² on 10 bins (a bit less)", () => {
    const z = normals(rng(9));
    const a = sortNum(Array.from({ length: 100000 }, z));
    for (const d of [0.32, 0.5]) {
      const b = sortNum(Array.from({ length: 100000 }, () => z() + d));
      const v = psi(a, b, 10);
      expect(v).toBeLessThan(d * d + 0.01);
      expect(v).toBeGreaterThan(d * d * 0.85);
    }
  });
});

describe("KS", () => {
  it("statistic matches hand examples (ties handled with ≤)", () => {
    expect(ksStat([1, 2, 3], [2, 3, 4, 5])).toBeCloseTo(0.5, 12);
    expect(ksStat([1, 2, 3], [1, 2, 3])).toBe(0);
    expect(ksStat([1, 2], [3, 4])).toBe(1);
    expect(ksStat([1, 1, 2], [1, 2, 2])).toBeCloseTo(1 / 3, 12);
  });

  it("asymptotic p-value matches scipy.stats.kstwobign.sf (scipy 1.18)", () => {
    expect(ksPValue(0.1, 200, 300)).toBeCloseTo(0.1813004, 5);
    expect(ksPValue(0.05, 1000, 1000)).toBeCloseTo(0.1640792, 5);
    expect(ksPValue(0.03, 5000, 8000)).toBeCloseTo(0.0078651, 6);
    expect(ksCritical(0.01, 28000, 7000)).toBeCloseTo(0.02175, 4);
  });
});

describe("drift stream", () => {
  it("reference accuracy matches the analytic accuracy of the toy model", () => {
    const r = runMonitor("seasonal", DEF);
    const want = (5 / 7) * expectedAccuracy(0, 0) + (2 / 7) * expectedAccuracy(STREAM.weekendShift, 0);
    expect(Math.abs(r.refAcc - want)).toBeLessThan(0.01);
    expect(expectedAccuracy(0, 1)).toBeLessThan(expectedAccuracy(0, 0) - 0.1);
  });

  it("a weekly pattern does not alert with a 7-day window, but a 1-day window raises false alarms", () => {
    const w7 = runMonitor("seasonal", DEF);
    expect(w7.psiFalse + w7.ksFalse + w7.accFalse).toBe(0);
    const w1 = runMonitor("seasonal", { ...DEF, window: 1 });
    expect(w1.psiFalse).toBeGreaterThan(8);
    expect(w1.ksFalse).toBeGreaterThan(40);
    expect(eventStart("seasonal")).toBeNull();
    // the caption's claim: with W = 1 PSI fires on weekends only, KS also on plain weekdays (the reference holds weekends)
    const isWe = (d: number) => (d - 1) % 7 >= 5;
    expect(w1.days.filter((d, i) => w1.psiAlert[i]).every(isWe)).toBe(true);
    expect(w1.days.filter((d, i) => w1.ksAlert[i] && !isWe(d)).length).toBeGreaterThan(30);
  });

  it("tour numbers quoted in the captions (default settings W = 7, 10 bins, PSI 0.1, delay 7)", () => {
    const w1 = runMonitor("seasonal", { ...DEF, window: 1 });
    expect([w1.psiFalse, w1.ksFalse, w1.days.length]).toEqual([16, 55, 56]);
    const cov = runMonitor("covariate", DEF);
    expect([cov.ksDetect, cov.psiDetect, cov.accDetect]).toEqual([47, 60, null]);
    expect(cov.refAcc.toFixed(2)).toBe("0.84");
    expect(cov.acc[cov.acc.length - 1].toFixed(2)).toBe("0.90");
    const bug = runMonitor("bug", DEF);
    expect([bug.ksDetect, bug.psiDetect, bug.accLowDay, bug.accDetect]).toEqual([57, 59, 59, 66]);
    const con = runMonitor("concept", DEF);
    expect(Math.max(...con.psi).toFixed(3)).toBe("0.002");
    expect([con.ksDetect, con.psiDetect, con.accLowDay, con.accDetect]).toEqual([null, null, 55, 62]);
    expect(Math.min(...con.acc).toFixed(2)).toBe("0.66");
  });

  it("gradual covariate drift: KS alerts before PSI, accuracy does not fall", () => {
    const r = runMonitor("covariate", DEF);
    expect(r.ksDetect).not.toBeNull();
    expect(r.psiDetect).not.toBeNull();
    expect(r.ksDetect!).toBeLessThan(r.psiDetect!);
    expect(r.accDetect).toBeNull();
    expect(r.acc[r.acc.length - 1]).toBeGreaterThan(r.refAcc);
  });

  it("upstream bug: input monitors fire within days, accuracy only after the label delay", () => {
    for (const delay of [0, 7, 14]) {
      const r = runMonitor("bug", { ...DEF, delay });
      expect(r.ksDetect).toBe(STREAM.bugDay);
      expect(r.psiDetect! - STREAM.bugDay).toBeLessThanOrEqual(3);
      expect(r.accDetect).toBe(r.accLowDay! + delay);
    }
  });

  it("pure concept drift: p(x) is unchanged, so PSI and KS stay silent while accuracy falls", () => {
    const r = runMonitor("concept", DEF);
    expect(r.psiDetect).toBeNull();
    expect(r.ksDetect).toBeNull();
    expect(Math.max(...r.psi)).toBeLessThan(0.01);
    expect(r.accLowDay).not.toBeNull();
    expect(r.acc[r.acc.length - 1]).toBeLessThan(r.refAcc - 0.1);
    // the observed inputs are the same numbers as in the seasonal stream
    expect(makeStream("concept").x[60]).toEqual(makeStream("seasonal").x[60]);
  });
});

describe("A/B planning", () => {
  it("sample size for proportions matches hand values", () => {
    const z2 = (normInv(0.975) + normInv(0.8)) ** 2;
    expect(z2).toBeCloseTo(7.848880, 5);
    // 10% → 12%: 7.84888 · (0.09 + 0.1056) / 0.02² = 3838.1
    expect(nProportions(0.1, 0.02, 0.05, 0.8)).toBeCloseTo(3838.10, 1);
    // 5% → 5.25%: ≈ 122,121 per arm; Kohavi et al.'s 16σ²/Δ² rule gives 121,600
    expect(nProportions(0.05, 0.0025, 0.05, 0.8)).toBeCloseTo(122120.7, 0);
    expect(Math.abs(nProportions(0.05, 0.0025, 0.05, 0.8) / ((16 * 0.05 * 0.95) / 0.0025 ** 2) - 1)).toBeLessThan(0.01);
    // model-serving's 1% → 1.2% example as a two-sided, equal-arms test
    expect(nProportions(0.01, 0.002, 0.05, 0.8)).toBeCloseTo(42690.1, 0);
    expect(nMeans(1, 0.1, 0.05, 0.8)).toBeCloseTo(1569.776, 2);
    expect(nProportions(0.05, 0, 0.05, 0.8)).toBe(Infinity);
    expect(daysNeeded(122121, 20000)).toBe(7);
  });

  it("halving the MDE needs about four times the users", () => {
    const a = nProportions(0.05, 0.005, 0.05, 0.8), b = nProportions(0.05, 0.0025, 0.05, 0.8);
    expect(b / a).toBeGreaterThan(3.8);
    expect(b / a).toBeLessThan(4.1);
  });

  it("CUPED shrinks the variance to exactly (1 − r²) of var(y) and keeps the mean", () => {
    expect(cupedFactor(0.7)).toBeCloseTo(0.51, 12);
    const z = normals(rng(3));
    const x = Array.from({ length: 5000 }, () => 10 + 2 * z());
    const y = x.map((v) => 0.7 * v + 1.43 * z() + 5);
    const { adj, theta } = cuped(y, x);
    const my = meanVar(y), ma = meanVar(adj), mx = meanVar(x);
    let c = 0;
    for (let i = 0; i < x.length; i++) c += (x[i] - mx.mean) * (y[i] - my.mean);
    const r = c / (x.length - 1) / Math.sqrt(mx.variance * my.variance);
    expect(ma.mean).toBeCloseTo(my.mean, 9);
    expect(ma.variance / my.variance).toBeCloseTo(1 - r * r, 9);
    expect(theta).toBeCloseTo(0.7, 1);
  });

  it("SRM p-value matches a hand computation", () => {
    // 50,500 vs 49,500 at 50/50: χ² = 2 · 500² / 50,000 = 10, p = erfc(√5) = 0.0015654
    const a = srm(50500, 49500);
    expect(a.chi2).toBeCloseTo(10, 9);
    expect(a.p).toBeCloseTo(0.0015654, 6);
    // Fabijan et al. (2019): 821,588 vs 815,482 is "less than 1 in 500k"
    expect(srm(821588, 815482).p).toBeLessThan(1 / 500000);
    expect(srm(50000, 50000).p).toBeCloseTo(1, 6);
    // a planned 90/10 split
    expect(srm(9000, 1000, 0.9).chi2).toBeCloseTo(0, 9);
  });

  it("A/A tests: fixed horizon ≈ α within a binomial band; peeking is inflated and grows with the looks", () => {
    const sims = 4000;
    const r = simulateAA({ looks: 14, sims, alpha: 0.05, seed: 1 });
    const [lo, hi] = binomialBand(0.05, sims, 3);
    expect(r.fixed).toBeGreaterThan(lo);
    expect(r.fixed).toBeLessThan(hi);
    expect(r.peek[0]).toBeGreaterThan(lo);
    expect(r.peek[0]).toBeLessThan(hi);
    expect(r.peek[13]).toBeGreaterThan(r.fixed + 0.1);
    for (let k = 1; k < 14; k++) expect(r.peek[k]).toBeGreaterThanOrEqual(r.peek[k - 1]);
    // the Brownian-motion value for 14 looks is ≈ 0.22 (checked with 200k numpy simulations)
    expect(Math.abs(r.peek[13] - 0.22)).toBeLessThan(0.03);
    const one = simulateAA({ looks: 1, sims, alpha: 0.05, seed: 1 });
    expect(one.peek[0]).toBe(one.fixed);
  });

  it("A/B tour numbers: 122,121 per arm in 7 days; CUPED ρ = 0.7 → 62,282 in 4 days; MDE 2.5% → 25 looks, ≈ 27% vs 4.8%", () => {
    const n = Math.ceil(nProportions(0.05, 0.0025, 0.05, 0.8));
    expect([n, daysNeeded(n, 20000)]).toEqual([122121, 7]);
    const nc = Math.ceil(nProportions(0.05, 0.0025, 0.05, 0.8) * cupedFactor(0.7));
    expect([nc, daysNeeded(nc, 20000)]).toEqual([62282, 4]);
    const d2 = daysNeeded(Math.ceil(nProportions(0.05, 0.00125, 0.05, 0.8)), 20000);
    expect(d2).toBe(25);
    const aa = simulateAA({ looks: d2, sims: 4000, alpha: 0.05 });
    const [lo, hi] = binomialBand(0.05, 4000, 3);
    expect(aa.fixed).toBeGreaterThan(lo);
    expect(aa.fixed).toBeLessThan(hi);
    // Brownian value for 25 looks ≈ 0.266 (400k numpy simulations); 4,000 tests have SE ≈ 0.007
    expect(Math.abs(aa.peek[24] - 0.266)).toBeLessThan(0.021);
  });
});
