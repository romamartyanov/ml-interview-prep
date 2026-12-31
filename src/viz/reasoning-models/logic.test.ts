import { describe, expect, it } from "vitest";
import {
  G_LIST, K_MAX, MIXES, N_GRID, P_PROBLEMS, SHARPEN_DEFAULT, costPerCorrect, costPerQuestion, groupStats, isPlurality, kindCounts,
  majorityAcc, majoritySplit, marginalCost, passAtN, peak, pluralityThreshold, problemSet, promptsForBatch, pZero, qHistogram, rlQ,
  rmCurve, sharpenCurves, simulate, ttsCurves,
} from "./logic";

const NS = [1, 2, 4, 8, 16, 32, 64];

describe("toy problem set", () => {
  it("has P problems with q in [0, 1] and the planned share of q = 0", () => {
    for (const mix of MIXES) {
      const qs = problemSet(mix);
      expect(qs).toHaveLength(P_PROBLEMS);
      expect(qs.every((q) => q >= 0 && q <= 1)).toBe(true);
    }
    expect(problemSet("mixed").filter((q) => q === 0)).toHaveLength(30); // 15% of 200
    expect(problemSet("hard").filter((q) => q === 0)).toHaveLength(80); // 40% of 200
  });
  it("is ordered by difficulty: easy > mixed > hard on average", () => {
    const m = (mix: "easy" | "mixed" | "hard") => problemSet(mix).reduce((s, q) => s + q, 0) / P_PROBLEMS;
    expect(m("easy")).toBeGreaterThan(m("mixed"));
    expect(m("mixed")).toBeGreaterThan(m("hard"));
  });
  it("largest-remainder counts add up to P", () => {
    expect(kindCounts([0.25, 0.35, 0.25, 0.15], 200)).toEqual([50, 70, 50, 30]);
    expect(kindCounts([1 / 3, 1 / 3, 1 / 3], 10).reduce((s, v) => s + v, 0)).toBe(10);
  });
  it("is deterministic", () => {
    expect(problemSet("mixed")).toEqual(problemSet("mixed"));
    const a = ttsCurves({ mix: "mixed", kappa: 0.3, rm: { sigma: 0.6, bias: true } });
    const b = ttsCurves({ mix: "mixed", kappa: 0.3, rm: { sigma: 0.6, bias: true } });
    expect(a).toEqual(b);
    expect(simulate(0.3, 0.5, { sigma: 0.5, bias: false }, NS, 300, 5)).toEqual(simulate(0.3, 0.5, { sigma: 0.5, bias: false }, NS, 300, 5));
  });
});

describe("pass@N and majority vote", () => {
  it("pass@N formula matches hand values and Monte Carlo", () => {
    expect(passAtN(0.2, 1)).toBeCloseTo(0.2, 12);
    expect(passAtN(0.2, 2)).toBeCloseTo(0.36, 12); // 1 − 0.8²
    expect(passAtN(0.1, 8)).toBeCloseTo(1 - 0.9 ** 8, 12);
    const sim = simulate(0.15, 0.3, { sigma: 0.5, bias: false }, NS, 20000, 3);
    NS.forEach((n, j) => expect(Math.abs(sim.pass[j] - passAtN(0.15, n))).toBeLessThan(0.012));
  });
  it("majority vote with N = 1 and N = 2 equals one sample (a 1–1 split is a coin flip)", () => {
    for (const q of [0.1, 0.4, 0.8]) for (const k of [0, 0.5, 1]) {
      expect(majorityAcc(q, k, 1)).toBeCloseTo(q, 12);
      expect(majorityAcc(q, k, 2)).toBeCloseTo(q, 12);
    }
  });
  it("majority vote N = 3 with all wrong answers the same mistake equals P(Binomial(3, q) ≥ 2)", () => {
    const q = 0.6;
    expect(majorityAcc(q, 1, 3)).toBeCloseTo(3 * q * q * (1 - q) + q ** 3, 12);
  });
  it("exact majority vote matches Monte Carlo", () => {
    for (const [q, k] of [[0.3, 0.3], [0.25, 0.9], [0.05, 0], [0.6, 1]] as const) {
      const sim = simulate(q, k, { sigma: 0.5, bias: false }, NS, 20000, 7);
      NS.forEach((n, j) => expect(Math.abs(sim.majority[j] - majorityAcc(q, k, n))).toBeLessThan(0.012));
    }
  });
  it("rises toward 1 when the right answer is more likely than any wrong one", () => {
    const q = 0.4, k = 0.5; // common mistake 0.3 < 0.4
    expect(isPlurality(q, k)).toBe(true);
    let prev = majorityAcc(q, k, 1);
    for (const n of [3, 5, 9, 17, 33, 64]) {
      const v = majorityAcc(q, k, n);
      expect(v).toBeGreaterThan(prev);
      prev = v;
    }
    expect(majorityAcc(q, k, 64)).toBeGreaterThan(0.8);
    expect(majorityAcc(q, k, 160)).toBeGreaterThan(0.93);
    expect(majorityAcc(0.5, 0.5, 64)).toBeGreaterThan(0.99); // wider gap: 0.5 vs 0.25
  });
  it("falls with N when one common mistake is more likely than the right answer", () => {
    const q = 0.3, k = 1; // the mistake has 0.7
    expect(isPlurality(q, k)).toBe(false);
    let prev = majorityAcc(q, k, 1);
    for (const n of [3, 5, 9, 17, 33, 64]) {
      const v = majorityAcc(q, k, n);
      expect(v).toBeLessThan(prev);
      prev = v;
    }
    expect(majorityAcc(q, k, 64)).toBeLessThan(0.01);
  });
  it("plurality threshold is κ / (1 + κ)", () => {
    expect(pluralityThreshold(1)).toBeCloseTo(0.5, 12);
    expect(isPlurality(0.51, 1)).toBe(true);
    expect(isPlurality(0.49, 1)).toBe(false);
    expect(isPlurality(0, 0)).toBe(false);
  });
  it("split: the plurality part gains and the common-mistake part loses", () => {
    const s = majoritySplit("mixed", 0.9, 64);
    expect(s.plural.accN).toBeGreaterThan(s.plural.acc1);
    expect(s.mistake.accN).toBeLessThan(s.mistake.acc1);
    // the first tour step (κ = 0.3) too: at N = 64 only the plurality part has gained
    const b = majoritySplit("mixed", 0.3, 64);
    expect(b.mistake.accN).toBeLessThan(b.mistake.acc1);
  });
  it("at small N a non-plurality problem can still gain (why the caption says 'as N grows')", () => {
    const q = 0.15, k = 0.3; // common mistake 0.255 > 0.15
    expect(isPlurality(q, k)).toBe(false);
    expect(majorityAcc(q, k, 16)).toBeGreaterThan(q); // ≈ 0.25: two right answers beat a scatter of distinct wrong ones
    expect(majorityAcc(q, k, 64)).toBeLessThan(q); // ≈ 0.09
    expect(majorityAcc(q, k, 160)).toBeLessThan(0.02);
  });
});

describe("best-of-N with a reward model", () => {
  it("N = 1 gives q; matches Monte Carlo with and without the bias", () => {
    for (const bias of [false, true]) {
      const rm = { sigma: 0.6, bias };
      const exact = rmCurve(0.3, NS, rm);
      expect(exact[0]).toBeCloseTo(0.3, 5);
      const sim = simulate(0.3, 0.3, rm, NS, 20000, 11);
      NS.forEach((_, j) => expect(Math.abs(sim.rm[j] - exact[j])).toBeLessThan(0.012));
    }
  });
  it("is never above the perfect verifier (pass@N), for every N", () => {
    for (const mix of MIXES) for (const sigma of [0.1, 0.6, 2]) for (const bias of [false, true]) {
      const c = ttsCurves({ mix, kappa: 0.3, rm: { sigma, bias } });
      c.rm.forEach((v, j) => expect(v).toBeLessThanOrEqual(c.pass[j] + 1e-12));
    }
  });
  it("approaches pass@N as the noise goes to 0 (no bias)", () => {
    const e = rmCurve(0.2, NS, { sigma: 0.05, bias: false });
    NS.forEach((n, j) => expect(e[j]).toBeCloseTo(passAtN(0.2, n), 4));
  });
  it("with the polish bias the set curve peaks and then falls (over-optimisation)", () => {
    const c = ttsCurves({ mix: "mixed", kappa: 0.3, rm: { sigma: 0.6, bias: true } });
    const p = peak(c.rm);
    expect(p.i).toBeGreaterThan(0);
    expect(p.i).toBeLessThan(N_GRID.length - 1);
    expect(c.rm[c.rm.length - 1]).toBeLessThan(p.v - 0.02);
  });
  it("more noise means lower best-of-N accuracy at large N", () => {
    const lo = ttsCurves({ mix: "mixed", kappa: 0.3, rm: { sigma: 0.3, bias: false } });
    const hi = ttsCurves({ mix: "mixed", kappa: 0.3, rm: { sigma: 1.5, bias: false } });
    expect(hi.rm[hi.rm.length - 1]).toBeLessThan(lo.rm[lo.rm.length - 1]);
  });
  // Guard against pathological slowness only: ~20–50 ms locally, but shared CI runners are 3×+ slower.
  it("recomputes fast (under 400 ms for a fresh setting, even on a slow CI runner)", () => {
    const t0 = performance.now();
    ttsCurves({ mix: "easy", kappa: 0.37, rm: { sigma: 0.37, bias: true } });
    expect(performance.now() - t0).toBeLessThan(400);
  });
});

describe("token cost", () => {
  it("cost per question, per correct answer and per extra correct answer", () => {
    expect(costPerQuestion(16, 2000, 10)).toBeCloseTo(0.32, 12); // 32 000 tokens × $10 / 1M
    expect(costPerCorrect(16, 2000, 0.5, 10)).toBeCloseTo(0.64, 12);
    expect(costPerCorrect(4, 2000, 0, 10)).toBe(Infinity);
    // 8 → 16 samples: +16 000 tokens = $0.16 for +4 points → $4 per extra correct answer
    expect(marginalCost(8, 0.5, 16, 0.54, 2000, 10)).toBeCloseTo(4, 9);
    expect(marginalCost(8, 0.5, 16, 0.49, 2000, 10)).toBe(Infinity);
  });
});

describe("GRPO zero-signal groups", () => {
  it("hand values", () => {
    expect(pZero(0.5, 8)).toBeCloseTo(2 * 0.5 ** 8, 15);
    expect(pZero(0.5, 8)).toBeCloseTo(0.0078125, 15);
    expect(pZero(0.9, 8)).toBeCloseTo(0.9 ** 8 + 0.1 ** 8, 15);
    expect(pZero(0.9, 8)).toBeCloseTo(0.4305, 4);
    expect(pZero(0, 8)).toBe(1);
    expect(pZero(1, 8)).toBe(1);
  });
  it("is symmetric in q ↔ 1 − q and decreases with G for 0 < q < 1", () => {
    for (const q of [0.03, 0.2, 0.5, 0.77, 0.99]) {
      for (const G of G_LIST) expect(pZero(q, G)).toBeCloseTo(pZero(1 - q, G), 12);
      for (let i = 1; i < G_LIST.length; i++) expect(pZero(q, G_LIST[i])).toBeLessThan(pZero(q, G_LIST[i - 1]));
    }
  });
  it("group stats split into all-wrong and all-right, and q = 0 prompts are always zero-signal", () => {
    const qs = problemSet("mixed");
    const g = groupStats(qs, 8);
    expect(g.pZero).toBeCloseTo(qs.reduce((s, q) => s + pZero(q, 8), 0) / qs.length, 12);
    expect(g.allWrong + g.allRight).toBeCloseTo(g.pZero, 12);
    expect(g.useful).toBeCloseTo(1 - g.pZero, 12);
    expect(g.allWrong).toBeGreaterThanOrEqual(g.never);
    expect(groupStats(qs, 32).pZero).toBeLessThan(g.pZero);
  });
  it("dynamic sampling: B / (1 − mean P_zero) prompts for B useful groups", () => {
    expect(promptsForBatch(32, 0.5)).toBe(64);
    expect(promptsForBatch(32, 0)).toBe(32);
    expect(promptsForBatch(32, 1)).toBe(Infinity);
    // check the geometric expectation by simulation: draw prompts until B useful groups
    const qs = problemSet("mixed"), G = 8, B = 16;
    const p = groupStats(qs, G).pZero;
    let total = 0;
    let s = 12345;
    const r = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648; };
    const runs = 3000;
    for (let i = 0; i < runs; i++) {
      let useful = 0;
      while (useful < B) {
        total++;
        const q = qs[Math.floor(r() * qs.length)];
        let c = 0;
        for (let g = 0; g < G; g++) if (r() < q) c++;
        if (c > 0 && c < G) useful++;
      }
    }
    expect(Math.abs(total / runs - promptsForBatch(B, p)) / promptsForBatch(B, p)).toBeLessThan(0.02);
  });
  it("tour captions: easy set wastes more groups as all-right than as all-wrong; G = 32 helps the hard set", () => {
    const e = groupStats(problemSet("easy"), 8);
    expect(e.allRight).toBeGreaterThan(e.allWrong);
    const h8 = groupStats(problemSet("hard"), 8), h32 = groupStats(problemSet("hard"), 32);
    expect(h32.pZero).toBeLessThan(h8.pZero);
    expect(h32.allWrong).toBeGreaterThan(0.5); // "most groups are all wrong"
  });
  it("histogram counts every problem", () => {
    const h = qHistogram(problemSet("mixed"));
    expect(h.zero + h.counts.reduce((s, v) => s + v, 0)).toBe(P_PROBLEMS);
    expect(h.zero).toBe(30);
  });
});

describe("RL sharpening toy", () => {
  it("maps q as specified", () => {
    const s = { gamma: 0.5, tau: 0.1, delta: 0.3 };
    expect(rlQ(0.25, s)).toBeCloseTo(0.5, 12);
    expect(rlQ(0.05, s)).toBeCloseTo(0.015, 12);
    expect(rlQ(0, s)).toBe(0);
  });
  it("default toy: RL has higher pass@1 but lower or equal pass@k at the largest k, with a crossover", () => {
    for (const mix of MIXES) {
      const c = sharpenCurves(mix, SHARPEN_DEFAULT);
      expect(c.rl[0]).toBeGreaterThan(c.base[0]);
      expect(c.rl[K_MAX - 1]).toBeLessThanOrEqual(c.base[K_MAX - 1]);
      expect(c.cross).not.toBeNull();
      const i = c.cross! - 1;
      expect(c.base[i]).toBeGreaterThanOrEqual(c.rl[i]);
      expect(c.base[i - 1]).toBeLessThan(c.rl[i - 1]);
    }
  });
  it("no crossover when RL drops nothing (δ = 1, τ = 0)", () => {
    const c = sharpenCurves("mixed", { gamma: 0.5, tau: 0, delta: 1 });
    expect(c.cross).toBeNull();
    c.rl.forEach((v, i) => expect(v).toBeGreaterThanOrEqual(c.base[i] - 1e-12));
  });
});
