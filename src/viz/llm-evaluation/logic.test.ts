import { describe, expect, it } from "vitest";
import {
  bootstrapRatings, btRatings, ciHalfWidth, discordantCounts, eloToTheta, eloWinProb, expectedScore, fitBT, maxDiscordance, mde,
  nForPower, power, rankOrder, rng, runToRunSD, sd, seAccuracy, seDiffPaired, seDiffPairedCounts, seDiffUnpaired, shownFirst,
  simulateArena, simulatePairedRuns, thetaToElo, winMatrix, winRates, mean, type ArenaConfig,
} from "./logic";

const TRUE = [1090, 1030, 970, 910];

/** Expected win counts for perPair battles per pair under exact Bradley–Terry. */
const expectedW = (ratings: number[], perPair: number) =>
  ratings.map((ri, i) => ratings.map((rj, j) => (i === j ? 0 : perPair * eloWinProb(ri - rj))));

describe("Bradley–Terry / Elo", () => {
  it("Elo win probability: Δ = 0 → 0.5, Δ = 400 → 10/11 ≈ 0.909, symmetric", () => {
    expect(eloWinProb(0)).toBe(0.5);
    expect(eloWinProb(400)).toBeCloseTo(10 / 11, 12);
    expect(eloWinProb(400)).toBeCloseTo(0.909, 3);
    expect(eloWinProb(-120) + eloWinProb(120)).toBeCloseTo(1, 12);
    expect(eloWinProb(60)).toBeCloseTo(0.5855, 4); // 1 / (1 + 10^-0.15)
  });

  it("rating ↔ log-strength round trip; θ = ln 10 is +400 points", () => {
    expect(thetaToElo(0)).toBe(1000);
    expect(thetaToElo(Math.LN10)).toBeCloseTo(1400, 9);
    expect(eloToTheta(thetaToElo(0.37))).toBeCloseTo(0.37, 12);
  });

  it("exact expected counts are recovered exactly, mean rating 1000", () => {
    const r = btRatings(expectedW(TRUE, 1000));
    r.forEach((v, i) => expect(v).toBeCloseTo(TRUE[i], 5));
    const th = fitBT(expectedW(TRUE, 1000));
    expect(th.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 9);
  });

  it("known strengths are recovered from large sampled counts", () => {
    const strengths = [4, 2, 1, 0.5];
    const r = rng(7);
    const W = strengths.map(() => strengths.map(() => 0));
    for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) for (let k = 0; k < 20000; k++) {
      if (r() < strengths[i] / (strengths[i] + strengths[j])) W[i][j]++; else W[j][i]++;
    }
    const theta = fitBT(W);
    const g = Math.exp(strengths.reduce((a, s) => a + Math.log(s), 0) / 4);
    theta.forEach((t, i) => expect(Math.exp(t)).toBeCloseTo(strengths[i] / g, 1));
    // Pairwise log-odds within 0.03 of the truth.
    expect(theta[0] - theta[3]).toBeCloseTo(Math.log(8), 1);
  });

  it("symmetric 50/50 counts give equal ratings of 1000", () => {
    const W = [[0, 50, 50], [50, 0, 50], [50, 50, 0]];
    btRatings(W).forEach((v) => expect(v).toBeCloseTo(1000, 8));
  });

  it("a model with no wins stays finite with a prior, and the prior pulls ratings together", () => {
    const W = [[0, 10], [0, 0]];
    const r = btRatings(W, 1);
    expect(Number.isFinite(r[1])).toBe(true);
    // 10.5 vs 0.5 wins → strength ratio 21 → 400·log10(21) ≈ 529 points apart.
    expect(r[0] - r[1]).toBeCloseTo(400 * Math.log10(21), 4);
  });

  it("winMatrix and winRates: ties add one half to each side", () => {
    const W = winMatrix([{ i: 0, j: 1, s: 1 }, { i: 0, j: 1, s: 0.5 }, { i: 1, j: 0, s: 1 }], 2);
    expect(W).toEqual([[0, 1.5], [1.5, 0]]);
    const R = winRates(W);
    expect(R[0][1]).toBe(0.5);
    expect(Number.isNaN(R[0][0])).toBe(true);
  });

  it("bootstrap intervals contain the fit and shrink with more battles", () => {
    const small = simulateArena({ trueRatings: TRUE, beta: 0, perPair: 50, mode: "single", favored: null, favoredShare: 0.5, seed: 3 });
    const big = simulateArena({ trueRatings: TRUE, beta: 0, perPair: 800, mode: "single", favored: null, favoredShare: 0.5, seed: 3 });
    const ciS = bootstrapRatings(small.battles, 4, 200, 11);
    const ciB = bootstrapRatings(big.battles, 4, 200, 11);
    const fitS = btRatings(small.W);
    ciS.forEach((c, i) => { expect(c.lo).toBeLessThan(fitS[i]); expect(c.hi).toBeGreaterThan(fitS[i]); });
    const width = (c: { lo: number; hi: number }[]) => c.reduce((s, x) => s + x.hi - x.lo, 0) / c.length;
    // Width scales like 1/√n: 16× the battles → about 4× narrower.
    expect(width(ciS) / width(ciB)).toBeGreaterThan(3);
    expect(width(ciS) / width(ciB)).toBeLessThan(5.5);
  });
});

describe("position-bias simulator", () => {
  const base: ArenaConfig = { trueRatings: TRUE, beta: 0, perPair: 3000, mode: "single", favored: null, favoredShare: 0.9, seed: 42 };
  const maxErr = (r: number[]) => Math.max(...r.map((v, i) => Math.abs(v - TRUE[i])));

  it("order pattern has the exact share", () => {
    const count = (share: number) => Array.from({ length: 100 }, (_, k) => shownFirst(k, share)).filter(Boolean).length;
    expect(count(0.5)).toBe(50);
    expect(count(0.9)).toBe(90);
    expect(count(1 - 0.9)).toBe(10);
  });

  it("expected score: balanced single order and both orders are unbiased; unbalanced shifts by (2·share − 1)·β", () => {
    const p = eloWinProb(-60); // D vs C
    expect(expectedScore(p, 0.15, "single", 0.5)).toBeCloseTo(p, 12);
    expect(expectedScore(p, 0.15, "both")).toBeCloseTo(p, 12);
    expect(expectedScore(p, 0.15, "single", 0.9)).toBeCloseTo(p + 0.8 * 0.15, 12);
  });

  it("β = 0: single order ≈ both orders ≈ truth", () => {
    const one = btRatings(simulateArena({ ...base, favored: 3 }).W);
    const both = btRatings(simulateArena({ ...base, mode: "both" }).W);
    expect(maxErr(one)).toBeLessThan(20);
    expect(maxErr(both)).toBeLessThan(20);
    one.forEach((v, i) => expect(Math.abs(v - both[i])).toBeLessThan(25));
  });

  it("β = 0.2 with D shown first 90% of the time: single order inflates D, both orders stays close", () => {
    const one = simulateArena({ ...base, beta: 0.2, favored: 3 });
    const rOne = btRatings(one.W);
    expect(rOne[3] - TRUE[3]).toBeGreaterThan(80); // D inflated
    expect(rankOrder(rOne).indexOf(3)).toBeLessThan(rankOrder(TRUE).indexOf(3)); // D climbs in the ranking
    expect(one.firstShare[3]).toBeCloseTo(0.9, 9);

    const both = simulateArena({ ...base, beta: 0.2, favored: 3, mode: "both" });
    const rBoth = btRatings(both.W);
    expect(maxErr(rBoth)).toBeLessThan(20);
    expect(rankOrder(rBoth)).toEqual([0, 1, 2, 3]);
    expect(both.calls).toBe(2 * one.calls);
    expect(both.flips).toBeGreaterThan(0);
  });

  it("both orders: an unbiased judge never flips; flip rate ≈ 2β; β = 0 gives exactly the single-order votes", () => {
    expect(simulateArena({ ...base, mode: "both" }).flips).toBe(0);
    const r = simulateArena({ ...base, mode: "both", beta: 0.15 });
    expect(r.flips / r.battles.length).toBeCloseTo(0.3, 1);
    expect(simulateArena({ ...base, mode: "both" }).W).toEqual(simulateArena(base).W);
  });

  it("β > 0 with balanced order: single order stays close to the truth", () => {
    const r = btRatings(simulateArena({ ...base, beta: 0.2 }).W);
    expect(maxErr(r)).toBeLessThan(20);
  });

  it("is deterministic for a fixed seed", () => {
    const a = simulateArena({ ...base, perPair: 50, beta: 0.1, favored: 3 });
    const b = simulateArena({ ...base, perPair: 50, beta: 0.1, favored: 3 });
    expect(a.W).toEqual(b.W);
  });
});

describe("eval noise", () => {
  it("SE of accuracy: N = 500, p = 0.8 → 0.01789; 95% CI half-width ≈ 0.0351", () => {
    expect(seAccuracy(0.8, 500)).toBeCloseTo(0.017889, 6);
    expect(ciHalfWidth(0.8, 500)).toBeCloseTo(0.03506, 4);
    expect(seAccuracy(0.5, 100)).toBeCloseTo(0.05, 12);
  });

  it("paired SE from counts equals the rate form", () => {
    const N = 500, d = 0.1, delta = 0.03;
    const { b, c } = discordantCounts(d, delta, N);
    expect(b).toBeCloseTo(32.5, 9);
    expect(c).toBeCloseTo(17.5, 9);
    expect(seDiffPairedCounts(b, c, N)).toBeCloseTo(seDiffPaired(d, delta, N), 12);
    // √(50 − 15²/500) / 500 = √49.55 / 500
    expect(seDiffPairedCounts(b, c, N)).toBeCloseTo(Math.sqrt(49.55) / 500, 12);
  });

  it("paired SE is smaller than unpaired for typical discordance", () => {
    const N = 500;
    const un = seDiffUnpaired(0.8, 0.83, N);
    const pa = seDiffPaired(0.1, 0.03, N);
    expect(un).toBeCloseTo(Math.sqrt((0.16 + 0.1411) / 500), 12); // ≈ 0.02454
    expect(pa).toBeCloseTo(0.014078, 5);
    expect(pa).toBeLessThan(un);
    // Independent answers (discordance ≈ pA(1 − pB) + pB(1 − pA)) give roughly the unpaired SE.
    const dInd = 0.8 * 0.17 + 0.83 * 0.2;
    expect(seDiffPaired(dInd, 0.03, N) / un).toBeCloseTo(1, 1);
  });

  it("MDE, power and required N", () => {
    expect(mde(0.01)).toBeCloseTo(0.028016, 5);
    expect(power(0.03, 0.03 / 1.959964)).toBeCloseTo(0.5, 3); // at the significance edge → 50% power
    expect(power(0.0280, 0.01)).toBeCloseTo(0.80, 2);
    // Unpaired 80% vs 83%: 7.849 · 0.3011 / 0.0009 ≈ 2,626 questions; paired with d = 0.10: ≈ 865.
    expect(nForPower(0.16 + 0.1411, 0.03)).toBeGreaterThan(2600);
    expect(nForPower(0.16 + 0.1411, 0.03)).toBeLessThan(2650);
    expect(nForPower(0.1 - 0.0009, 0.03)).toBeGreaterThan(850);
    expect(nForPower(0.1 - 0.0009, 0.03)).toBeLessThan(880);
  });

  it("max discordance respects the marginals", () => {
    expect(maxDiscordance(0.8, 0.83)).toBeCloseTo(0.37, 9); // b ≤ 1 − pA = 0.2 → d ≤ 0.4 − 0.03
    expect(maxDiscordance(0.5, 0.5)).toBeCloseTo(1, 9);
  });

  it("run-to-run SD on a fixed set is at most the sampling SE", () => {
    expect(runToRunSD(new Array(500).fill(0.8))).toBeCloseTo(seAccuracy(0.8, 500), 12);
    const mixed = [...new Array(400).fill(1), ...new Array(100).fill(0)]; // deterministic answers: no run-to-run noise
    expect(runToRunSD(mixed)).toBe(0);
  });

  it("simulated paired runs match the target accuracies and the SEs", () => {
    const runs = simulatePairedRuns(0.8, 0.03, 0.1, 500, 4000, 5);
    const a = runs.map((x) => x.a), b = runs.map((x) => x.b), diff = runs.map((x) => x.b - x.a);
    expect(mean(a)).toBeCloseTo(0.8, 2);
    expect(mean(b)).toBeCloseTo(0.83, 2);
    expect(sd(a)).toBeCloseTo(seAccuracy(0.8, 500), 2);
    expect(sd(diff) / seDiffPaired(0.1, 0.03, 500)).toBeGreaterThan(0.93);
    expect(sd(diff) / seDiffPaired(0.1, 0.03, 500)).toBeLessThan(1.07);
  });
});
