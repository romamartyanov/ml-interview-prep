import { describe, expect, it } from "vitest";
import {
  CLEAN, CV_K, DEFAULT_SEED, LAB_TOUR, MONTHS, NEST_INNER, N_DEV, TEST_MONTHS, TOY_N, TOY_POS, USERS, asymptoticMax, assignSides,
  designEffect, expectedBestInflation, expectedMaxNormal, groupKFold, iccOf, kFold, nestedCV, runLab, schemeView, simulateWinner,
  stratifiedKFold, timeSeriesSplit, toyTable, type LabCfg,
} from "./logic";

const cfg = (c: Partial<LabCfg> = {}): LabCfg => ({ ...CLEAN, seed: DEFAULT_SEED, ...c });
const toy = toyTable();
const all = Array.from({ length: TOY_N }, (_, i) => i);

describe("toy table and fold schemes", () => {
  it("toy table has 24 rows, 6 groups and 8 positives", () => {
    expect(toy.group).toHaveLength(TOY_N);
    expect(new Set(toy.group).size).toBe(6);
    expect(toy.y.reduce((s, v) => s + v, 0)).toBe(TOY_POS);
  });

  it("k-fold puts every row in exactly one fold of 6", () => {
    const f = kFold(all, CV_K, 1);
    for (let k = 0; k < CV_K; k++) expect(f.filter((v) => v === k)).toHaveLength(6);
  });

  it("group k-fold never puts a group in two folds", () => {
    const f = groupKFold(toy.group, CV_K);
    const seen = new Map<number, number>();
    toy.group.forEach((g, i) => {
      if (seen.has(g)) expect(f[i]).toBe(seen.get(g));
      else seen.set(g, f[i]);
    });
    // and it uses every fold
    expect(new Set(f).size).toBe(CV_K);
  });

  it("stratified folds keep the class ratio within ±1 row", () => {
    for (const seed of [1, 2, 3, 4]) {
      const f = stratifiedKFold(toy.y, CV_K, seed);
      for (let k = 0; k < CV_K; k++) {
        const rows = all.filter((i) => f[i] === k);
        const pos = rows.filter((i) => toy.y[i] === 1).length;
        const ideal = (TOY_POS / TOY_N) * rows.length;
        expect(Math.abs(pos - ideal)).toBeLessThanOrEqual(1);
      }
    }
  });

  it("time split never tests on the past and respects the gap", () => {
    for (const gap of [0, 1, 2, 3]) {
      const splits = timeSeriesSplit(TOY_N, 4, gap);
      expect(splits).toHaveLength(4);
      for (const roles of splits) {
        const val = all.filter((i) => roles[i] === "val"), train = all.filter((i) => roles[i] === "train");
        expect(val.length).toBe(4);
        expect(Math.max(...train)).toBeLessThan(Math.min(...val));
        expect(Math.min(...val) - Math.max(...train) - 1).toBe(gap); // exactly `gap` rows left out between them
        expect(roles.filter((r) => r === "gap")).toHaveLength(gap);
      }
    }
  });

  it("nested CV: outer test rows never appear in that fold's inner training or validation", () => {
    const { outer, inner } = nestedCV(TOY_N, CV_K, NEST_INNER, 1);
    for (let o = 0; o < CV_K; o++) {
      expect(inner[o]).toHaveLength(NEST_INNER);
      for (const roles of inner[o]) all.forEach((i) => {
        if (outer[i] === o) expect(roles[i]).toBe("test");
        else expect(roles[i]).not.toBe("test");
      });
      // every non-test row is validated exactly once across the inner folds
      all.filter((i) => outer[i] !== o).forEach((i) => expect(inner[o].filter((r) => r[i] === "val")).toHaveLength(1));
    }
  });

  it("schemeView counts held-out rows and positives", () => {
    const v = schemeView("stratified", toy, { gap: 1, outer: 0, seed: 1 });
    expect(v.heldN).toEqual([6, 6, 6, 6]);
    expect(v.heldPos).toEqual([2, 2, 2, 2]);
  });
});

describe("LeakageLab splits", () => {
  it("group split holds out 25% of users with no user on both sides", () => {
    const side = assignSides("group", 1);
    const byUser = new Map<number, Set<number>>();
    for (let i = 0; i < N_DEV; i++) {
      const u = Math.floor(i / MONTHS);
      if (!byUser.has(u)) byUser.set(u, new Set());
      byUser.get(u)!.add(side[i]);
    }
    for (const s of byUser.values()) expect(s.size).toBe(1);
    expect([...side].filter((s) => s === 1).length).toBe(N_DEV / 4);
  });

  it("time split tests only on the last months; group + time drops the mixed blocks", () => {
    const t = assignSides("time", 1), gt = assignSides("group_time", 1);
    for (let i = 0; i < N_DEV; i++) {
      const late = i % MONTHS >= MONTHS - TEST_MONTHS;
      expect(t[i]).toBe(late ? 1 : 0);
      if (gt[i] === 1) expect(late).toBe(true);
      if (gt[i] === 0) expect(late).toBe(false);
    }
    const r = runLab(cfg({ split: "group_time", model: "logistic" }));
    expect(r.sharedUsers).toBe(0);
    expect(r.nTest).toBe((USERS / 2) * TEST_MONTHS);
  });
});

describe("LeakageLab: offline vs future (seeded)", () => {
  it("no leaks + group split: offline within 3 points of the future, for both models", () => {
    for (const model of ["knn", "logistic"] as const) {
      const r = runLab(cfg({ model }));
      expect(Math.abs(r.gap)).toBeLessThan(0.03);
      expect(r.future).toBeGreaterThan(0.65);
    }
    const h = runLab(cfg(LAB_TOUR[6].cfg));
    expect(Math.abs(h.gap)).toBeLessThan(0.03);
  });

  it("each leak raises the offline-minus-future gap by a clear margin", () => {
    const knn0 = runLab(cfg()).gap, log0 = runLab(cfg({ model: "logistic" })).gap;
    expect(runLab(cfg({ split: "random" })).gap - knn0).toBeGreaterThan(0.05); // same users on both sides (k-NN)
    expect(runLab(cfg({ dups: true })).gap - knn0).toBeGreaterThan(0.07); // near-duplicates across the split (k-NN)
    expect(runLab(cfg({ model: "logistic", postLabel: true })).gap - log0).toBeGreaterThan(0.15);
    expect(runLab(cfg({ model: "logistic", centred: true })).gap - log0).toBeGreaterThan(0.06);
    expect(runLab(cfg({ postLabel: true })).gap - knn0).toBeGreaterThan(0.15);
    const inside = runLab(cfg({ model: "logistic", nNoise: 3000 })), leak = runLab(cfg({ model: "logistic", nNoise: 3000, prepAll: true }));
    expect(leak.gap - inside.gap).toBeGreaterThan(0.05);
    expect(Math.abs(leak.future - inside.future)).toBeLessThan(0.03); // the future does not get better
  });

  it("the leaks hold across seeds, not just the default one", () => {
    const seeds = [1, 3, 4, 5, 6];
    let dRandom = 0, dDups = 0;
    for (const seed of seeds) {
      const base = runLab(cfg({ seed })).gap;
      const r = runLab(cfg({ seed, split: "random" })).gap - base, d = runLab(cfg({ seed, dups: true })).gap - base;
      expect(r).toBeGreaterThan(0);
      expect(d).toBeGreaterThan(0.03);
      dRandom += r / seeds.length; dDups += d / seeds.length;
      expect(runLab(cfg({ seed, model: "logistic", postLabel: true })).gap).toBeGreaterThan(0.15);
      expect(runLab(cfg({ seed, model: "logistic", split: "group_time", centred: true })).gap).toBeGreaterThan(0.03);
    }
    expect(dRandom).toBeGreaterThan(0.04);
    expect(dDups).toBeGreaterThan(0.06);
  });

  it("scaling on all rows barely matters; supervised selection on all rows is the leak", () => {
    const inside = runLab(cfg({ model: "logistic", nNoise: 3000 }));
    const scale = runLab(cfg({ model: "logistic", nNoise: 3000, scaleOnlyAll: true }));
    expect(Math.abs(scale.offline - inside.offline)).toBeLessThan(0.01);
  });

  it("feature selection on all data, pure-noise labels: offline clearly above chance; inside the training rows ≈ chance", () => {
    for (const split of ["random", "group"] as const) {
      const c = cfg({ split, model: "logistic", nNoise: 3000, signal: 0 });
      const leak = runLab({ ...c, prepAll: true }), ok = runLab(c);
      expect(leak.offline).toBeGreaterThan(0.6);
      expect(Math.abs(ok.offline - 0.5)).toBeLessThan(0.05);
      expect(Math.abs(leak.future - 0.5)).toBeLessThan(0.05);
    }
  });

  it("near-duplicates are counted across the split", () => {
    const r = runLab(cfg({ dups: true }));
    expect(r.dupRows).toBe(Math.round(0.2 * N_DEV));
    expect(r.dupCross).toBeGreaterThan(0);
    expect([...r.dupMark].reduce((s, v) => s + v, 0)).toBeGreaterThan(0);
  });

  it("is deterministic", () => {
    const a = runLab({ ...cfg({ dups: true }), seed: 11 }), b = runLab({ ...cfg({ dups: true }), seed: 11 });
    expect(a.offline).toBe(b.offline);
    expect(a.future).toBe(b.future);
    expect(simulateWinner(20, 500, 0.8, 300, 3)).toEqual(simulateWinner(20, 500, 0.8, 300, 3));
  });
});

describe("clustered test sets", () => {
  it("ICC is 1 when groups are pure and ≈0 when labels ignore the group", () => {
    const g = Array.from({ length: 40 }, (_, i) => Math.floor(i / 4));
    expect(iccOf(g.map((v) => v % 2), g).icc).toBeCloseTo(1, 6);
    expect(iccOf(g.map((_, i) => i % 2), g).icc).toBeLessThan(0.05);
  });
  it("design effect 1 + (m − 1)·ICC", () => {
    expect(designEffect(16, 0.2)).toBeCloseTo(4, 10);
    expect(designEffect(1, 0.9)).toBe(1);
  });
});

describe("winner's curse", () => {
  it("E[max of M standard normals] matches known values", () => {
    expect(expectedMaxNormal(1)).toBe(0);
    expect(expectedMaxNormal(2)).toBeCloseTo(1 / Math.sqrt(Math.PI), 3); // 0.5642
    expect(expectedMaxNormal(10)).toBeCloseTo(1.5388, 3);
    expect(expectedMaxNormal(100)).toBeCloseTo(2.5076, 3);
  });

  it("√(2 ln M) runs high for small M", () => {
    expect(asymptoticMax(20)).toBeCloseTo(2.448, 3);
    expect(asymptoticMax(20)).toBeGreaterThan(expectedMaxNormal(20) + 0.5);
    expect(asymptoticMax(100) - expectedMaxNormal(100)).toBeGreaterThan(0.4);
  });

  it("exact binomial inflation grows with M and matches σ·E[max] closely", () => {
    const n = 1000, p = 0.8, sigma = Math.sqrt((p * (1 - p)) / n);
    let prev = -1;
    for (const M of [1, 2, 5, 10, 50, 200]) {
      const e = expectedBestInflation(M, n, p);
      expect(e).toBeGreaterThan(prev);
      prev = e;
      if (M > 1) expect(Math.abs(e - sigma * expectedMaxNormal(M))).toBeLessThan(0.15 * sigma);
    }
    expect(Math.abs(expectedBestInflation(1, n, p))).toBeLessThan(1e-9);
  });

  it("simulation: inflation grows with M on the reused test set and is ≈0 on a fresh holdout", () => {
    const n = 1000, p = 0.8, sigma = Math.sqrt((p * (1 - p)) / n);
    const s10 = simulateWinner(10, n, p, 2000, 1), s100 = simulateWinner(100, n, p, 2000, 1);
    expect(s100.best).toBeGreaterThan(s10.best);
    expect(Math.abs(s10.best - expectedBestInflation(10, n, p))).toBeLessThan(0.1 * sigma);
    for (const s of [s10, s100]) expect(Math.abs(s.fresh)).toBeLessThan(4 * sigma / Math.sqrt(s.trials));
  });
});
