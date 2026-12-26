import { describe, expect, it } from "vitest";
import {
  DEMO_RELS, OVERCONF, accuracyAt, averagePrecision, binormalAuc, brier, dcgAtK, expectedCounts, fitTemperature, idealOrder,
  logLoss, makeSet, ndcgAtK, operatingPoint, phi, prCurve, precisionAtK, recallAtK, reciprocalRank, reliability, rocAuc,
  rocCurve, stepAp, trapezoid, withTemperature,
} from "./logic";

describe("threshold lab", () => {
  it("normal CDF matches table values", () => {
    expect(phi(0)).toBeCloseTo(0.5, 7);
    expect(phi(1.96)).toBeCloseTo(0.975, 4);
    expect(phi(-1)).toBeCloseTo(0.158655, 5);
    expect(phi(0.5)).toBeCloseTo(0.691462, 5);
  });

  it("operating point by hand: d = 1.5, t = 1 (caption numbers)", () => {
    const a = operatingPoint(1, 1.5, 0.5);
    expect(a.tpr).toBeCloseTo(phi(0.5), 9); // 0.691
    expect(a.fpr).toBeCloseTo(1 - phi(1), 9); // 0.159
    expect(a.precision).toBeCloseTo(0.6915 / (0.6915 + 0.1587), 3); // 0.813
    const b = operatingPoint(1, 1.5, 0.01);
    expect(b.precision).toBeCloseTo((0.01 * 0.69146) / (0.01 * 0.69146 + 0.99 * 0.158655), 4); // 0.042
    expect(b.recall).toBeCloseTo(a.recall, 12); // recall and FPR do not depend on prevalence
    expect(b.fpr).toBeCloseTo(a.fpr, 12);
    // F1 = 2TP / (2TP + FP + FN)
    expect(a.f1).toBeCloseTo((2 * 0.5 * a.tpr) / (2 * 0.5 * a.tpr + 0.5 * a.fpr + 0.5 * (1 - a.tpr)), 12);
  });

  it("expected counts add up per class", () => {
    const c = expectedCounts(1, 1.5, 0.01, 10000);
    expect(c.tp + c.fn).toBe(100);
    expect(c.fp + c.tn).toBe(9900);
    expect(c.tp).toBe(69);
    expect(c.fp).toBe(1571);
  });

  it("area under the ROC curve equals Φ(d/√2) and ignores prevalence", () => {
    for (const d of [0, 1, 1.5, 3]) expect(trapezoid(rocCurve(d))).toBeCloseTo(binormalAuc(d), 3);
    expect(binormalAuc(0)).toBeCloseTo(0.5, 6);
    expect(binormalAuc(1.5)).toBeCloseTo(0.8556, 3);
  });

  it("PR curve: no-skill AP equals prevalence; AP falls with prevalence; trapezoid ≥ step AP", () => {
    expect(stepAp(prCurve(0, 0.1))).toBeCloseTo(0.1, 6);
    const ap = [0.5, 0.1, 0.01].map((p) => stepAp(prCurve(1.5, p)));
    expect(ap[0]).toBeGreaterThan(ap[1]);
    expect(ap[1]).toBeGreaterThan(ap[2]);
    expect(ap[0]).toBeCloseTo(0.85, 2);
    expect(ap[2]).toBeCloseTo(0.11, 2);
    for (const p of [0.5, 0.1, 0.01]) expect(trapezoid(prCurve(1.5, p))).toBeGreaterThanOrEqual(stepAp(prCurve(1.5, p)) - 1e-12);
  });
});

describe("calibration lab", () => {
  const y = [1, 0, 1, 1], p = [0.9, 0.2, 0.6, 0.8];

  it("ECE by hand with 2 bins", () => {
    // bin [0, .5): p .2, y 0 → |0 − .2| · 1/4; bin [.5, 1]: mean p .7667, y 1 → |1 − .7667| · 3/4
    const r = reliability(y, p, 2);
    expect(r.ece).toBeCloseTo(0.2 * 0.25 + (1 - (0.9 + 0.6 + 0.8) / 3) * 0.75, 12); // 0.225
    expect(r.bins.map((b) => b.count)).toEqual([1, 3]);
    expect(reliability([1], [1], 10).bins[9].count).toBe(1); // p = 1 goes into the last bin
  });

  it("predicting the base rate for everyone gives ECE 0 (ECE alone is not enough)", () => {
    const yy = [1, 0, 0, 0, 1, 0, 0, 0];
    expect(reliability(yy, yy.map(() => 0.25), 10).ece).toBeCloseTo(0, 12);
  });

  it("Brier and log loss by hand", () => {
    expect(brier(y, p)).toBeCloseTo((0.01 + 0.04 + 0.16 + 0.04) / 4, 12); // 0.0625
    expect(logLoss(y, p)).toBeCloseTo(-(Math.log(0.9) + Math.log(0.8) + Math.log(0.6) + Math.log(0.8)) / 4, 12); // 0.2656
  });

  it("rank AUC matches a brute-force pair count, ties count half", () => {
    const yy = [1, 1, 1, 0, 0, 0], s = [0.9, 0.7, 0.4, 0.8, 0.4, 0.2];
    expect(rocAuc(yy, s)).toBeCloseTo(6.5 / 9, 12);
    const r = makeSet(3, 300);
    let pairs = 0, wins = 0;
    r.y.forEach((a, i) => r.y.forEach((b, j) => {
      if (a === 1 && b === 0) { pairs++; wins += r.logit[i] > r.logit[j] ? 1 : r.logit[i] === r.logit[j] ? 0.5 : 0; }
    }));
    expect(rocAuc(r.y, r.logit)).toBeCloseTo(wins / pairs, 12);
    expect(rocAuc([1, 1], [0.3, 0.4])).toBeNaN();
  });

  it("temperature changes calibration but not accuracy or AUC", () => {
    const test = makeSet(12, 2000);
    const raw = withTemperature(test.logit, 1), cal = withTemperature(test.logit, OVERCONF);
    expect(accuracyAt(test.y, cal)).toBe(accuracyAt(test.y, raw));
    expect(rocAuc(test.y, cal)).toBeCloseTo(rocAuc(test.y, raw), 12);
    expect(reliability(test.y, cal, 10).ece).toBeLessThan(reliability(test.y, raw, 10).ece / 4);
    expect(logLoss(test.y, cal)).toBeLessThan(logLoss(test.y, raw));
    expect(brier(test.y, cal)).toBeLessThan(brier(test.y, raw));
  });

  it("temperature fitted on validation is close to the true overconfidence 2.5 and fixes test ECE", () => {
    const val = makeSet(11, 2000), test = makeSet(12, 2000);
    const T = fitTemperature(val.logit, val.y);
    expect(T).toBeGreaterThan(2.1);
    expect(T).toBeLessThan(2.9);
    const before = reliability(test.y, withTemperature(test.logit, 1), 10).ece;
    const after = reliability(test.y, withTemperature(test.logit, T), 10).ece;
    expect(before).toBeGreaterThan(0.1);
    expect(after).toBeLessThan(0.03);
    // the minimiser really is a minimum of validation log loss
    const ll = (t: number) => logLoss(val.y, withTemperature(val.logit, t));
    expect(ll(T)).toBeLessThanOrEqual(ll(T * 1.05));
    expect(ll(T)).toBeLessThanOrEqual(ll(T / 1.05));
  });

  it("ECE depends on the number of bins", () => {
    const test = makeSet(12, 2000);
    const cal = withTemperature(test.logit, fitTemperature(makeSet(11, 2000).logit, makeSet(11, 2000).y));
    expect(reliability(test.y, cal, 50).ece).toBeGreaterThan(reliability(test.y, cal, 5).ece * 2);
  });
});

describe("ranking metrics", () => {
  it("page example [2, 3, 0, 1]: DCG and NDCG by hand", () => {
    const dcg = 3 + 7 / Math.log2(3) + 0 + 1 / Math.log2(5);
    const idcg = 7 + 3 / Math.log2(3) + 1 / Math.log2(4);
    expect(dcgAtK([2, 3, 0, 1], 4)).toBeCloseTo(dcg, 12);
    expect(ndcgAtK([2, 3, 0, 1], 4)).toBeCloseTo(dcg / idcg, 12); // 0.835
    expect(ndcgAtK([2, 3, 0, 1], 4)).toBeCloseTo(0.8354, 4);
  });

  it("question example [0, 3, 2, 1] at k = 3", () => {
    expect(dcgAtK([0, 3, 2, 1], 3)).toBeCloseTo(7 / Math.log2(3) + 3 / 2, 12); // 4.4165 + 1.5 = 5.9165
    expect(dcgAtK(idealOrder([0, 3, 2, 1]), 3)).toBeCloseTo(9.3928, 4);
    expect(ndcgAtK([0, 3, 2, 1], 3)).toBeCloseTo(0.6299, 4);
  });

  it("binary metrics on [1, 0, 1, 0, 0, 1]", () => {
    const r = [1, 0, 1, 0, 0, 1];
    expect(precisionAtK(r, 3)).toBeCloseTo(2 / 3, 12);
    expect(recallAtK(r, 3)).toBeCloseTo(2 / 3, 12);
    expect(reciprocalRank(r)).toBe(1);
    expect(averagePrecision(r)).toBeCloseTo((1 + 2 / 3 + 3 / 6) / 3, 12); // 0.722
    expect(reciprocalRank([0, 0, 2])).toBeCloseTo(1 / 3, 12);
    expect(reciprocalRank([0, 0])).toBe(0);
    expect(ndcgAtK([0, 0, 0], 3)).toBe(0);
  });

  it("demo list: the ideal order scores NDCG 1, and the demo defaults match the caption", () => {
    expect(ndcgAtK(idealOrder(DEMO_RELS), 5)).toBeCloseTo(1, 12);
    expect(reciprocalRank(DEMO_RELS)).toBe(1);
    expect(ndcgAtK(DEMO_RELS, 3)).toBeCloseTo(0.419, 3);
    expect(precisionAtK(DEMO_RELS, 5)).toBeCloseTo(0.6, 12);
    expect(idealOrder(DEMO_RELS)).toEqual([3, 3, 2, 2, 1, 1, 0, 0, 0, 0]);
    expect(DEMO_RELS).toEqual([1, 3, 0, 2, 0, 0, 3, 1, 0, 2]); // idealOrder must not sort in place
  });
});
