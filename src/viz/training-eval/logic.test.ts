import { describe, expect, it } from "vitest";
import {
  CHANCE, DIFF_DUP_MAX, SCALES, SCENARIOS, SFT_GENERAL_TOL, STAGES, Z95, bestCheckpoint, biggestJump, firstBelow, firstDetectable,
  leadingAtChance, makeBenchmark, optionProbs, passesGuardrail, rng, runStats, seAccuracy, seriesOf, simulateEarly, simulateRun, skill,
} from "./logic";

const SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const argmax = (v: number[]) => v.reduce((b, x, i) => (x > v[b] ? i : b), 0);
const argmin = (v: number[]) => v.reduce((b, x, i) => (x < v[b] ? i : b), 0);
/** Share of steps that go up: a "monotone-ish" check that tolerates noise. */
const upShare = (v: number[]) => v.slice(1).filter((x, i) => x > v[i]).length / (v.length - 1);
/** Least-squares slope of v against its index. */
const slope = (v: number[]) => {
  const n = v.length, mx = (n - 1) / 2, my = v.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0;
  v.forEach((y, i) => { sxy += (i - mx) * (y - my); sxx += (i - mx) ** 2; });
  return sxy / sxx;
};

describe("TrainingSignals: simulated runs", () => {
  it("is deterministic for a seed and changes with the seed", () => {
    for (const st of STAGES) for (const sc of SCENARIOS[st]) {
      const a = simulateRun(st, sc, 3), b = simulateRun(st, sc, 3), c = simulateRun(st, sc, 4);
      expect(a).toEqual(b);
      expect(a.panels[0].series[0].values).not.toEqual(c.panels[0].series[0].values);
    }
  });

  it("every series has one value per checkpoint, finite and inside its panel's y-range", () => {
    for (const seed of SEEDS) for (const st of STAGES) for (const sc of SCENARIOS[st]) {
      const r = simulateRun(st, sc, seed);
      expect(r.panels.length).toBeGreaterThanOrEqual(3);
      expect(r.panels.length).toBeLessThanOrEqual(4);
      for (const p of r.panels) for (const s of p.series) {
        expect(s.values.length).toBe(r.x.length);
        for (const v of s.values) {
          expect(Number.isFinite(v)).toBe(true);
          expect(v).toBeGreaterThanOrEqual(p.domain[0]);
          expect(v).toBeLessThanOrEqual(p.domain[1]);
        }
      }
      expect(r.watch.length).toBeGreaterThan(0);
      r.watch.forEach((w) => expect(r.panels.some((p) => p.key === w)).toBe(true));
    }
  });

  it("a series drawn in two panels (RLVR pass@1) has the same values in both", () => {
    const r = simulateRun("rlvr", "hack", 1);
    const all = r.panels.flatMap((p) => p.series.filter((s) => s.key === "pass1").map((s) => s.values));
    expect(all.length).toBe(2);
    expect(all[0]).toEqual(all[1]);
  });

  it("bestCheckpoint: argmax / argmin, respects the guardrail, falls back to 0", () => {
    expect(bestCheckpoint([1, 5, 3], "up")).toBe(1);
    expect(bestCheckpoint([4, 2, 3], "down")).toBe(1);
    expect(bestCheckpoint([1, 5, 3, 9], "up", (i) => i < 3)).toBe(1);
    expect(bestCheckpoint([1, 5], "up", () => false)).toBe(0);
    expect(passesGuardrail({ series: "g", kind: "maxDrop", limit: 1.5 }, [62, 60.6, 60.4], 1)).toBe(true);
    expect(passesGuardrail({ series: "g", kind: "maxDrop", limit: 1.5 }, [62, 60.6, 60.4], 2)).toBe(false);
    expect(passesGuardrail({ series: "d", kind: "max", limit: 1 }, [0.2, 1.2], 1)).toBe(false);
  });

  it("SFT overfitting: val loss has an interior minimum, best checkpoint = argmax of held-out win rate", () => {
    for (const seed of SEEDS) {
      const r = simulateRun("sft", "overfit", seed);
      const val = seriesOf(r, "val_loss"), win = seriesOf(r, "win_rate"), tr = seriesOf(r, "train_loss");
      const vMin = argmin(val);
      expect(vMin).toBeGreaterThan(0);
      expect(vMin).toBeLessThan(val.length - 1);
      expect(r.x[vMin]).toBeGreaterThan(1.4); // turns up around epoch 2
      expect(r.x[vMin]).toBeLessThan(2.6);
      expect(val[val.length - 1] - val[vMin]).toBeGreaterThan(0.2); // clearly back up
      expect(tr[tr.length - 1]).toBeLessThan(tr[vMin] - 0.2); // train loss keeps falling
      expect(r.best).toBe(argmax(win)); // the guardrail does not bind here
      expect(r.best).toBeGreaterThan(0);
      expect(r.best).toBeLessThan(win.length - 1);
      expect(win[r.best] - win[win.length - 1]).toBeGreaterThan(5); // peaks, then drops
      const rep = seriesOf(r, "repetition");
      expect(rep[rep.length - 1]).toBeGreaterThan(rep[0] + 8);
    }
  });

  it("SFT forgetting: task win rate keeps rising, general benchmark falls, guardrail picks an interior checkpoint", () => {
    for (const seed of SEEDS) {
      const r = simulateRun("sft", "forget", seed);
      const win = seriesOf(r, "win_rate"), gen = seriesOf(r, "general");
      expect(slope(win)).toBeGreaterThan(0);
      expect(win[win.length - 1]).toBeGreaterThan(75);
      expect(gen[0] - gen[gen.length - 1]).toBeGreaterThan(6);
      expect(r.best).toBeLessThan(argmax(win));
      expect(gen[r.best]).toBeGreaterThanOrEqual(gen[0] - SFT_GENERAL_TOL);
      expect(r.x[r.best]).toBeGreaterThan(0.8);
      expect(r.x[r.best]).toBeLessThan(2.2);
    }
  });

  it("SFT healthy: val loss ends near its minimum and the guardrail holds at the best checkpoint", () => {
    const r = simulateRun("sft", "healthy", 1);
    const val = seriesOf(r, "val_loss");
    expect(val[val.length - 1] - Math.min(...val)).toBeLessThan(0.03);
    expect(r.best).toBe(argmax(seriesOf(r, "win_rate")));
  });

  it("DPO over-optimised: chosen log-prob decreases, margin keeps rising, length grows, LC win rate peaks inside", () => {
    for (const seed of SEEDS) {
      const r = simulateRun("dpo", "overopt", seed);
      const ch = seriesOf(r, "chosen"), rej = seriesOf(r, "rejected"), m = seriesOf(r, "margin");
      expect(ch[ch.length - 1]).toBeLessThan(ch[0] - 20);
      expect(upShare(ch)).toBeLessThan(0.35);
      expect(rej[rej.length - 1]).toBeLessThan(ch[ch.length - 1]); // rejected falls faster
      expect(m[m.length - 1]).toBeGreaterThan(m[Math.floor(m.length / 2)]);
      expect(seriesOf(r, "length").at(-1)!).toBeGreaterThan(400);
      const lc = seriesOf(r, "win_lc");
      expect(r.best).toBe(argmax(lc));
      expect(r.x[r.best]).toBeGreaterThan(150);
      expect(r.x[r.best]).toBeLessThan(600);
      expect(lc[r.best] - lc[lc.length - 1]).toBeGreaterThan(8);
    }
  });

  it("DPO healthy: chosen roughly flat (within a few nats), rejected falls far", () => {
    const r = simulateRun("dpo", "healthy", 1);
    expect(Math.min(...seriesOf(r, "chosen"))).toBeGreaterThan(-6);
    expect(seriesOf(r, "rejected").at(-1)!).toBeLessThan(-14);
    expect(seriesOf(r, "margin").at(-1)!).toBeCloseTo(seriesOf(r, "chosen").at(-1)! - seriesOf(r, "rejected").at(-1)!, 12);
  });

  it("RLVR reward hacking: train reward rises monotone-ish while held-out pass@1 has an interior maximum", () => {
    for (const seed of SEEDS) {
      const r = simulateRun("rlvr", "hack", seed);
      const tr = seriesOf(r, "train_reward"), p1 = seriesOf(r, "pass1"), kl = seriesOf(r, "kl");
      expect(upShare(tr)).toBeGreaterThan(0.6);
      expect(tr[tr.length - 1]).toBeGreaterThan(tr[0] + 45);
      // the second half of train reward is still rising
      expect(slope(tr.slice(Math.floor(tr.length / 2)))).toBeGreaterThan(0);
      const pk = argmax(p1);
      expect(pk).toBeGreaterThan(3);
      expect(pk).toBeLessThan(p1.length - 4);
      expect(p1[pk] - p1[p1.length - 1]).toBeGreaterThan(8);
      expect(r.best).toBe(pk);
      expect(kl[kl.length - 1]).toBeGreaterThan(3 * kl[pk]); // KL keeps growing after the peak
    }
  });

  it("RLVR entropy collapse: entropy crashes early, pass@64 ends below its start, pass@1 stalls", () => {
    for (const seed of SEEDS) {
      const r = simulateRun("rlvr", "collapse", seed);
      const ent = seriesOf(r, "entropy"), p64 = seriesOf(r, "pass64"), p1 = seriesOf(r, "pass1");
      const i = firstBelow(ent, 0.1);
      expect(i).toBeGreaterThan(0);
      expect(r.x[i]).toBeLessThan(350);
      expect(p64[p64.length - 1]).toBeLessThan(p64[0] - 8);
      const half = p1.slice(Math.floor(p1.length / 2));
      expect(Math.abs(slope(half) * half.length)).toBeLessThan(3); // flat second half (trend over it < 3 points)
    }
  });

  it("diffusion: EMA FID is smoother than raw; memorisation keeps FID improving but the guardrail stops early", () => {
    const h = simulateRun("diffusion", "healthy", 1);
    const raw = seriesOf(h, "fid_raw"), ema = seriesOf(h, "fid_ema");
    const rough = (v: number[]) => v.slice(2).reduce((s, x, i) => s + Math.abs(x - 2 * v[i + 1] + v[i]), 0);
    expect(rough(ema)).toBeLessThan(rough(raw) / 2);
    expect(ema.at(-1)!).toBeLessThan(raw.at(-1)! + 0.5);
    for (const seed of SEEDS) {
      const m = simulateRun("diffusion", "memo", seed);
      const fid = seriesOf(m, "fid_ema"), dup = seriesOf(m, "near_dup"), val = seriesOf(m, "val_loss");
      expect(argmin(fid)).toBeGreaterThan((2 * fid.length) / 3); // FID alone would pick a late checkpoint
      expect(fid.at(-1)!).toBeLessThan(fid[m.best] - 2); // and it is still improving after the guardrail stops
      expect(dup.at(-1)!).toBeGreaterThan(4);
      expect(dup[m.best]).toBeLessThanOrEqual(DIFF_DUP_MAX);
      expect(m.x[m.best]).toBeGreaterThan(70);
      expect(m.x[m.best]).toBeLessThan(140);
      expect(val.at(-1)! - Math.min(...val)).toBeGreaterThan(0.006); // held-out loss turns up
    }
  });

  it("runStats reports first / last / extremes with their indices", () => {
    const r = simulateRun("sft", "overfit", 1);
    const s = runStats(r);
    const val = seriesOf(r, "val_loss");
    expect(s.val_loss.first).toBe(val[0]);
    expect(s.val_loss.last).toBe(val.at(-1));
    expect(s.val_loss.minAt).toBe(argmin(val));
    expect(s.win_rate.maxAt).toBe(r.best);
    expect(Object.keys(runStats(simulateRun("dpo", "healthy", 1)))).toContain("margin");
  });
});

describe("EarlySignal: accuracy vs log-prob of the correct option", () => {
  it("SE formula √(p(1 − p)/Q) with hand-computed values", () => {
    expect(seAccuracy(0.25, 200)).toBeCloseTo(Math.sqrt(0.1875 / 200), 12);
    expect(seAccuracy(0.25, 200)).toBeCloseTo(0.030619, 6);
    expect(seAccuracy(0.5, 100)).toBeCloseTo(0.05, 12);
    expect(Z95 * seAccuracy(0.25, 2000)).toBeCloseTo(0.01898, 5);
  });

  it("softmax option probabilities sum to 1 and skill raises the correct option", () => {
    const q = makeBenchmark(1)[0];
    const p0 = optionProbs(q, 0), p3 = optionProbs(q, 3);
    expect(p0.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(p3[q.correct]).toBeGreaterThan(p0[q.correct]);
  });

  it("the lure sits on the correct option for about a quarter of the questions", () => {
    const b = makeBenchmark(1);
    const share = b.filter((q) => q.lure === q.correct).length / b.length;
    expect(Math.abs(share - CHANCE)).toBeLessThan(Z95 * seAccuracy(CHANCE, b.length));
  });

  it("skill is logistic in log-compute and strictly increasing", () => {
    const k = SCALES.map(skill);
    k.slice(1).forEach((v, i) => expect(v).toBeGreaterThan(k[i]));
    expect(skill(2.5)).toBeCloseTo(3, 12);
  });

  it("is deterministic for a seed", () => {
    expect(simulateEarly(200, 5)).toEqual(simulateEarly(200, 5));
  });

  it("accuracy starts within noise of 25%, ends clearly above; log-prob rises strictly", () => {
    for (const Q of [50, 200, 1000, 2000]) for (const seed of SEEDS) {
      const pts = simulateEarly(Q, seed);
      // 3 SE, not 1.96: across 40 seed × Q cases a 95% check would fail about twice by design
      expect(Math.abs(pts[0].acc - CHANCE)).toBeLessThanOrEqual(3 * seAccuracy(CHANCE, Q));
      expect(pts.at(-1)!.accLo).toBeGreaterThan(0.8);
      pts.slice(1).forEach((p, i) => expect(p.lp).toBeGreaterThan(pts[i].lp));
      // bands: accuracy band matches the binomial formula
      pts.forEach((p) => expect(p.accSe).toBeCloseTo(seAccuracy(p.acc, Q), 12));
    }
  });

  it("at Q = 200 the log-prob shows the gain several models before accuracy does", () => {
    expect(leadingAtChance(simulateEarly(200, 1), 200)).toBeGreaterThanOrEqual(4); // the default view
    for (const seed of SEEDS) {
      const pts = simulateEarly(200, seed);
      const a = firstDetectable(pts, "acc"), l = firstDetectable(pts, "lp");
      expect(a).toBeGreaterThanOrEqual(4); // the 4 smallest models are not measurably apart on accuracy
      expect(l).toBeGreaterThan(0);
      expect(a - l).toBeGreaterThanOrEqual(2);
      expect(pts[3].lp - pts[0].lp).toBeGreaterThan(0.5); // a big rise while accuracy is still at chance
      const j = biggestJump(pts);
      expect(j).toBeGreaterThanOrEqual(4);
      expect(j).toBeLessThanOrEqual(7);
    }
  });

  it("more questions shrink both bands by √(Q ratio)", () => {
    const small = simulateEarly(50, 1), big = simulateEarly(2000, 1);
    const ratio = small[0].accSe / big[0].accSe;
    expect(ratio).toBeGreaterThan(Math.sqrt(40) * 0.9);
    expect(ratio).toBeLessThan(Math.sqrt(40) * 1.1);
    expect(small[0].lpSe / big[0].lpSe).toBeGreaterThan(4);
  });

  it("rng is the same mulberry32 stream as the other pages", () => {
    const r = rng(1);
    expect(r()).toBeCloseTo(0.6270739405881613, 12);
  });
});
