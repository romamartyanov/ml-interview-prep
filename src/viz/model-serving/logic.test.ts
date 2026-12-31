import { describe, expect, it } from "vitest";
import {
  CANARY_PRESETS, ROLL, SWEEP_LOADS, capacity, costPer1k, erlangC, fanoutSlow, mm1Factor, mmc, normInv, quantile, requiredNewN, rollout,
  rolloutLane, sampleSizePerArm, shareAbove, simulate, stagePower, sweep, type RolloutCfg, type ServeCfg,
} from "./logic";

// CPU-like replica: 10 ms per request on average, no batching. With exponential noise this is exactly M/M/c.
const MM: ServeCfg = { lambda: 80, c: 1, B: 1, T: 0, overhead: 1, perItem: 9, noise: "exp" };
const GPU: ServeCfg = { lambda: 100, c: 1, B: 16, T: 20, overhead: 30, perItem: 2, noise: "lognormal" };
const rel = (a: number, b: number) => Math.abs(a - b) / Math.abs(b);

describe("serving simulation", () => {
  it("obeys Little's law: time-average number in the system L ≈ λ·W", () => {
    for (const cfg of [MM, { ...MM, lambda: 50 }, GPU, { ...GPU, c: 4, lambda: 500, T: 10 }, { ...GPU, lambda: 5 }]) {
      const r = simulate(cfg);
      expect(rel(r.L, r.lambdaW)).toBeLessThan(0.05);
    }
  });

  it("matches M/M/1 for B = 1 with exponential service (mean and p99 of the time in the system)", () => {
    // M/M/1, μ = 100/s: W = 1/(μ − λ) → 20 ms at ρ = 0.5, 50 ms at ρ = 0.8; p99 = ln(100)/(μ − λ) → 92.1 ms, 230.3 ms.
    expect(mmc(1, 50, 100).mean).toBeCloseTo(20, 9);
    expect(mmc(1, 80, 100).mean).toBeCloseTo(50, 9);
    expect(mmc(1, 80, 100).p99).toBeCloseTo(230.2585, 3);
    for (const rho of [0.5, 0.8]) {
      const r = simulate({ ...MM, lambda: rho * 100, n: 200000 });
      const f = mmc(1, rho * 100, 100);
      expect(rel(r.mean, f.mean)).toBeLessThan(0.05);
      expect(rel(r.p99, f.p99)).toBeLessThan(0.1);
      expect(Math.abs(r.util - rho)).toBeLessThan(0.02);
    }
  });

  it("matches M/M/c (Erlang C) for c = 4", () => {
    const r = simulate({ ...MM, c: 4, lambda: 320, n: 200000 });
    const f = mmc(4, 320, 100);
    expect(rel(r.mean, f.mean)).toBeLessThan(0.05);
    expect(rel(r.p99, f.p99)).toBeLessThan(0.1);
  });

  it("gives the M/M/1 multiples 2×, 5×, 10×, 20× of the service time at ρ = 0.5, 0.8, 0.9, 0.95", () => {
    expect([0.5, 0.8, 0.9, 0.95].map((r) => Number(mm1Factor(r).toFixed(6)))).toEqual([2, 5, 10, 20]);
  });

  it("batching raises capacity but adds waiting at low load", () => {
    const b1 = { ...GPU, B: 1 };
    expect(capacity(1, 1, 30, 2)).toBeCloseTo(1000 / 32, 9); // 31.25 req/s
    expect(capacity(1, 16, 30, 2)).toBeCloseTo(16000 / 62, 9); // 258 req/s
    expect(capacity(1, 16, 30, 2) / capacity(1, 1, 30, 2)).toBeGreaterThan(8);
    const lowB1 = simulate({ ...b1, lambda: 5 }), lowB16 = simulate({ ...GPU, lambda: 5 });
    expect(lowB16.batchWait).toBeGreaterThan(10);
    expect(lowB16.p50).toBeGreaterThan(lowB1.p50 + 10);
    // at 100 req/s one replica without batching is overloaded; with B = 16 it copes
    expect(simulate({ ...b1, lambda: 100 }).stable).toBe(false);
    const hi = simulate(GPU);
    expect(hi.stable).toBe(true);
    expect(hi.meanBatch).toBeGreaterThan(2);
    expect(hi.p99).toBeLessThan(400);
  });

  it("splits the mean latency into queue wait + batch wait + compute", () => {
    for (const cfg of [GPU, { ...GPU, c: 2, lambda: 300 }, MM]) {
      const r = simulate(cfg);
      expect(r.queueWait + r.batchWait + r.compute).toBeCloseTo(r.mean, 6);
    }
    expect(simulate(MM).batchWait).toBe(0); // B = 1, T = 0: nothing to wait for
  });

  it("a timeout that is too long costs latency; zero timeout at low load is best", () => {
    const low = (T: number) => simulate({ ...GPU, c: 4, lambda: 50, T }).p99;
    expect(low(0)).toBeLessThan(low(50));
    const busy = (T: number) => simulate({ ...GPU, c: 4, lambda: 500, T });
    expect(busy(50).meanBatch).toBeGreaterThan(busy(0).meanBatch);
    expect(busy(50).p99).toBeGreaterThan(busy(10).p99);
  });

  it("percentiles are monotone and the SLO share is consistent", () => {
    for (const cfg of [MM, GPU, { ...GPU, noise: "fixed" as const }]) {
      const r = simulate(cfg);
      expect(r.p50).toBeLessThanOrEqual(r.p95);
      expect(r.p95).toBeLessThanOrEqual(r.p99);
      expect(r.p99).toBeLessThanOrEqual(r.lat[r.lat.length - 1]);
      expect(shareAbove(r.lat, r.p99)).toBeLessThanOrEqual(0.0101);
      expect(shareAbove(r.lat, r.p50)).toBeCloseTo(0.5, 2);
    }
    expect(quantile([1, 2, 3, 4], 0.5)).toBe(2.5); // numpy: np.quantile([1,2,3,4], 0.5) = 2.5
    expect(quantile([10, 20, 30, 40, 50], 0.99)).toBeCloseTo(49.6, 9);
  });

  it("sweep: latency grows with load (hockey stick)", () => {
    const s = sweep(MM);
    expect(s.length).toBe(SWEEP_LOADS.length);
    expect(s[s.length - 1].mean).toBeGreaterThan(5 * s[0].mean);
    expect(s[s.length - 1].p99).toBeGreaterThan(s[0].p99);
  });

  it("cost per 1k requests", () => {
    // $2.50 per replica-hour, 2 replicas, 200 req/s: 5 / 720000 × 1000 = $0.006944
    expect(costPer1k(2.5, 2, 200)).toBeCloseTo(0.0069444, 6);
    expect(costPer1k(2.5, 1, 0)).toBe(Infinity);
  });

  it("is deterministic and fast enough for sliders", () => {
    const a = simulate(GPU), b = simulate(GPU);
    expect(a.p99).toBe(b.p99);
    expect(a.mean).toBe(b.mean);
    expect(simulate({ ...GPU, seed: 3 }).p99).not.toBe(a.p99);
    const t0 = performance.now();
    simulate({ ...GPU, lambda: 150, c: 2 });
    sweep({ ...GPU, c: 3, T: 5 });
    expect(performance.now() - t0).toBeLessThan(400); // locally ≈ 20 ms; generous for slow CI runners
  });
});

describe("queueing formulas", () => {
  it("Erlang C: hand values", () => {
    expect(erlangC(1, 0.7)).toBeCloseTo(0.7, 12); // c = 1: P(wait) = ρ
    expect(erlangC(2, 1)).toBeCloseTo(1 / 3, 12); // classic: two servers, a = 1
    // Python: a^c/c!·c/(c−a) / (Σ_{k<c} a^k/k! + a^c/c!·c/(c−a))
    expect(erlangC(5, 4)).toBeCloseTo(0.5541125541125541, 12);
    expect(erlangC(10, 8)).toBeCloseTo(0.4091801507964435, 12);
    // M/M/5, λ = 4, μ = 1: Wq = C/(cμ − λ) = 0.5541 s, W = Wq + 1/μ = 1.5541 s
    expect(mmc(5, 4, 1).wait).toBeCloseTo(554.1125541, 5);
    expect(mmc(5, 4, 1).mean).toBeCloseTo(1554.1125541, 5);
    expect(mmc(2, 3, 1).stable).toBe(false);
  });

  it("tail at scale: 1 − 0.99^100 ≈ 0.634", () => {
    expect(fanoutSlow(0.01, 100)).toBeCloseTo(0.6339676587, 9);
    expect(fanoutSlow(0.01, 1)).toBeCloseTo(0.01, 12);
    expect(fanoutSlow(0.01, 10)).toBeCloseTo(0.0956179250, 9);
  });

  it("normal quantiles", () => {
    expect(normInv(0.975)).toBeCloseTo(1.959963984540054, 6);
    expect(normInv(0.8)).toBeCloseTo(0.8416212335729144, 6);
    expect(normInv(0.995)).toBeCloseTo(2.5758293035489, 6);
    expect(normInv(0.95)).toBeCloseTo(1.6448536269514715, 6);
    expect(normInv(0.001)).toBeCloseTo(-3.090232306167813, 5);
  });

  it("sample size per arm matches Python (statistics.NormalDist)", () => {
    expect(rel(sampleSizePerArm(0.01, 0.015, 0.05), 7746.844297802551)).toBeLessThan(1e-5);
    expect(rel(sampleSizePerArm(0.01, 0.012, 0.05), 42690.05687512468)).toBeLessThan(1e-5);
    expect(rel(sampleSizePerArm(0.05, 0.06, 0.01), 12134.447932447481)).toBeLessThan(1e-5);
    // unequal arms: with a huge old-version arm the new arm alone needs z²·p1(1 − p1)/Δ²
    const z = normInv(0.975) + normInv(0.8);
    expect(rel(requiredNewN(0.01, 0.015, 1e12, 0.05), (z * z * 0.015 * 0.985) / 0.005 ** 2)).toBeLessThan(1e-6);
  });
});

describe("rollout model", () => {
  const base: RolloutCfg = { p0: 0.01, p1: 0.02, latReg: 0, clickDrop: 0, perMin: 1000, stages: CANARY_PRESETS.standard, alpha: 0.05 };

  it("big-bang exposes at least as many requests as canary for the same regression", () => {
    for (const p1 of [0.012, 0.015, 0.02, 0.05, 0.3]) for (const stages of Object.values(CANARY_PRESETS)) {
      const r = rollout({ ...base, p1, stages });
      expect(r.lanes.bigbang.exposed).toBeGreaterThanOrEqual(r.lanes.canary.exposed);
    }
    const r = rollout(base);
    expect(r.lanes.bigbang.exposed).toBeGreaterThan(3 * r.lanes.canary.exposed);
    expect(r.lanes.bigbang.detect!).toBeLessThan(r.lanes.canary.detect!); // canary is safer but slower
  });

  it("shadow exposes 0 users, sees errors and latency, but not clicks", () => {
    for (const cfg of [base, { ...base, p1: 0.01, latReg: 100 }, { ...base, p1: 0.01, clickDrop: 0.1 }]) {
      expect(rollout(cfg).lanes.shadow.exposed).toBe(0);
    }
    expect(rollout(base).lanes.shadow.reason).toBe("errors");
    expect(rollout({ ...base, p1: 0.01, latReg: 100 }).lanes.shadow.reason).toBe("latency");
    const clicks = rollout({ ...base, p1: 0.01, clickDrop: 0.1 });
    expect(clicks.lanes.shadow.detect).toBeNull();
    expect(clicks.lanes.canary.reason).toBe("clicks");
    expect(clicks.lanes.shadow.userImpact).toBe(false);
  });

  it("a bigger regression is caught sooner", () => {
    for (const s of ["bigbang", "canary", "bluegreen", "shadow"] as const) {
      const ts = [0.015, 0.02, 0.05].map((p1) => rolloutLane({ ...base, p1 }, s).detect ?? Infinity);
      expect(ts[0]).toBeGreaterThanOrEqual(ts[1]);
      expect(ts[1]).toBeGreaterThanOrEqual(ts[2]);
    }
    expect(rolloutLane({ ...base, p1: 0.015 }, "canary").detect!).toBeGreaterThan(rolloutLane({ ...base, p1: 0.05 }, "canary").detect!);
  });

  it("hand-checked canary run: 1% → 2%, standard schedule", () => {
    // Stages 1% and 5% (10 min each) collect 100 + 500 new requests. At 25% (250/min) the expected z reaches
    // z_{0.025} + z_{0.2} = 2.80 after 4 more minutes: minute 24. Rollback (1 min) at 25%: 600 + 5·250 = 1850 exposed.
    const c = rolloutLane(base, "canary");
    expect(c.detect).toBe(24);
    expect(c.back).toBe(25);
    expect(c.exposed).toBeCloseTo(1850, 9);
    expect(c.extraErrors).toBeCloseTo(18.5, 9);
    // big-bang: caught after 3 min (3000 new vs 3000 old before the switch), then a 10-min redeploy at 100%
    const b = rolloutLane(base, "bigbang");
    expect(b.detect).toBe(3);
    expect(b.exposed).toBeCloseTo(1000 * (3 + ROLL.redeployMin), 9);
  });

  it("blue-green: smoke test catches a crash with zero users, rolls back in a minute otherwise", () => {
    const crash = rolloutLane({ ...base, p1: 0.3 }, "bluegreen");
    expect(crash.reason).toBe("smoke");
    expect(crash.exposed).toBe(0);
    const bg = rolloutLane({ ...base, p1: 0.05 }, "bluegreen"), bb = rolloutLane({ ...base, p1: 0.05 }, "bigbang");
    expect(bg.back! - bg.detect!).toBe(ROLL.shiftMin);
    expect(bg.exposed).toBeLessThan(bb.exposed);
    expect(bg.doubleCapacity).toBe(true);
  });

  it("a small first stage can't see a small regression", () => {
    const small = { ...base, p1: 0.012 };
    const st = stagePower(small, 0);
    expect(st.nNew).toBeCloseTo(100, 9); // 1% × 1000/min × 10 min
    expect(st.enough).toBe(false);
    expect(st.perArm).toBeGreaterThan(40000);
    expect(st.minutes).toBeGreaterThan(1000);
    expect(stagePower({ ...base, p1: 0.3 }, 0).enough).toBe(true);
  });

  it("no regression: nothing fires", () => {
    const r = rollout({ ...base, p1: 0.01 });
    for (const l of Object.values(r.lanes)) expect(l.detect).toBeNull();
  });
});
