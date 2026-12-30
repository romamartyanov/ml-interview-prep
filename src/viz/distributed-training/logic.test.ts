import { describe, expect, it } from "vitest";
import {
  GB, GPU_MEM, MICRO_BATCHES, MODELS, RESERVE, activationBytes, bubbleClosedForm, bubbleOverIdeal, commPerStep, computeSeconds,
  fmtBytes, inFlightSeries, interleavedM, layerActBytes, minGpusToFit, modelStateBytes, num, pipelineSchedule, plan,
  planWarnings, ringAllReduceBytes, simulate, stageOrders, type PlanInput, type Schedule,
} from "./logic";

const close = (a: number, b: number, rel = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(rel * Math.max(1, Math.abs(b)));
const m7 = MODELS["7b"], m70 = MODELS["70b"];

describe("model states (ZeRO paper accounting, 16 bytes per parameter)", () => {
  it("7B on 8 GPUs: DDP 112, ZeRO-1 38.5, ZeRO-2 26.25, ZeRO-3 14 GB (hand-checked)", () => {
    // DDP: 16 × 7 = 112. ZeRO-1: 4 × 7 + 12 × 7 / 8 = 28 + 10.5. ZeRO-2: 2 × 7 + 14 × 7 / 8 = 14 + 12.25. ZeRO-3: 112 / 8.
    const want = [112, 38.5, 26.25, 14];
    ([0, 1, 2, 3] as const).forEach((z) => close(modelStateBytes(7e9, z, 8).total / GB, want[z]));
  });

  it("splits into params / grads / optimizer as 2 / 2 / 12 bytes, sharded by stage", () => {
    const s0 = modelStateBytes(7e9, 0, 8);
    expect([s0.params, s0.grads, s0.optimizer].map((x) => x / GB)).toEqual([14, 14, 84]);
    const s1 = modelStateBytes(7e9, 1, 8);
    expect([s1.params, s1.grads, s1.optimizer].map((x) => x / GB)).toEqual([14, 14, 10.5]);
    const s2 = modelStateBytes(7e9, 2, 8);
    expect([s2.params, s2.grads, s2.optimizer].map((x) => x / GB)).toEqual([14, 1.75, 10.5]);
    const s3 = modelStateBytes(7e9, 3, 8);
    expect([s3.params, s3.grads, s3.optimizer].map((x) => x / GB)).toEqual([1.75, 1.75, 10.5]);
  });

  it("70B with ZeRO-3 on 8 GPUs needs 16 × 70 / 8 = 140 GB; on 64 GPUs 17.5 GB", () => {
    close(modelStateBytes(70e9, 3, 8).total / GB, 140);
    close(modelStateBytes(70e9, 3, 64).total / GB, 17.5);
  });

  it("TP and PP divide the model first, then ZeRO divides by the DP degree", () => {
    // 70B, TP 8, PP 4 → Ψ_local = 70 / 32 = 2.1875B; ZeRO-1 over DP 2: 4 × 2.1875 + 12 × 2.1875 / 2 = 8.75 + 13.125.
    const s = modelStateBytes(70e9, 1, 2, 8, 4);
    close(s.local, 2.1875e9);
    close(s.total / GB, 21.875);
  });

  it("with DP = 1 every ZeRO stage equals DDP", () => {
    for (const z of [1, 2, 3] as const) close(modelStateBytes(7e9, z, 1).total, modelStateBytes(7e9, 0, 1).total);
  });
});

describe("communication", () => {
  it("ring all-reduce sends 2(N−1)/N × S per GPU", () => {
    expect(ringAllReduceBytes(100, 1)).toBe(0);
    expect(ringAllReduceBytes(100, 2)).toBe(100);
    expect(ringAllReduceBytes(100, 4)).toBe(150);
    close(ringAllReduceBytes(100, 8), 175);
    close(ringAllReduceBytes(1, 1024), 2 * 1023 / 1024);
  });

  const base = { model: m7, dp: 8, tp: 1, pp: 1, seq: 2048, micro: 1, checkpointing: false };
  it("DP traffic per forward-backward pass: DDP, ZeRO-1 and ZeRO-2 send the same; ZeRO-3 sends 1.5×", () => {
    const c = ([0, 1, 2, 3] as const).map((zero) => commPerStep({ ...base, zero }).dpPerPass);
    // 7B, 8 GPUs: 2 × 7/8 × (7e9 × 2 bytes) = 24.5 GB; ZeRO-3: 3 × 7/8 × 14 GB = 36.75 GB
    close(c[0] / GB, 24.5);
    expect(c[1]).toBe(c[0]);
    expect(c[2]).toBe(c[0]);
    close(c[3] / c[0], 1.5);
    close(c[3] / GB, 36.75);
  });

  it("DP traffic per step with m micro-batches: DDP / ZeRO-1 once, ZeRO-2 m + 1 passes, ZeRO-3 3m passes", () => {
    const c = ([0, 1, 2, 3] as const).map((zero) => commPerStep({ ...base, zero }).dp);
    const pass = (7 / 8) * 14 * GB; // one ring pass over the 14 GB of bf16 weights / gradients
    close(c[0], 2 * pass);
    expect(c[1]).toBe(c[0]);
    close(c[2], (MICRO_BATCHES + 1) * pass);
    close(c[3], 3 * MICRO_BATCHES * pass); // 8 micro-batches: 294 GB
    close(commPerStep({ ...base, zero: 3, m: 1 }).dp, commPerStep({ ...base, zero: 3, m: 1 }).dpPerPass);
    expect(commPerStep({ ...base, zero: 3, dp: 1 }).dp).toBe(0);
  });

  it("TP traffic: 4 all-reduces per layer of b·s·h·2 bytes (6 with recompute), times layers and micro-batches", () => {
    const c = commPerStep({ ...base, zero: 0, dp: 1, tp: 8 });
    const act = 1 * 2048 * 4096 * 2;
    close(c.tpPerLayer, 4 * (2 * 7 / 8) * act);
    close(c.tp, c.tpPerLayer * 32 * MICRO_BATCHES);
    const r = commPerStep({ ...base, zero: 0, dp: 1, tp: 8, checkpointing: true });
    close(r.tpPerLayer / c.tpPerLayer, 1.5);
    expect(commPerStep({ ...base, zero: 0 }).tp).toBe(0);
  });

  it("PP traffic: one activation forward + one gradient backward per micro-batch, split over TP ranks", () => {
    const c = commPerStep({ ...base, zero: 0, dp: 2, pp: 4 });
    close(c.pp, 2 * 2048 * 4096 * 2 * MICRO_BATCHES);
    close(commPerStep({ ...base, zero: 0, dp: 1, pp: 4, tp: 2 }).pp, c.pp / 2);
  });

  it("links follow the TP → DP → PP rank order with 8 GPUs per node", () => {
    const l = (tp: number, dp: number, pp: number) => commPerStep({ ...base, zero: 0, tp, dp, pp }).link;
    expect(l(8, 1, 1)).toEqual({ tp: "nvlink", dp: "nvlink", pp: "nvlink" });
    expect(l(16, 1, 1).tp).toBe("net");
    expect(l(1, 8, 1).dp).toBe("nvlink");
    expect(l(1, 16, 1).dp).toBe("net");
    expect(l(8, 2, 4)).toEqual({ tp: "nvlink", dp: "net", pp: "net" });
    expect(l(2, 2, 2).pp).toBe("nvlink");
  });

  it("compute time follows 6Ψ per token (8Ψ with checkpointing)", () => {
    const t = computeSeconds(m7, 1, 1, 2048, 1, false);
    close(t, (6 * 7e9 * 8 * 2048) / (989e12 * 0.4));
    close(computeSeconds(m7, 1, 1, 2048, 1, true) / t, 8 / 6);
    close(computeSeconds(m7, 2, 4, 2048, 1, false), t / 8);
  });
});

describe("activation memory (Korthikanti et al.)", () => {
  it("one layer of 7B, s = 2048, b = 1, no TP: s·b·h·(34 + 5·a·s/h) by hand", () => {
    // 2048 × 1 × 4096 = 8,388,608; 5 × 32 × 2048 / 4096 = 80; × (34 + 80) = 956,301,312 bytes
    expect(layerActBytes(m7, 2048, 1, 1, false, false)).toBe(956_301_312);
    // without the attention-score term (FlashAttention): 8,388,608 × 34 = 285,212,672
    expect(layerActBytes(m7, 2048, 1, 1, false, true)).toBe(285_212_672);
  });

  it("TP alone splits only part of it; TP + SP splits all of it by t", () => {
    const sbh = 2048 * 4096;
    close(layerActBytes(m7, 2048, 1, 8, false, false), sbh * (10 + 24 / 8 + 80 / 8));
    close(layerActBytes(m7, 2048, 1, 8, true, false), (sbh * 114) / 8);
    close(layerActBytes(m7, 2048, 1, 8, true, true), (sbh * 34) / 8);
  });

  it("full checkpointing keeps 2·s·b·h per layer plus one layer's working set", () => {
    const a = activationBytes({ model: m7, seq: 2048, micro: 1, tp: 1, sp: false, checkpointing: true, flash: true, pp: 1 });
    close(a.total, 32 * 2 * 2048 * 4096 + 34 * 2048 * 4096);
    const full = activationBytes({ model: m7, seq: 2048, micro: 1, tp: 1, sp: false, checkpointing: false, flash: true, pp: 1 });
    close(full.total, 32 * 34 * 2048 * 4096);
  });

  it("1F1B: the first stage holds p micro-batches of L/p layers (= all L layers); GPipe holds m", () => {
    const one = activationBytes({ model: m7, seq: 2048, micro: 1, tp: 1, sp: false, checkpointing: false, flash: true, pp: 1 });
    const f = activationBytes({ model: m7, seq: 2048, micro: 1, tp: 1, sp: false, checkpointing: false, flash: true, pp: 4, m: 8 });
    expect(f.inFlight).toBe(4);
    expect(f.layersPerStage).toBe(8);
    close(f.total, one.total);
    const g = activationBytes({ model: m7, seq: 2048, micro: 1, tp: 1, sp: false, checkpointing: false, flash: true, pp: 4, m: 8, schedule: "gpipe" });
    expect(g.inFlight).toBe(8);
    close(g.total, 2 * one.total);
  });
});

describe("planner", () => {
  const p7: PlanInput = { model: m7, gpus: 8, zero: 0, tp: 1, pp: 1, seq: 2048, micro: 1, checkpointing: false, sp: false, flash: true };
  it("adds states + activations + reserve and checks the 80 GB line", () => {
    const r = plan(p7);
    if (!r.valid) throw new Error("expected valid");
    close(r.total, 112 * GB + 32 * 34 * 2048 * 4096 + RESERVE);
    expect(r.fits).toBe(false);
    expect(r.warnings).toContain("noFit");
    const z1 = plan({ ...p7, zero: 1 });
    expect(z1.valid && z1.fits).toBe(true);
  });

  it("warns about bad layouts", () => {
    expect(planWarnings({ ...p7, tp: 16 })).toContain("invalid");
    expect(planWarnings({ ...p7, gpus: 32, tp: 16 })).toContain("tpCross");
    expect(planWarnings({ ...p7, model: { ...m7, layers: 30 }, pp: 4 })).toContain("layers");
    expect(planWarnings({ ...p7, model: MODELS["13b"], gpus: 16, tp: 16 })).toContain("heads"); // 40 heads
    expect(planWarnings({ ...p7, sp: true })).toContain("spNoTp");
    expect(planWarnings({ ...p7, zero: 3, pp: 2 })).toContain("zeroPp");
    expect(planWarnings({ ...p7, gpus: 64, tp: 8, pp: 4, zero: 1, sp: true })).toEqual([]);
    expect(plan({ ...p7, tp: 16 }).valid).toBe(false);
  });

  it("70B with ZeRO-3 and checkpointing at s = 4096: 8 GPUs do not fit, the smallest fitting count is 32", () => {
    const p70: PlanInput = { ...p7, model: m70, zero: 3, seq: 4096, checkpointing: true };
    const r = plan(p70);
    expect(r.valid && !r.fits).toBe(true);
    // 32 GPUs: 16 × 70 / 32 = 35 GB states + 6.51 GB activations + 6 GB reserve < 80; 16 GPUs: 70 GB states alone + rest > 80
    expect(minGpusToFit(p70, [8, 16, 32, 64, 128, 256])).toBe(32);
    expect(GPU_MEM).toBe(80 * GB);
  });
});

describe("pipeline schedules", () => {
  const SCHEDS: Schedule[] = ["gpipe", "1f1b", "interleaved"];
  const CASES: [number, number][] = [[2, 1], [2, 2], [2, 7], [3, 5], [4, 4], [4, 8], [4, 16], [5, 10], [8, 8], [8, 16], [6, 3]];

  it("every schedule respects its invariants", () => {
    for (const s of SCHEDS) for (const [p, mIn] of CASES) {
      const r = pipelineSchedule(p, mIn, s);
      const v = r.v, V = p * v;
      // each (stage, chunk, micro-batch) has exactly one F and one B
      expect(r.ops.length).toBe(2 * p * v * r.m);
      const at = (kind: string, vs: number, mb: number) =>
        r.ops.find((o) => o.kind === kind && o.chunk * p + o.stage === vs && o.mb === mb)!;
      for (let vs = 0; vs < V; vs++) for (let mb = 0; mb < r.m; mb++) {
        const f = at("F", vs, mb), b = at("B", vs, mb);
        expect(f.start).toBeLessThan(b.start); // F before B on the same stage
        if (vs > 0) expect(f.start).toBeGreaterThanOrEqual(at("F", vs - 1, mb).end); // forward flows down the stages
        if (vs < V - 1) expect(b.start).toBeGreaterThanOrEqual(at("B", vs + 1, mb).end); // backward flows back up
        else expect(b.start).toBeGreaterThanOrEqual(f.end);
        close(f.end - f.start, 1 / v);
        close(b.end - b.start, 2 / v);
      }
      // no overlap on a device
      for (let i = 0; i < p; i++) {
        const mine = r.ops.filter((o) => o.stage === i).sort((a, b) => a.start - b.start);
        for (let k = 1; k < mine.length; k++) expect(mine[k].start).toBeGreaterThanOrEqual(mine[k - 1].end - 1e-12);
      }
    }
  });

  it("GPipe and 1F1B: makespan 3(m + p − 1) and measured bubble = (p − 1)/(m + p − 1) of the total", () => {
    for (const s of ["gpipe", "1f1b"] as const) for (const [p, m] of CASES) {
      const r = pipelineSchedule(p, m, s);
      close(r.makespan, 3 * (m + p - 1));
      close(r.bubble, (p - 1) / (m + p - 1));
      close(r.bubble, r.closedForm);
      close(bubbleOverIdeal(p, m, s), (p - 1) / m);
    }
  });

  it("p = 4, m = 4 → 43%; m = 16 → 16%", () => {
    expect(Math.round(pipelineSchedule(4, 4, "gpipe").bubble * 100)).toBe(43);
    expect(Math.round(pipelineSchedule(4, 16, "gpipe").bubble * 100)).toBe(16);
  });

  it("interleaved (v = 2): measured bubble matches (p − 1)/(v·m + p − 1), i.e. (p − 1)/(v·m) of the ideal time", () => {
    // With free communication and t_B = 2·t_F the event simulation of Megatron-LM's interleaved order reproduces the
    // closed form exactly for every m that is a multiple of p (checked here for m = p, 2p, 4p). The closed form assumes
    // the bubble is (p − 1) chunk-steps of (t_F + t_B)/v, which is what the warm-up/cool-down produces. A real run
    // would add a little more, because interleaving doubles the point-to-point messages and they are not free.
    for (const [p, m] of [[2, 2], [2, 4], [2, 8], [3, 6], [4, 4], [4, 8], [4, 16], [8, 8], [8, 16]]) {
      const r = pipelineSchedule(p, m, "interleaved");
      close(r.bubble, (p - 1) / (2 * m + p - 1));
      close(r.bubble, r.closedForm);
      close(r.makespan, 3 * m + (3 * (p - 1)) / 2);
      close(r.overIdeal, (p - 1) / (2 * m));
    }
    // and it is smaller than 1F1B's bubble at the same p and m
    expect(pipelineSchedule(4, 16, "interleaved").bubble).toBeLessThan(pipelineSchedule(4, 16, "1f1b").bubble / 1.8);
  });

  it("interleaved rounds m to a multiple of p", () => {
    expect(interleavedM(4, 7)).toBe(4);
    expect(interleavedM(4, 1)).toBe(4);
    expect(interleavedM(3, 16)).toBe(15);
    expect(pipelineSchedule(4, 6, "interleaved").m).toBe(4);
    expect(() => simulate(stageOrders(4, 6, "interleaved"), 4, 2)).toThrow();
  });

  it("activations in flight: GPipe m on every stage, 1F1B p − i on stage i (capped at m)", () => {
    for (const [p, m] of CASES) {
      const g = pipelineSchedule(p, m, "gpipe"), f = pipelineSchedule(p, m, "1f1b");
      expect(g.peak).toEqual(Array(p).fill(m));
      expect(f.peak).toEqual(Array.from({ length: p }, (_, i) => Math.min(p - i, m)));
      expect(f.peak[0]).toBeLessThanOrEqual(p);
    }
    // stage 1 with 1F1B vs GPipe at p = 4, m = 16: 4 vs 16 micro-batches
    expect(pipelineSchedule(4, 16, "1f1b").peak[0]).toBe(4);
    expect(pipelineSchedule(4, 16, "gpipe").peak[0]).toBe(16);
  });

  it("interleaved stage 1 holds p + (p − 1)/v stage-micro-batches once m > p (Korthikanti et al.: L·(1 + (p−1)/(p·v)) layers)", () => {
    for (const p of [2, 4, 8]) close(pipelineSchedule(p, 2 * p, "interleaved").peak[0], p + (p - 1) / 2);
  });

  it("the in-flight series goes back to zero at the end", () => {
    const r = pipelineSchedule(4, 8, "1f1b");
    const s = inFlightSeries(r.ops, 0, 1);
    expect(s[s.length - 1].n).toBe(0);
    expect(Math.max(...s.map((x) => x.n))).toBe(4);
  });

  it("closed form helper", () => {
    close(bubbleClosedForm(4, 4, "gpipe"), 3 / 7);
    close(bubbleClosedForm(4, 16, "interleaved"), 3 / 35);
  });
});

describe("formatting", () => {
  it("trims decimals", () => {
    expect(num(38.5)).toBe("38.5");
    expect(num(26.25)).toBe("26.25");
    expect(num(140)).toBe("140");
    expect(num(127.13)).toBe("127");
    expect(fmtBytes(24.5e9)).toBe("24.5 GB");
    expect(fmtBytes(134e6)).toBe("134 MB");
    expect(fmtBytes(67.1e6)).toBe("67.1 MB");
  });
});
