import { describe, expect, it } from "vitest";
import { avgEfficiency, crossoverBatch, decodeStep, flopsPerToken, GiB, GPUS, kvBytesPerToken, MODELS, simulate, TRACE, type Req } from "./logic";

const m8 = MODELS["8b"];

describe("decode roofline", () => {
  it("8B bf16 at batch 1 on H100: 16 GB / 3.35 TB/s ≈ 4.8 ms → ≈ 209 tokens/s", () => {
    const d = decodeStep({ gpu: GPUS.h100, model: m8, wBytes: 2, kvBytes: 2, batch: 1, ctx: 1 });
    expect(d.tMem * 1e3).toBeCloseTo(4.776, 2);
    expect(d.perSeq).toBeGreaterThan(208);
    expect(d.perSeq).toBeLessThan(210);
    expect(d.bound).toBe("memory");
  });
  it("same model on L4 (300 GB/s) is ≈ 11× slower: 53 ms → ≈ 19 tokens/s; int4 weights → 75 tokens/s", () => {
    expect(decodeStep({ gpu: GPUS.l4, model: m8, wBytes: 2, kvBytes: 2, batch: 1, ctx: 1 }).perSeq).toBeCloseTo(18.75, 1);
    expect(decodeStep({ gpu: GPUS.l4, model: m8, wBytes: 0.5, kvBytes: 2, batch: 1, ctx: 1 }).perSeq).toBeCloseTo(75, 0);
  });
  it("ridge point = peak FLOP/s ÷ bandwidth: ≈ 295 for H100, ≈ 153 for A100", () => {
    expect(decodeStep({ gpu: GPUS.h100, model: m8, wBytes: 2, kvBytes: 2, batch: 1, ctx: 1 }).ridge).toBeCloseTo(295.2, 0);
    expect(decodeStep({ gpu: GPUS.a100, model: m8, wBytes: 2, kvBytes: 2, batch: 1, ctx: 1 }).ridge).toBeCloseTo(153.0, 0);
  });
  it("FLOPs per token: 2 per weight + attention over the cache", () => {
    expect(flopsPerToken(m8, 0)).toBe(16e9);
    // 4 × 32 layers × 32 heads × 128 × 2048 = 1.07e9
    expect(flopsPerToken(m8, 2048)).toBe(16e9 + 4 * 32 * 32 * 128 * 2048);
  });
  it("8B, batch 64, 2k context on H100: 16 GB + 17.2 GB read → ≈ 9.9 ms, ≈ 6,460 tokens/s, still memory-bound", () => {
    const d = decodeStep({ gpu: GPUS.h100, model: m8, wBytes: 2, kvBytes: 2, batch: 64, ctx: 2048 });
    expect(d.kv).toBe(16 * GiB); // 64 × 2048 × 128 KiB
    expect(d.tMem * 1e3).toBeCloseTo(9.9, 1);
    expect(d.tComp * 1e3).toBeCloseTo(1.1, 1);
    expect(Math.round(d.total / 10) * 10).toBe(6460);
    expect(d.bound).toBe("memory");
  });
  it("max batch that fits: (72 GiB − 14.9 GiB weights) / 256 MiB per 2k sequence = 228", () => {
    const d = decodeStep({ gpu: GPUS.h100, model: m8, wBytes: 2, kvBytes: 2, batch: 1, ctx: 2048 });
    expect(d.maxBatch).toBe(228);
    expect(decodeStep({ gpu: GPUS.l4, model: MODELS["70b"], wBytes: 2, kvBytes: 2, batch: 1, ctx: 2048 }).maxBatch).toBe(0);
  });
  it("crossover: with a tiny cache, compute catches up at ≈ ridge × bytes per weight / 2 ≈ 296 on H100", () => {
    const b = crossoverBatch({ gpu: GPUS.h100, model: m8, wBytes: 2, kvBytes: 2, ctx: 1 });
    expect(b).toBeGreaterThan(290);
    expect(b).toBeLessThan(300);
    const d = decodeStep({ gpu: GPUS.h100, model: m8, wBytes: 2, kvBytes: 2, batch: Math.ceil(b), ctx: 1 });
    expect(d.bound).toBe("compute");
  });
  it("with a 2k bf16 cache, decode never becomes compute-bound (cache bytes grow as fast as the maths)", () => {
    expect(crossoverBatch({ gpu: GPUS.h100, model: m8, wBytes: 2, kvBytes: 2, ctx: 2048 })).toBe(Infinity);
  });
  it("KV per token matches the KV-cache page: 128 KiB for 8B, 320 KiB for 70B", () => {
    expect(kvBytesPerToken(m8, 2)).toBe(131072);
    expect(kvBytesPerToken(MODELS["70b"], 2)).toBe(327680);
  });
});

const opts = (mode: "contig" | "paged", blockSize = 16) => ({ mode, slots: 384, blockSize, growth: 8 });

describe("KV allocation simulator", () => {
  it("every request finishes; paged finishes the trace in fewer ticks (13 vs 16)", () => {
    const c = simulate(TRACE, opts("contig"));
    const p = simulate(TRACE, opts("paged"));
    expect(c.at(-1)!.done).toBe(TRACE.length);
    expect(p.at(-1)!.done).toBe(TRACE.length);
    expect(c.length).toBe(16);
    expect(p.length).toBe(13);
    expect(Math.max(...p.map((f) => f.running))).toBeGreaterThan(Math.max(...c.map((f) => f.running)));
  });
  it("slot counts always add up to the memory size", () => {
    for (const f of [...simulate(TRACE, opts("contig")), ...simulate(TRACE, opts("paged", 32))]) {
      expect(f.used + f.reserved + f.internal + f.free).toBe(384);
      expect(f.used).toBe(f.lens.reduce((a, l, r) => a + (f.status[r] === "running" ? l : 0), 0));
    }
  });
  it("first tick, hand-checked: contig reserves 160 + 160, holds 8 + 32 tokens", () => {
    const f = simulate(TRACE, opts("contig"))[0];
    expect(f.used).toBe(40);
    expect(f.reserved).toBe((24 - 8) + (56 - 32));
    expect(f.internal).toBe((160 - 24) + (160 - 56));
    expect(f.free).toBe(64);
  });
  it("contig shows external fragmentation: request 4 waits with 128 free slots but a largest gap of 64", () => {
    const f = simulate(TRACE, opts("contig"))[3];
    const w = f.events.find((e) => e.kind === "wait");
    expect(w).toEqual({ kind: "wait", r: 3, need: 128, free: 128, gap: 64 });
  });
  it("paged waste is at most block_size − 1 slots per running request", () => {
    for (const bs of [4, 8, 16, 32]) {
      for (const f of simulate(TRACE, opts("paged", bs))) {
        expect(f.reserved).toBe(0);
        expect(f.internal).toBeLessThanOrEqual(f.running * (bs - 1));
      }
    }
  });
  it("paged uses memory much better than contiguous reservation", () => {
    const c = avgEfficiency(simulate(TRACE, opts("contig")));
    const p = avgEfficiency(simulate(TRACE, opts("paged")));
    expect(c).toBeLessThan(0.5);
    expect(p).toBeGreaterThan(0.9);
    expect(avgEfficiency(simulate(TRACE, opts("paged", 4)))).toBe(1); // lengths are multiples of 8
  });
  it("paged preempts the newest request when blocks run out, and still finishes everything", () => {
    const tight: Req[] = [
      { arrive: 0, prompt: 16, final: 48, max: 64 },
      { arrive: 0, prompt: 16, final: 48, max: 64 },
    ];
    const f = simulate(tight, { mode: "paged", slots: 64, blockSize: 16, growth: 16 });
    expect(f.some((x) => x.events.some((e) => e.kind === "preempt" && e.r === 1))).toBe(true);
    expect(f.at(-1)!.done).toBe(2);
    for (const x of f) expect(x.used + x.internal + x.free).toBe(64);
  });
});
