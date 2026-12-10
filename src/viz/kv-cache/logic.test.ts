import { describe, expect, it } from "vitest";
import { decodeStepTime, fmtBytes, fmtTokens, GiB, KiB, kvBytesPerToken, kvWork, kvWorkUpTo, memoryPlan } from "./logic";

const llama8b = { layers: 32, kvHeads: 8, headDim: 128, params: 8e9 };
const mha8b = { layers: 32, kvHeads: 32, headDim: 128, params: 8e9 };
const llama70b = { layers: 80, kvHeads: 8, headDim: 128, params: 70e9 };

describe("K/V work with and without the cache", () => {
  it("matches the toy example: 5-token prompt, 5 new tokens", () => {
    const w = kvWork(5, 5);
    expect(w.lens).toEqual([5, 6, 7, 8, 9]);
    expect(w.withCache).toBe(9);
    expect(w.withoutCache).toBe(35);
  });
  it("1000-token prompt + 1000 new tokens: 1,999 vs 1,499,500", () => {
    const w = kvWork(1000, 1000);
    expect(w.withCache).toBe(1999);
    expect(w.withoutCache).toBe(1_499_500);
  });
  it("cumulative counts agree with the totals", () => {
    const u = kvWorkUpTo(5, 4);
    expect(u).toEqual({ withCache: 9, withoutCache: 35, cacheLen: 9 });
    expect(kvWorkUpTo(5, 0)).toEqual({ withCache: 5, withoutCache: 5, cacheLen: 5 });
  });
  it("rejects empty inputs", () => {
    expect(() => kvWork(0, 3)).toThrow();
  });
});

describe("KV cache size", () => {
  it("8B GQA in bf16 is 128 KiB per token, 1 GiB per 8k sequence", () => {
    expect(kvBytesPerToken(llama8b, 2)).toBe(128 * KiB);
    expect(kvBytesPerToken(llama8b, 2) * 8192).toBe(GiB);
  });
  it("MHA (32 KV heads) is 4× bigger; 70B GQA is 320 KiB per token", () => {
    expect(kvBytesPerToken(mha8b, 2)).toBe(512 * KiB);
    expect(kvBytesPerToken(llama70b, 2)).toBe(320 * KiB);
  });
  it("fp8 halves and int4 quarters the cache", () => {
    expect(kvBytesPerToken(llama8b, 1)).toBe(64 * KiB);
    expect(kvBytesPerToken(llama8b, 0.5)).toBe(32 * KiB);
  });
});

describe("memory plan", () => {
  it("8B bf16 on 80 GiB at 8k context fits 57 sequences", () => {
    const p = memoryPlan({ model: llama8b, kvBytes: 2, wBytes: 2, context: 8192, batch: 1, gpuGiB: 80 });
    // 80 − 8 (10% overhead) − 14.9 (weights) = 57.1 GiB for KV; 1 GiB per sequence
    expect(p.maxSeqs).toBe(57);
    expect(p.fits).toBe(true);
  });
  it("70B in bf16 does not fit on one 80 GiB GPU", () => {
    const p = memoryPlan({ model: llama70b, kvBytes: 2, wBytes: 2, context: 8192, batch: 1, gpuGiB: 80 });
    expect(p.weightsFit).toBe(false);
    expect(p.maxSeqs).toBe(0);
    expect(p.fits).toBe(false);
  });
  it("70B with fp8 weights leaves room for only a couple of 8k sequences", () => {
    const bf16kv = memoryPlan({ model: llama70b, kvBytes: 2, wBytes: 1, context: 8192, batch: 1, gpuGiB: 80 });
    const fp8kv = memoryPlan({ model: llama70b, kvBytes: 1, wBytes: 1, context: 8192, batch: 1, gpuGiB: 80 });
    expect(bf16kv.maxSeqs).toBe(2); // (72 − 65.2) / 2.5
    expect(fp8kv.maxSeqs).toBe(5); // (72 − 65.2) / 1.25
  });
  it("batch × context multiplies the KV part", () => {
    const a = memoryPlan({ model: llama8b, kvBytes: 2, wBytes: 2, context: 4096, batch: 8, gpuGiB: 80 });
    const b = memoryPlan({ model: llama8b, kvBytes: 2, wBytes: 2, context: 8192, batch: 16, gpuGiB: 80 });
    expect(b.kv / a.kv).toBe(4);
    expect(a.kv).toBe(4 * GiB);
  });
});

describe("decode is memory-bound", () => {
  it("8B, batch 32, 8k context: about 15 ms per step on 3.35 TB/s", () => {
    const t = decodeStepTime({ weights: 16e9, kvRead: 32 * GiB, bandwidth: 3.35e12 });
    expect(t).toBeGreaterThan(0.0149);
    expect(t).toBeLessThan(0.0152);
  });
});

describe("formatting", () => {
  it("formats bytes and tokens", () => {
    expect(fmtBytes(128 * KiB)).toBe("128 KiB");
    expect(fmtBytes(2.5 * GiB)).toBe("2.5 GiB");
    expect(fmtTokens(8192)).toBe("8k");
    expect(fmtTokens(131072)).toBe("128k");
    expect(fmtTokens(512)).toBe("512");
  });
});
