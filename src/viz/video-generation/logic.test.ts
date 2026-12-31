import { describe, expect, it } from "vitest";
import {
  CLIP, LAB, MODELS, PATCHES, SIGMA_MAX, VAES, attnUnitsChunked, attnUnitsFull, callFlops, callsPerRun, chunkSchedule, clipTokens,
  coupledOrder, flicker, frameErrors, frameScore, framesFor, labMetrics, latentFrames, makeVideo, motion, plan, render, renderVideo,
  sweep, tokensPerLatentFrame, truePath, warpError, xtSlice, type PlanCfg,
} from "./logic";

const close = (a: number, b: number, eps = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(eps);
const model = (id: string) => MODELS.find((m) => m.id === id)!;

describe("temporal lab: the toy video", () => {
  it("the true path moves 1 px per frame and stays inside the frame even with the largest noise", () => {
    const p = truePath();
    expect(p.length).toBe(LAB.T);
    close(p[5].x - p[4].x, LAB.V);
    // worst case: x error σ·CLIP, radius R + 0.25·σ·CLIP
    const rMax = LAB.R + 0.25 * SIGMA_MAX * CLIP;
    expect(LAB.X0 - SIGMA_MAX * CLIP - rMax).toBeGreaterThan(0);
    expect(LAB.X0 + LAB.V * (LAB.T - 1) + SIGMA_MAX * CLIP + rMax).toBeLessThan(LAB.W);
    expect(LAB.Y0 - 0.5 * SIGMA_MAX * CLIP - rMax).toBeGreaterThan(0);
    expect(LAB.Y0 + 0.5 * SIGMA_MAX * CLIP + rMax).toBeLessThan(LAB.H);
  });
  it("frame errors are seeded and clipped", () => {
    expect(frameErrors(3)).toEqual(frameErrors(3));
    expect(frameErrors(3)).not.toEqual(frameErrors(4));
    for (const e of frameErrors(11, 500)) for (const v of [e.ex, e.ey, e.er]) expect(Math.abs(v)).toBeLessThanOrEqual(CLIP);
  });
  it("coupled order is a permutation, and neighbouring errors are closer than in the independent order", () => {
    for (let seed = 1; seed <= 20; seed++) {
      const errs = frameErrors(seed);
      const ord = coupledOrder(errs);
      expect([...ord].sort((a, b) => a - b)).toEqual(errs.map((_, i) => i));
      const step = (o: number[]) => o.slice(1).reduce((a, k, i) => a + Math.hypot(errs[k].ex - errs[o[i]].ex, errs[k].ey - errs[o[i]].ey, errs[k].er - errs[o[i]].er), 0);
      expect(step(ord)).toBeLessThan(step(errs.map((_, i) => i)));
    }
  });
  it("rendering is shift-equivariant for whole-pixel moves (so the real video has warp error 0)", () => {
    const a = render({ x: 12.5, y: 12.5, r: 4 }), b = render({ x: 13.5, y: 12.5, r: 4 });
    for (let i = 0; i < LAB.H; i++) for (let j = 1; j < LAB.W; j++) close(b[i * LAB.W + j], a[i * LAB.W + j - 1], 1e-12);
  });
});

describe("temporal lab: metrics", () => {
  it("real video: frame score 100, warp error 0, motion 1 px per frame, flicker = the change from motion alone", () => {
    const m = labMetrics("true", 0, 1);
    close(m.frame, 100, 1e-9);
    close(m.warp, 0, 1e-12);
    close(m.motion, 1, 1e-9);
    expect(m.flicker).toBeGreaterThan(5); // a moving disk changes pixels even when nothing is wrong
  });
  it("the per-frame metric is blind to the order: independent and coupled videos get exactly the same scores", () => {
    for (const seed of [1, 2, 7, 42]) for (const sigma of [0.5, 1, 2]) {
      const a = renderVideo(makeVideo("independent", sigma, seed)).map(frameScore).sort((x, y) => x - y);
      const b = renderVideo(makeVideo("coupled", sigma, seed)).map(frameScore).sort((x, y) => x - y);
      a.forEach((v, i) => close(v, b[i], 1e-9));
    }
  });
  it("temporal metrics catch the jitter: coupled frames have lower warp error and flicker than independent ones", () => {
    for (let seed = 1; seed <= 20; seed++) {
      const ind = labMetrics("independent", 1.5, seed), cpl = labMetrics("coupled", 1.5, seed);
      expect(cpl.warp).toBeLessThan(ind.warp);
      expect(cpl.flicker).toBeLessThan(ind.flicker);
      expect(ind.warp).toBeGreaterThan(0);
    }
  });
  it("tour numbers (σ = 1.5, seed 1): equal frame scores 90.6, warp 30.1 vs 15.0 (2.0× lower), frozen beats real on flicker only", () => {
    const tr = labMetrics("true", 1.5, 1), ind = labMetrics("independent", 1.5, 1), cpl = labMetrics("coupled", 1.5, 1), fr = labMetrics("frozen", 1.5, 1);
    expect(ind.frame.toFixed(1)).toBe("90.6");
    close(ind.frame, cpl.frame, 1e-9);
    expect(ind.warp.toFixed(1)).toBe("30.1");
    expect(cpl.warp.toFixed(1)).toBe("15.0");
    expect((ind.warp / cpl.warp).toFixed(1)).toBe("2.0");
    close(fr.frame, tr.frame, 1e-9);
    expect(fr.flicker).toBeLessThan(tr.flicker);
    expect(fr.warp.toFixed(1)).toBe("16.0");
  });
  it("the warp error of independent frames grows with σ", () => {
    const w = [0.5, 1, 2].map((s) => labMetrics("independent", s, 5).warp);
    expect(w[0]).toBeLessThan(w[1]);
    expect(w[1]).toBeLessThan(w[2]);
  });
  it("a frozen video: perfect frames and zero flicker, but no motion (and a large warp error against the true motion)", () => {
    const m = labMetrics("frozen", 0, 1);
    close(m.frame, 100, 1e-9);
    close(m.flicker, 0, 1e-12);
    close(m.motion, 0, 1e-12);
    expect(m.warp).toBeGreaterThan(5);
  });
  it("flicker and motion by hand on a tiny example", () => {
    const f0 = new Float64Array(LAB.W * LAB.H), f1 = new Float64Array(LAB.W * LAB.H);
    f0[0] = 1; f1[1] = 1; // one bright pixel moves one column right
    close(flicker([f0, f1]), 2);
    close(warpError([f0, f1]), 0);
    close(motion([f0, f1]), 1);
    expect(xtSlice([f0]).length).toBe(1);
  });
});

describe("planner: frames and tokens", () => {
  it("causal VAE: 1 + (F − 1)/t, and invalid counts throw", () => {
    expect(latentFrames(129, 4)).toBe(33);
    expect(latentFrames(81, 4)).toBe(21);
    expect(latentFrames(121, 8)).toBe(16);
    expect(latentFrames(1, 4)).toBe(1);
    expect(latentFrames(16, 1)).toBe(16);
    expect(() => latentFrames(80, 4)).toThrow();
    expect(() => latentFrames(0, 4)).toThrow();
  });
  it("frames for a duration: Wan 5 s at 16 fps → 81, LTX 5 s at 24 fps → 121", () => {
    expect(framesFor(5, 16, 4)).toBe(81);
    expect(framesFor(5, 24, 8)).toBe(121);
    expect(framesFor(0.1, 16, 4)).toBe(5);
  });
  it("reproduces the dit-flow-matching numbers: HunyuanVideo 118,800 and LTX-Video 6,144 tokens", () => {
    const h = clipTokens(1280, 720, 129, VAES.std, PATCHES.p122);
    expect(h.T).toBe(33);
    expect(h.n).toBe(3600);
    expect(h.tokens).toBe(118800);
    expect(clipTokens(768, 512, 121, VAES.ltx, PATCHES.p111).tokens).toBe(6144);
    expect(clipTokens(1280, 720, 81, VAES.std, PATCHES.p122).tokens).toBe(75600); // Wan 2.1 at 720p
    expect(tokensPerLatentFrame(832, 480, VAES.std, PATCHES.p122).n).toBe(1560);
    expect(tokensPerLatentFrame(1280, 720, VAES.ltx, PATCHES.p111).exact).toBe(false); // 720 / 32 = 22.5
  });
});

describe("planner: attention and FLOPs", () => {
  it("full vs chunked attention against hand values", () => {
    expect(attnUnitsFull(21)).toBe(441);
    // T = 21, chunk 3, context 6: 3·3 + 3·6 + 3·9 + 4 × 3·9 = 162
    expect(attnUnitsChunked(21, 3, 6)).toBe(162);
    close(attnUnitsFull(21) / attnUnitsChunked(21, 3, 6), 441 / 162);
    // context covering everything = causal attention: Σ 3 · 3k for k = 1..7 = 252
    expect(attnUnitsChunked(21, 3, 100)).toBe(252);
    // context 0: each chunk only sees itself: 7 × 9 = 63
    expect(attnUnitsChunked(21, 3, 0)).toBe(63);
    // doubling the length doubles chunked attention once the context is full, but quadruples full attention
    expect(attnUnitsChunked(42, 3, 6)).toBe(162 + 7 * 27);
    expect(attnUnitsFull(42) / attnUnitsFull(21)).toBe(4);
  });
  it("chunk schedule edge cases", () => {
    expect(chunkSchedule(10, 4, 2)).toEqual([{ start: 0, genStart: 0, end: 4 }, { start: 2, genStart: 4, end: 8 }, { start: 6, genStart: 8, end: 10 }]);
    expect(chunkSchedule(2, 4, 2)).toEqual([{ start: 0, genStart: 0, end: 2 }]);
    expect(chunkSchedule(0, 4, 2)).toEqual([]);
    expect(() => chunkSchedule(10, 0, 2)).toThrow();
    expect(() => chunkSchedule(10, 3, -1)).toThrow();
  });
  it("FLOPs formula: 2·P·N + L·4·N²·d (Wan 2.1 14B, 720p, 81 frames: ≈ 6.8 PFLOP per call, ~69% attention)", () => {
    const f = callFlops(75600, 75600, model("wan14"));
    close(f.linear, 2 * 14e9 * 75600, 1);
    close(f.attn, 40 * 4 * 75600 * 75600 * 5120, 1);
    close(f.total / 1e15, 6.7988, 1e-3);
    close(f.attn / f.total, 0.6886, 1e-3);
    expect(callsPerRun(50, true)).toBe(100);
    expect(callsPerRun(4, false)).toBe(4);
  });
  const base: PlanCfg = {
    width: 1280, height: 720, fps: 16, seconds: 5, vae: VAES.std, patch: PATCHES.p122, model: model("wan14"),
    steps: 50, cfg: true, chunk: 3, context: 6, tflops: 400,
  };
  it("plan: Wan 14B, 5 s at 720p, 50 steps with CFG ≈ 680 PFLOP ≈ 1,700 GPU-seconds at 400 TFLOP/s", () => {
    const p = plan(base);
    expect(p.frames).toBe(81);
    expect(p.tokens).toBe(75600);
    close(p.one.flops / 1e15, 679.88, 0.05);
    close(p.one.gpuSec, 1699.7, 0.2);
    close(p.one.perOutSec, 1699.7 / (81 / 16), 0.1);
    close(p.attnRatio, 441 / 162);
  });
  it("plan: chunked cost adds one cache pass per chunk and grows linearly once the context is full", () => {
    const p = plan(base);
    const m = model("wan14"), nf = 3600;
    let lin = 0, att = 0;
    for (const w of chunkSchedule(21, 3, 6)) { lin += 2 * m.params * (w.end - w.genStart) * nf; att += m.layers * 4 * (w.end - w.genStart) * nf * (w.end - w.start) * nf * m.width; }
    close(p.chunked.flops, 101 * (lin + att), 1e3);
    const a = plan({ ...base, seconds: 20 }), b = plan({ ...base, seconds: 40 });
    close(b.chunked.flops / a.chunked.flops, 2, 0.05);
    expect(b.one.flops / a.one.flops).toBeGreaterThan(3);
  });
  it("plan: KV cache per token is 2 × layers × width × 2 bytes (Wan 1.3B: 180 KiB)", () => {
    const p = plan({ ...base, width: 832, height: 480, model: model("wan13") });
    expect(p.kvPerToken).toBe(2 * 30 * 1536 * 2);
    expect(p.kvPerToken / 1024).toBe(180);
    expect(p.chunked.kvBytes).toBe(6 * 1560 * 184320);
  });
  it("tour step 4 (Wan 1.3B, 832×480, 4 steps, no CFG, chunk 3, context 18): ≈ 489 ms GPU per video second, 4.82 GiB KV", () => {
    const p = plan({ ...base, width: 832, height: 480, model: model("wan13"), steps: 4, cfg: false, chunk: 3, context: 18 });
    expect(Math.round(p.chunked.perOutSec * 1000)).toBe(489);
    expect((p.chunked.kvBytes / 2 ** 30).toFixed(2)).toBe("4.82");
    const l = plan({ ...base, width: 768, height: 512, fps: 24, vae: VAES.ltx, patch: PATCHES.p111, model: model("ltx"), steps: 20 });
    expect(l.frames).toBe(121);
    expect(l.tokens).toBe(6144);
  });
  it("sweep returns one point per duration with chunked cheaper than one shot for long clips", () => {
    const s = sweep(base, [5, 30, 60]);
    expect(s.length).toBe(3);
    expect(s[2].chunked).toBeLessThan(s[2].one);
  });
});
