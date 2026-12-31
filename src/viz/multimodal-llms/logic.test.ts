import { describe, expect, it } from "vitest";
import { kvBytesPerToken as kvPage } from "../kv-cache/logic";
import {
  BASE_CFG, CALC_STRATEGIES, PRESETS, VIDEO_STYLES, calcVisual, closestGrid, countTokens, kvBytesPerToken, llavaNextTokens,
  llmAttnFlops, llmLinearFlops, pyRound, qwenTokens, readability, requestCost, smartResize, videoItems, vitFlops, type TokenCfg,
} from "./logic";

const cfg = (over: Partial<TokenCfg>): TokenCfg => ({ ...BASE_CFG, ...over });
const A4 = { width: 1240, height: 1754 };
const llava = PRESETS.find((p) => p.id === "llava")!;
const qwen = PRESETS.find((p) => p.id === "qwen")!;

describe("pyRound (Python's round, half to even)", () => {
  it("rounds halves to the even neighbour and the rest normally", () => {
    expect(pyRound(2.5)).toBe(2);
    expect(pyRound(3.5)).toBe(4);
    expect(pyRound(0.5)).toBe(0);
    expect(pyRound(2.4999)).toBe(2);
    expect(pyRound(62.64)).toBe(63);
    expect(pyRound(44.28)).toBe(44);
  });
});

describe("smartResize (Qwen2-VL)", () => {
  it("rounds each side to the nearest multiple of 28", () => {
    // 1754 / 28 = 62.64 → 63 × 28 = 1764; 1240 / 28 = 44.29 → 44 × 28 = 1232
    expect(smartResize(1754, 1240, 28, 3136, 16384 * 784)).toEqual({ h: 1764, w: 1232 });
    expect(smartResize(224, 224)).toEqual({ h: 224, w: 224 });
    expect(smartResize(1344, 1344, 28, 3136, 16384 * 784)).toEqual({ h: 1344, w: 1344 });
  });
  it("shrinks with floor above max_pixels and keeps the aspect ratio", () => {
    // class default max_pixels = 28 · 28 · 1280: 1344² → 980²; A4 → 1176 × 840
    expect(smartResize(1344, 1344)).toEqual({ h: 980, w: 980 });
    expect(smartResize(1754, 1240)).toEqual({ h: 1176, w: 840 });
    expect(smartResize(1080, 1920)).toEqual({ h: 728, w: 1316 });
    const r = smartResize(1754, 1240);
    expect(r.h * r.w).toBeLessThanOrEqual(28 * 28 * 1280);
  });
  it("grows with ceil below min_pixels", () => {
    const r = smartResize(20, 30);
    expect(r).toEqual({ h: 56, w: 84 }); // same as transformers' Qwen2VLImageProcessor on a 30 × 20 image
    expect(r.h % 28).toBe(0);
    expect(r.w % 28).toBe(0);
    expect(r.h * r.w).toBeGreaterThanOrEqual(3136);
  });
  it("rejects bad input", () => {
    expect(() => smartResize(0, 10)).toThrow();
    expect(() => smartResize(10, 3000)).toThrow();
  });
});

describe("token counts per strategy", () => {
  it("LLaVA-1.5: 336 px / 14 = 24 → 576 tokens, whatever the input size", () => {
    const r = countTokens(cfg({ strategy: "resize", size: 336, ...A4 }));
    expect(r.llm).toBe(576);
    expect(r.passes).toBe(1);
    expect(r.padded).toBe(true);
    expect(countTokens(cfg({ strategy: "resize", size: 224 })).llm).toBe(256);
  });
  it("BLIP-2 Q-Former: 32 tokens out of 256 patches", () => {
    const r = countTokens(cfg({ strategy: "qformer", queries: 32 }));
    expect(r.llm).toBe(32);
    expect(r.patches).toBe(256);
  });
  it("AnyRes 2 × 2 tiles of 336 + a global view → 5 × 576 = 2,880 (before newline tokens)", () => {
    const r = countTokens(cfg({ strategy: "tiling", tile: 336, grid: "2x2", global: true, merge: 1 }));
    expect(r.llm).toBe(2880);
    expect(r.passes).toBe(5);
    expect(countTokens(cfg({ strategy: "tiling", tile: 336, grid: "2x2", global: false, merge: 1 })).llm).toBe(2304);
    // one tile: no global view is added
    expect(countTokens(cfg({ strategy: "tiling", tile: 336, grid: "1x1", global: true, merge: 1 })).llm).toBe(576);
  });
  it("a fixed grid keeps the aspect ratio and pads; the auto grid stretches", () => {
    const fixed = countTokens(cfg({ strategy: "tiling", tile: 336, grid: "2x2", merge: 1, width: 1920, height: 1080 }));
    expect(fixed.scale).toBeCloseTo(672 / 1920, 9);
    expect(fixed.padded).toBe(true);
    expect(fixed.seenH).toBeCloseTo(378, 9);
    const auto = countTokens(cfg({ strategy: "tiling", tile: 448, grid: "auto", merge: 4, width: 1920, height: 1080 }));
    expect([auto.cols, auto.rows]).toEqual([4, 2]);
    expect(auto.scale).toBeCloseTo(896 / 1080, 9);
    expect(auto.llm).toBe(9 * 256);
  });
  it("InternVL-style: 448 tiles, pixel shuffle → 256 per tile, auto grid + thumbnail", () => {
    const photo = countTokens(cfg({ strategy: "tiling", tile: 448, grid: "auto", maxTiles: 12, merge: 4 }));
    expect([photo.cols, photo.rows]).toEqual([3, 3]);
    expect(photo.llm).toBe(2560);
    const a4 = countTokens(cfg({ strategy: "tiling", tile: 448, grid: "auto", maxTiles: 12, merge: 4, ...A4 }));
    expect([a4.cols, a4.rows]).toEqual([2, 3]);
    expect(a4.llm).toBe(1792);
  });
  it("Qwen2-VL dynamic: 224² → 64 (+2 markers), 1344² → 2,304, A4 → 1,260 or 2,772", () => {
    const small = countTokens(cfg({ strategy: "dynamic", width: 224, height: 224, maxTokens: 1280 }));
    expect(small.visual).toBe(64);
    expect(small.llm).toBe(66);
    expect(countTokens(cfg({ strategy: "dynamic", maxTokens: 16384 })).visual).toBe(2304);
    expect(countTokens(cfg({ strategy: "dynamic", maxTokens: 1280 })).visual).toBe(1225);
    expect(countTokens(cfg({ strategy: "dynamic", maxTokens: 1280, ...A4 })).visual).toBe(1260);
    expect(countTokens(cfg({ strategy: "dynamic", maxTokens: 16384, ...A4 })).visual).toBe(2772);
    expect(qwenTokens(448, 448).tokens).toBe(256);
    expect(() => qwenTokens(450, 448)).toThrow();
  });
  it("effective scale: how much a letter on the A4 page shrinks", () => {
    const s = (o: Partial<TokenCfg>) => countTokens(cfg({ ...A4, ...o })).scale;
    expect(16 * s({ strategy: "resize", size: 336 })).toBeCloseTo(3.065, 2);
    expect(16 * s({ strategy: "tiling", tile: 336, grid: "2x2", merge: 1 })).toBeCloseTo(6.13, 2);
    expect(16 * s({ strategy: "tiling", tile: 448, grid: "auto", merge: 4 })).toBeCloseTo(12.26, 2);
    expect(16 * s({ strategy: "dynamic", maxTokens: 1280 })).toBeCloseTo(10.73, 2);
  });
});

describe("llavaNextTokens (Hugging Face LLaVA-NeXT count after unpadding + newline tokens)", () => {
  it("matches the real LlavaNextProcessor (llava-v1.6-mistral-7b-hf) on the tour images", () => {
    // 1344²: 2 × 2 grid, nothing to unpad: 48 × 48 + 48 newlines + 576 base = 2,928
    expect(llavaNextTokens(1344, 1344, 2, 2)).toEqual({ unpadded: 2304, newline: 48, base: 576, total: 2928 });
    // A4 1240 × 1754 in a 2 × 2 grid: width 48 → 34 patch columns, 48 × 34 + 48 + 576 = 2,256
    expect(llavaNextTokens(1240, 1754, 2, 2).total).toBe(2256);
    expect(llavaNextTokens(1920, 1080, 2, 2).total).toBe(1948);
    expect(llavaNextTokens(600, 1800, 1, 3).total).toBe(2376);
  });
});

describe("closestGrid (InternVL rule)", () => {
  it("picks the aspect ratio closest to the image", () => {
    expect(closestGrid(1344, 1344)).toEqual([3, 3]);
    expect(closestGrid(1240, 1754)).toEqual([2, 3]);
    expect(closestGrid(1920, 1080)).toEqual([4, 2]);
    expect(closestGrid(600, 1800)).toEqual([1, 3]);
  });
  it("prefers the smaller square grid for a small image, the larger one for a big image", () => {
    // all square grids tie at ratio 1: 1×1, 2×2, 3×3; a 448² image does not fill half of a 2 × 2 grid
    expect(closestGrid(448, 448)).toEqual([1, 1]);
    // 900²: 810,000 > 0.5 · 448² · 4 = 401,408 → 2 × 2 wins; 810,000 < 0.5 · 448² · 9 = 903,168 → 3 × 3 does not
    expect(closestGrid(900, 900)).toEqual([2, 2]);
    expect(closestGrid(1344, 1344)).toEqual([3, 3]);
  });
});

describe("readability rule of thumb", () => {
  it("one patch high is ok, half a patch is risky, below is lost", () => {
    expect(readability(16, 1, 14).status).toBe("ok");
    expect(readability(16, 0.5, 14).status).toBe("risky");
    expect(readability(16, 0.2, 14).status).toBe("lost");
    expect(readability(16, 0.25, 14).px).toBe(4);
  });
});

describe("prefill and KV cost", () => {
  it("KV per token matches the kv-cache page", () => {
    expect(kvBytesPerToken(llava.llm, 2)).toBe(kvPage({ ...llava.llm }, 2));
    expect(kvBytesPerToken(llava.llm, 2)).toBe(524288); // 512 KiB
    expect(kvBytesPerToken(qwen.llm, 2)).toBe(57344); // 56 KiB
    expect(kvBytesPerToken({ layers: 32, kvHeads: 8, headDim: 128, params: 0 }, 2)).toBe(131072);
  });
  it("FLOP formulas", () => {
    expect(llmLinearFlops(qwen.llm, 1000)).toBe(1.52e13);
    expect(llmAttnFlops(llava.llm, 1000)).toBe(2 * 32 * 1e6 * 4096);
    const v = vitFlops(llava.vit, 576);
    expect(v.linear).toBe(2 * 303.5e6 * 576);
    expect(v.attn).toBe(4 * 24 * 576 * 576 * 1024);
  });
  it("the page's worked example: Qwen2-VL-7B, one 1,344² photo + 200 text tokens is ~0.16 s", () => {
    // n = 2,306 + 200 = 2,506 tokens on the Qwen2-VL-7B shape, 400 TFLOP/s
    const r = requestCost({
      llm: qwen.llm, vit: qwen.vit, items: 1, visual: calcVisual("dynamic"), textTokens: 200, outputTokens: 0,
      kvBytes: 2, tflops: 400,
    });
    expect(r.prompt).toBe(2506);
    expect(r.linear / 1e12).toBeCloseTo(38.09, 1);
    expect(r.attn / 1e12).toBeCloseTo(1.26, 1);
    expect(r.vit / 1e12).toBeCloseTo(12.44 + 13.92, 1);
    expect(r.seconds).toBeCloseTo(0.164, 3);
  });
  it("ten LLaVA images: 5,760 image tokens, 2.81 GiB of KV", () => {
    const r = requestCost({
      llm: llava.llm, vit: llava.vit, items: 10, visual: calcVisual("resize"), textTokens: 0, outputTokens: 0,
      kvBytes: 2, tflops: 400,
    });
    expect(r.imageTokens).toBe(5760);
    expect(r.kv / 1024 ** 3).toBeCloseTo(2.8125, 4);
  });
  it("every calculator strategy has a positive token count", () => {
    for (const s of CALC_STRATEGIES) expect(calcVisual(s.id).tokens).toBeGreaterThan(0);
    expect(calcVisual("qformer").tokens).toBe(32);
    expect(calcVisual("capped").tokens).toBe(1227);
    expect(calcVisual("unknown").tokens).toBe(576);
  });
});

describe("video", () => {
  it("one minute at 2 fps with Qwen2-VL's temporal patch of 2: 60 groups × 256 = 15,360 tokens", () => {
    const v = videoItems(60, 2, 2);
    expect(v).toEqual({ frames: 120, groups: 60 });
    const q = VIDEO_STYLES.find((s) => s.id === "qwen")!;
    expect(v.groups * q.tokens).toBe(15360);
    const f = VIDEO_STYLES.find((s) => s.id === "frames")!;
    expect(videoItems(60, 2, 1).groups * f.tokens).toBe(69120);
    const p = VIDEO_STYLES.find((s) => s.id === "pooled")!;
    expect(32 * p.tokens).toBe(6272);
    expect(videoItems(5, 1, 2).groups).toBe(3);
  });
});
