import { describe, expect, it } from "vitest";
import {
  convPatchEmbed, convToLinear, cosine, patchVector, patchify, project, randomMatrix, renderScene, sceneColor,
  similarityTo, sincos1d, sincos2d, sincosRaster, tokenCount, unpatchify, vitMacs,
} from "./logic";

const close = (a: number, b: number, eps = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(eps);

describe("token counts", () => {
  it("ViT-B/16 at 224: 14 × 14 = 196 patches, 197 with [CLS], 197² attention entries", () => {
    const c = tokenCount(224, 16);
    expect([c.perSide, c.patches, c.total, c.remainder, c.divisible]).toEqual([14, 196, 197, 0, true]);
    expect(c.attention).toBe(38809);
    expect(tokenCount(224, 16, false).total).toBe(196);
  });
  it("other common sizes", () => {
    expect(tokenCount(384, 16).patches).toBe(576); // 24²
    expect(tokenCount(224, 14).patches).toBe(256); // 16², DINOv2 / CLIP-L/14 patch size
    expect(tokenCount(336, 14).patches).toBe(576); // 24²
    expect(tokenCount(224, 32).patches).toBe(49); // 7²
    expect(tokenCount(224, 8).patches).toBe(784); // 28²
  });
  it("reports the remainder when the size is not divisible (384 / 14 = 27 rem 6)", () => {
    const c = tokenCount(384, 14);
    expect([c.perSide, c.remainder, c.divisible]).toEqual([27, 6, false]);
  });
  it("doubling the side gives 4× tokens and 16× attention entries", () => {
    const a = tokenCount(224, 16, false), b = tokenCount(448, 16, false);
    expect(b.patches / a.patches).toBe(4);
    expect(b.attention / a.attention).toBe(16);
  });
  it("ViT-B/16 cost: ≈ 17.5 G multiply-adds at 224, attention ≈ 4%; about half at 1024", () => {
    const m = vitMacs(197, 768, 12);
    close(m.linear, 12 * 12 * 197 * 768 * 768, 1);
    close(m.attention, 12 * 2 * 197 * 197 * 768, 1);
    expect(m.total / 1e9).toBeGreaterThan(17.3);
    expect(m.total / 1e9).toBeLessThan(17.6);
    expect(m.attnShare).toBeGreaterThan(0.035);
    expect(m.attnShare).toBeLessThan(0.045);
    const big = vitMacs(4097, 768, 12);
    expect(big.attnShare).toBeGreaterThan(0.45);
    expect(big.attnShare).toBeLessThan(0.5);
  });
});

describe("scene and patchify", () => {
  it("draws the expected objects", () => {
    expect(sceneColor(0.79, 0.19)).toEqual([0.98, 0.8, 0.28]); // sun centre
    expect(sceneColor(0.3, 0.72)).toEqual([0.45, 0.29, 0.18]); // door
    expect(sceneColor(0.05, 0.95)).toEqual([0.47, 0.73, 0.36]); // grass
  });
  it("renders (H, W, 3) with values in [0, 1]", () => {
    const img = renderScene(32);
    expect(img.length).toBe(32 * 32 * 3);
    expect(Math.min(...img)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...img)).toBeLessThanOrEqual(1);
  });
  it("flattens a patch in (p, p, c) order", () => {
    // 4 × 4 image, 1 channel would hide the channel order, so use 3 channels with value = pixel id * 10 + channel
    const h = 4, w = 4, c = 3, p = 2;
    const img = new Float32Array(h * w * c).map((_, k) => Math.floor(k / c) * 10 + (k % c));
    // patch (row 1, col 0) covers pixels (2,0) (2,1) (3,0) (3,1) = ids 8, 9, 12, 13
    expect(Array.from(patchVector(img, w, c, p, 1, 0))).toEqual([80, 81, 82, 90, 91, 92, 120, 121, 122, 130, 131, 132]);
  });
  it("patchify gives N = (h/p)(w/p) patches in raster order, and unpatchify inverts it", () => {
    const h = 6, w = 8, c = 3, p = 2;
    const img = new Float32Array(h * w * c).map((_, k) => k);
    const ps = patchify(img, h, w, c, p);
    expect(ps.length).toBe(12);
    expect(ps[0].length).toBe(12);
    expect(ps[1][0]).toBe(img[(0 * w + 2) * c]); // second patch starts at x = 2 on row 0
    expect(ps[4][0]).toBe(img[(2 * w + 0) * c]); // fifth patch starts the second patch row (y = 2)
    expect(Array.from(unpatchify(ps, h, w, c, p))).toEqual(Array.from(img));
  });
  it("refuses sizes not divisible by p", () => {
    expect(() => patchify(new Float32Array(5 * 4 * 3), 5, 4, 3, 2)).toThrow();
  });
});

describe("linear projection = strided convolution", () => {
  it("matches a conv with kernel = stride = p when the weights are reshaped", () => {
    const h = 6, w = 4, c = 3, p = 2, d = 5;
    const img = renderScene(6).slice(0, h * w * c).map((v, k) => v + (k % 7) * 0.01); // any numbers
    const weight = randomMatrix(d, c * p * p, 0.3, 7); // (D, C, p, p) flat
    const bias = Float32Array.from([0.1, -0.2, 0, 0.3, 0.05]);
    const conv = convPatchEmbed(img, h, w, c, p, weight, bias);
    const W = convToLinear(weight, d, c, p);
    patchify(img, h, w, c, p).forEach((x, n) => {
      const z = project(x, W, bias);
      z.forEach((v, o) => close(v, conv[n * d + o], 1e-5));
    });
  });
  it("project computes x·W + b on a hand example", () => {
    const z = project(Float32Array.from([1, 2]), Float32Array.from([1, 0, -1, 0.5, 1, 2]), Float32Array.from([0, 1, 0]));
    expect(Array.from(z)).toEqual([2, 3, 3]); // [1+1, 0+2+1, -1+4]
  });
});

describe("sin-cos position embeddings", () => {
  it("has shape (gh·gw, dim) and refuses dim not divisible by 4", () => {
    const e = sincos2d(14, 14, 768);
    expect(e.length).toBe(196);
    expect(e[0].length).toBe(768);
    expect(() => sincos2d(2, 2, 6)).toThrow();
    expect(sincosRaster(3, 4, 8).length).toBe(12);
  });
  it("matches a hand-computed 1 × 2 grid with dim 4 (one frequency, ω = 1)", () => {
    const [a, b] = sincos2d(1, 2, 4);
    expect(Array.from(a)).toEqual([0, 1, 0, 1]); // row 0: sin 0, cos 0; col 0: sin 0, cos 0
    close(b[2], Math.sin(1)); close(b[3], Math.cos(1));
    close(cosine(a, b), (1 + Math.cos(1)) / 2);
    // 1D, dim 4: ω = [1, 1/100]; layout [sin ω0·x, sin ω1·x, cos ω0·x, cos ω1·x]
    expect(Array.from(sincos1d([0], 4)[0])).toEqual([0, 0, 1, 1]);
    const one = sincos1d([1], 4)[0];
    close(one[0], Math.sin(1)); close(one[1], Math.sin(0.01)); close(one[2], Math.cos(1)); close(one[3], Math.cos(0.01));
  });
  it("every embedding has norm √(dim/2)", () => {
    for (const e of sincos2d(7, 7, 64)) close(Math.hypot(...e), Math.sqrt(32), 1e-9);
  });
  it("similarity is 1 at the patch itself and lower everywhere else", () => {
    const e = sincos2d(14, 14, 256);
    for (const idx of [0, 50, 105, 195]) {
      const s = similarityTo(e, idx);
      close(s[idx], 1);
      s.forEach((v, j) => { if (j !== idx) expect(v).toBeLessThan(1 - 1e-6); });
    }
  });
  it("2D: neighbours are more similar than far patches; right and below neighbours are equal", () => {
    const g = 14, e = sincos2d(g, g, 768);
    const at = (r: number, q: number) => r * g + q;
    const s = similarityTo(e, at(7, 7));
    close(s[at(7, 8)], s[at(8, 7)], 1e-12);
    expect(s[at(7, 8)]).toBeGreaterThan(s[at(7, 10)]);
    expect(s[at(7, 10)]).toBeGreaterThan(s[at(0, 0)]);
  });
  it("1D over the raster index: the patch below looks far away", () => {
    const g = 14, e = sincosRaster(g, g, 768);
    const s = similarityTo(e, 7 * g + 7);
    expect(s[7 * g + 8]).toBeGreaterThan(s[8 * g + 7] + 0.1);
  });
});
