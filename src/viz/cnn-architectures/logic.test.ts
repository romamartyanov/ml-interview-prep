import { describe, expect, it } from "vitest";
import {
  blockLayers, compound, cumulative, flopsMult, outLen, pathGradNorms, pathPmf, pathStats, quantileK, rfCompare, seWidth, shares,
  toyRun, toyRunMemo, type BlockCfg,
} from "./logic";

const cfg = (o: Partial<BlockCfg>): BlockCfg => ({ type: "basic", c: 64, h: 56, w: 56, stride: 1, t: 6, se: false, r: 16, bytes: 4, ...o });
const row = (b: ReturnType<typeof blockLayers>, id: string) => {
  const r = b.rows.find((x) => x.id === id);
  if (!r) throw new Error(`no row ${id}`);
  return r;
};

describe("block calculator: params and MACs by hand", () => {
  it("3×3 conv 64→64 at 56×56: 36,864 params, 115,605,504 MACs", () => {
    const b = blockLayers(cfg({ type: "plain" }));
    const c1 = row(b, "conv1");
    expect(c1.params).toBe(3 * 3 * 64 * 64); // 36,864
    expect(c1.params).toBe(36_864);
    expect(c1.macs).toBe(36_864 * 56 * 56); // 115,605,504
    expect(c1.macs).toBe(115_605_504);
    expect(c1.flops).toBe(2 * 115_605_504);
    expect(b.totals.params).toBe(73_728);
    expect(b.skip).toBe("none");
    // fp32 output map: 64 · 56 · 56 · 4 bytes
    expect(c1.outBytes).toBe(802_816);
  });

  it("bottleneck at 256 channels, 64 mid: 16,384 + 36,864 + 16,384 = 69,632 conv params", () => {
    const b = blockLayers(cfg({ type: "bottleneck", c: 256 }));
    expect(row(b, "reduce").params).toBe(16_384); // 1×1 256→64
    expect(row(b, "conv3").params).toBe(36_864); // 3×3 64→64
    expect(row(b, "expand4").params).toBe(16_384); // 1×1 64→256
    expect(b.totals.params).toBe(69_632);
    expect(b.inner).toBe(64);
    expect(b.skip).toBe("identity");
    // BN: 2·(64 + 64 + 256) learnable, and as many running stats
    expect(b.totals.normParams).toBe(768);
    expect(b.totals.bnBuffers).toBe(768);
    // MACs = params · 56 · 56 (stride 1)
    expect(b.totals.macs).toBe(69_632 * 3136);
  });

  it("basic block at 256 channels has 16.9× the conv params of the bottleneck", () => {
    const basic = blockLayers(cfg({ type: "basic", c: 256 }));
    expect(basic.totals.params).toBe(2 * 9 * 256 * 256); // 1,179,648
    expect(basic.totals.params / 69_632).toBeCloseTo(16.94, 2);
  });

  it("inverted residual, C = 24, t = 6: 3,456 + 1,296 + 3,456 = 8,208", () => {
    const b = blockLayers(cfg({ type: "inverted", c: 24, t: 6 }));
    expect(row(b, "expand").params).toBe(24 * 144); // 1×1 24→144 = 3,456
    expect(row(b, "dw").params).toBe(9 * 144); // depthwise 3×3: 9·C = 1,296
    expect(row(b, "dw").groups).toBe(144);
    expect(row(b, "proj").params).toBe(144 * 24); // 3,456
    expect(b.totals.params).toBe(8_208);
    expect(row(b, "dw").macs).toBe(1_296 * 3136); // 4,064,256
    expect(row(b, "proj").actAfter).toBe("none"); // linear bottleneck
    expect(row(b, "expand").actAfter).toBe("relu6");
    expect(b.skip).toBe("identity");
    // stride 2: no skip, depthwise output is 28×28
    const s2 = blockLayers(cfg({ type: "inverted", c: 24, t: 6, stride: 2 }));
    expect(s2.skip).toBe("none");
    expect(row(s2, "dw").hOut).toBe(28);
    expect(row(s2, "proj").macs).toBe(3_456 * 28 * 28);
    // t = 1 drops the expand layer (MobileNetV2's first block)
    expect(blockLayers(cfg({ type: "inverted", c: 24, t: 1 })).rows.some((r) => r.id === "expand")).toBe(false);
  });

  it("depthwise 3×3 at C channels has 9·C weights", () => {
    for (const c of [16, 32, 96]) {
      const b = blockLayers(cfg({ type: "inverted", c, t: 1 }));
      expect(row(b, "dw").weights).toBe(9 * c);
    }
  });

  it("ConvNeXt block: 7×7 dw + 1×1 C→4C + 1×1 4C→C, all with bias; LN + layer scale", () => {
    const C = 96;
    const b = blockLayers(cfg({ type: "convnext", c: C, stride: 2 }));
    expect(b.cfg.stride).toBe(1); // forced
    expect(row(b, "dw7").params).toBe(49 * C + C);
    expect(row(b, "pw1").params).toBe(C * 4 * C + 4 * C);
    expect(row(b, "pw2").params).toBe(4 * C * C + C);
    expect(b.totals.normParams).toBe(2 * C + C);
    expect(b.totals.bnBuffers).toBe(0);
    expect(b.skip).toBe("identity");
  });

  it("stride 2 basic block: output size halves, projection shortcut 1×1 stride 2", () => {
    const b = blockLayers(cfg({ type: "basic", c: 64, stride: 2 }));
    expect(outLen(56, 2)).toBe(28);
    expect(outLen(7, 2)).toBe(4);
    expect(b.hOut).toBe(28);
    expect(b.skip).toBe("projection");
    expect(row(b, "short").params).toBe(64 * 64);
    expect(row(b, "short").macs).toBe(64 * 64 * 28 * 28);
  });

  it("SE on a 256-channel bottleneck, r = 16: few MACs, more params, much more memory traffic", () => {
    const plain = blockLayers(cfg({ type: "bottleneck", c: 256 }));
    const se = blockLayers(cfg({ type: "bottleneck", c: 256, se: true, r: 16 }));
    expect(seWidth(256, 16)).toBe(16);
    // FC 256→16 + 16 bias, FC 16→256 + 256 bias
    expect(se.totals.params - plain.totals.params).toBe(256 * 16 + 16 + 16 * 256 + 256); // 8,464
    expect(se.totals.macs - plain.totals.macs).toBe(2 * 256 * 16); // 8,192 MACs
    expect((se.totals.macs - plain.totals.macs) / plain.totals.macs).toBeLessThan(1e-4);
    expect(se.totals.bytesMoved / plain.totals.bytesMoved).toBeGreaterThan(1.3);
  });

  it("depthwise has far lower arithmetic intensity than a dense 3×3", () => {
    const inv = blockLayers(cfg({ type: "inverted", c: 24, t: 6 }));
    const dense = blockLayers(cfg({ type: "plain", c: 64 }));
    const dw = row(inv, "dw");
    // intensity = 2·MACs / (weights + input + output bytes)
    expect(dw.intensity).toBeCloseTo((2 * dw.macs) / (dw.weightBytes + dw.inBytes + dw.outBytes), 12);
    expect(dw.intensity).toBeLessThan(3);
    expect(row(dense, "conv1").intensity).toBeGreaterThan(100);
    // fp16 halves the bytes, so intensity doubles
    const inv16 = blockLayers(cfg({ type: "inverted", c: 24, t: 6, bytes: 2 }));
    expect(row(inv16, "dw").intensity / dw.intensity).toBeCloseTo(2, 10);
  });

  it("peak memory counts the block input held for the skip", () => {
    const basic = blockLayers(cfg({ type: "basic", c: 64 }));
    const plain = blockLayers(cfg({ type: "plain", c: 64 }));
    const map = 64 * 56 * 56 * 4;
    expect(plain.totals.actPeak).toBe(2 * map); // input + output of one conv
    expect(basic.totals.actPeak).toBe(3 * map); // x is kept alive until the add
  });
});

describe("same receptive field, fewer weights", () => {
  it("two 3×3 = 18C² vs one 5×5 = 25C²; three 3×3 = 27C² vs one 7×7 = 49C²", () => {
    const [two, three] = rfCompare(64);
    expect(two.stacked).toBe(18 * 64 * 64);
    expect(two.single).toBe(25 * 64 * 64);
    expect(two.ratio).toBeCloseTo(0.72, 12);
    expect(three.stacked).toBe(27 * 64 * 64);
    expect(three.single).toBe(49 * 64 * 64);
  });
});

describe("compound scaling", () => {
  it("α·β²·γ² = 1.2·1.1²·1.15² ≈ 1.9203", () => {
    const c = compound(1);
    expect(c.base).toBeCloseTo(1.92027, 5);
    expect(c.flops).toBeCloseTo(1.92027, 5);
  });
  it("φ = 3: d, w, r and FLOPs; single-dimension equivalents", () => {
    const c = compound(3);
    expect(c.d).toBeCloseTo(1.728, 10);
    expect(c.w).toBeCloseTo(1.331, 10);
    expect(c.r).toBeCloseTo(1.520875, 10);
    expect(c.flops).toBeCloseTo(1.92027 ** 3, 3);
    expect(flopsMult(c.depthOnly, 1, 1)).toBeCloseTo(c.flops, 10);
    expect(flopsMult(1, c.widthOnly, 1)).toBeCloseTo(c.flops, 10);
    expect(flopsMult(1, 1, c.resOnly)).toBeCloseTo(c.flops, 10);
    expect(compound(0).flops).toBe(1);
  });
});

describe("toy gradient flow (seeded)", () => {
  const L = 50, s = 1 / Math.sqrt(L);
  it("plain stack with a mis-scaled init vanishes or explodes; residual stays bounded", () => {
    const vanish = toyRun({ depth: L, initScale: 0.85, act: "relu", residual: false, resScale: s });
    const explode = toyRun({ depth: L, initScale: 1.15, act: "relu", residual: false, resScale: s });
    expect(vanish.ratio).toBeLessThan(1e-2);
    expect(explode.ratio).toBeGreaterThan(1e2);
    for (const g of [0.85, 1, 1.15]) {
      const res = toyRun({ depth: L, initScale: g, act: "relu", residual: true, resScale: s });
      expect(res.ratio).toBeGreaterThan(1 / 3);
      expect(res.ratio).toBeLessThan(3);
    }
  });
  it("residual with s = 1 and no normalisation explodes (variance ×(1 + g²) per block)", () => {
    const r = toyRun({ depth: L, initScale: 1, act: "relu", residual: true, resScale: 1 });
    expect(r.ratio).toBeGreaterThan(1e5);
    expect(r.predictedGain).toBeCloseTo(Math.SQRT2, 12);
  });
  it("is deterministic and the memo returns the same numbers", () => {
    const c = { depth: 30, initScale: 0.9, act: "linear" as const, residual: false, resScale: 1 };
    expect(toyRun(c).gradRms).toEqual(toyRun(c).gradRms);
    expect(toyRunMemo(c).ratio).toBe(toyRun(c).ratio);
    expect(toyRun(c).gradRms[30]).toBeCloseTo(toyRun({ ...c, depth: 40 }).gradRms[40], 12); // same fixed output gradient
  });
  it("path split sums back to the real input gradient", () => {
    const c = { depth: 12, initScale: 1, act: "relu" as const, residual: true, resScale: 0.5 };
    const norms = pathGradNorms(c);
    expect(norms).toHaveLength(13);
    // norm of the sum ≤ sum of norms, and the length-0 path is the untouched output gradient
    const real = toyRun(c).gradRms[0] * Math.sqrt(64);
    expect(real).toBeLessThanOrEqual(norms.reduce((a, b) => a + b, 0) + 1e-9);
    expect(norms[0]).toBeCloseTo(toyRun(c).gradRms[12] * 8, 9);
  });
  it("with s = 1/√L most of the gradient comes from short paths", () => {
    const sh = shares(pathGradNorms({ depth: L, initScale: 1, act: "relu", residual: true, resScale: s }));
    expect(quantileK(sh, 0.9)).toBeLessThan(10);
    expect(sh.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });
});

describe("path-length distribution", () => {
  it("Binomial(n, ½) pmf sums to 1 and is symmetric", () => {
    for (const n of [1, 5, 50, 100]) {
      const p = pathPmf(n);
      expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
      expect(p[0]).toBeCloseTo(2 ** -n, 12);
      expect(p[1]).toBeCloseTo(p[n - 1], 12);
    }
    const p4 = pathPmf(4);
    [1, 4, 6, 4, 1].forEach((c, k) => expect(p4[k]).toBeCloseTo(c / 16, 12));
    expect(cumulative(p4)[1]).toBeCloseTo(5 / 16, 12);
  });
  it("concentrates around n/2", () => {
    const st = pathStats(50);
    expect(st.mean).toBe(25);
    expect(st.std).toBeCloseTo(Math.sqrt(50) / 2, 12);
    expect(st.inBand).toBeGreaterThan(0.6);
    expect(st.log10Count).toBeCloseTo(15.05, 2);
  });
});
