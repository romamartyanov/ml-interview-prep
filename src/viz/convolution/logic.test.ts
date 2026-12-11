import { describe, expect, it } from "vitest";
import {
  KERNELS, blob, conv, convMacs, convParams, countPositions, lengths, outSize, pad, rfStart, rfTable, taps, trace, unusedCells,
  type Layer,
} from "./logic";

describe("output size", () => {
  it("matches the worked examples on the page", () => {
    expect(outSize(7, 3, 1, 0, 1)).toBe(5);     // (7 − 2 − 1) / 1 + 1
    expect(outSize(7, 3, 2, 1, 1)).toBe(4);     // (7 + 2 − 2 − 1) / 2 + 1 = 3 + 1
    expect(outSize(7, 3, 3, 0, 1)).toBe(2);     // floor(4 / 3) + 1
    expect(outSize(7, 3, 1, 0, 2)).toBe(3);     // dilation 2: the kernel spans 5 cells
    expect(outSize(224, 7, 2, 3, 1)).toBe(112); // ResNet stem: floor(223 / 2) + 1
    expect(outSize(112, 3, 2, 1, 1)).toBe(56);  // its max-pool
    expect(outSize(56, 3, 1, 1, 1)).toBe(56);   // "same" padding keeps the size
  });
  it("equals counting window positions one by one", () => {
    for (let n = 1; n <= 12; n++)
      for (const k of [1, 2, 3, 5])
        for (const s of [1, 2, 3])
          for (const p of [0, 1, 2])
            for (const d of [1, 2, 3]) expect(outSize(n, k, s, p, d), `n${n} k${k} s${s} p${p} d${d}`).toBe(countPositions(n, k, s, p, d));
  });
  it("reports the cells the floor throws away", () => {
    expect(unusedCells({ n: 7, k: 3, s: 3, p: 0, d: 1 })).toBe(1); // windows start at 0 and 3, column 6 is never read
    expect(unusedCells({ n: 7, k: 3, s: 2, p: 1, d: 1 })).toBe(0);
    expect(unusedCells({ n: 224, k: 7, s: 2, p: 3, d: 1 })).toBe(1);
  });
});

describe("sliding window", () => {
  it("reads k·k cells spaced by the dilation", () => {
    const t = taps(1, 2, 3, 2, 2);
    expect(t).toHaveLength(9);
    expect(t[0]).toEqual({ i: 2, j: 4, ki: 0, kj: 0 });
    expect(t[8]).toEqual({ i: 6, j: 8, ki: 2, kj: 2 });
  });
  it("pads with zeros on every side", () => {
    expect(pad([[1, 2], [3, 4]], 1)).toEqual([[0, 0, 0, 0], [0, 1, 2, 0], [0, 3, 4, 0], [0, 0, 0, 0]]);
  });
  it("computes cross-correlation by hand on a 4×4 example", () => {
    const x = [[1, 2, 0, 1], [0, 1, 3, 1], [2, 0, 1, 0], [1, 1, 0, 2]];
    const w = [[1, 0], [0, -1]];
    // top-left: 1·1 + 2·0 + 0·0 + 1·(−1) = 0
    expect(conv(x, w, 1, 0, 1)).toEqual([[0, -1, -1], [0, 0, 3], [1, 0, -1]]);
    expect(conv(x, w, 2, 0, 1)).toEqual([[0, -1], [1, -1]]);
  });
  it("box kernel sums the window; edge kernel is 0 on a flat image", () => {
    const flat = Array.from({ length: 5 }, () => Array(5).fill(2));
    expect(conv(flat, KERNELS.blur, 1, 0, 1)).toEqual(Array.from({ length: 3 }, () => [18, 18, 18]));
    expect(conv(flat, KERNELS.edge, 1, 0, 1).flat().every((v) => v === 0)).toBe(true);
    expect(conv(flat, KERNELS.blur, 1, 1, 1)[0][0]).toBe(8); // corner window sees 4 real cells and 5 zeros
  });
  it("the blob is symmetric with its peak in the middle", () => {
    const b = blob(7);
    expect(b[3][3]).toBe(3);
    expect(b[0][0]).toBe(0);
    expect(b.map((row) => row.slice().reverse())).toEqual(b);
  });
});

describe("parameters and cost", () => {
  it("matches the numbers on the page", () => {
    expect(convParams(3, 64, 128)).toBe(73_856);
    expect(convParams(7, 3, 64, false)).toBe(9_408);
    expect(convMacs(56, 56, 3, 64, 128)).toBe(231_211_008);
    expect(convMacs(112, 112, 7, 3, 64)).toBe(118_013_952);
  });
  it("depthwise separable costs about 1/C_out + 1/k² of a standard conv", () => {
    const k = 3, c = 128;
    const standard = convParams(k, c, c, false);
    const separable = k * k * c + c * c;
    expect([standard, separable]).toEqual([147_456, 17_536]);
    expect(separable / standard).toBeCloseTo(1 / c + 1 / (k * k), 12);
  });
});

describe("receptive field", () => {
  it("formula: two 3×3 see 5, three see 7, ResNet stem sees 11", () => {
    const c3: Layer = { k: 3, s: 1, d: 1 };
    expect(rfTable([c3, c3]).map((x) => x.r)).toEqual([1, 3, 5]);
    expect(rfTable([c3, c3, c3])[3].r).toBe(7);
    expect(rfTable([{ k: 7, s: 2, d: 1 }, { k: 3, s: 2, d: 1 }])).toEqual([{ r: 1, j: 1 }, { r: 7, j: 2 }, { r: 11, j: 4 }]);
    expect(rfTable([{ k: 3, s: 1, d: 1 }, { k: 3, s: 1, d: 2 }, { k: 3, s: 1, d: 4 }])[3].r).toBe(15);
  });

  it("formula equals the span of the brute-force trace, for random stacks", () => {
    let seed = 7;
    const rnd = (m: number) => { seed = (seed * 1103515245 + 12345) % 2 ** 31; return seed % m; };
    for (let trial = 0; trial < 300; trial++) {
      const n = 1 + rnd(5);
      const layers: Layer[] = Array.from({ length: n }, () => ({ k: [1, 2, 3, 5][rnd(4)], s: 1 + rnd(3), d: 1 + rnd(3) }));
      const { r: rr, j: jj } = rfTable(layers)[n];
      const n0 = 4 * (rr + jj) + 10; // wide enough that the centre field is never clipped
      const top = lengths(n0, layers)[n];
      expect(top).toBeGreaterThan(0);
      const pos = Math.floor(top / 2);
      const sets = trace(n0, layers, n, pos);
      const input = [...sets[0]];
      const lo = Math.min(...input), hi = Math.max(...input);
      const r = rfTable(layers)[n].r;
      expect(hi - lo + 1, JSON.stringify(layers)).toBe(r);
      expect(lo, JSON.stringify(layers)).toBe(rfStart(layers, n, pos));
    }
  });

  it("dilation leaves holes: span 5 but only 3 cells used", () => {
    const layers = [{ k: 3, s: 1, d: 2 }];
    const sets = trace(10, layers, 1, 5);
    expect([...sets[0]].sort((a, b) => a - b)).toEqual([3, 5, 7]);
    expect(rfTable(layers)[1].r).toBe(5);
  });

  it("stride before a bigger kernel also leaves holes", () => {
    const layers = [{ k: 1, s: 2, d: 1 }, { k: 3, s: 1, d: 1 }];
    expect(rfTable(layers)[2].r).toBe(5);
    expect([...trace(20, layers, 2, 4)[0]].sort((a, b) => a - b)).toEqual([6, 8, 10]);
  });

  it("near the border the trace is clipped and the start goes negative", () => {
    const layers = [{ k: 3, s: 1, d: 1 }, { k: 3, s: 1, d: 1 }];
    expect(rfStart(layers, 2, 0)).toBe(-2);
    expect([...trace(8, layers, 2, 0)[0]].sort()).toEqual([0, 1, 2]);
  });
});
