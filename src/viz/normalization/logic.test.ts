import { describe, expect, it } from "vitest";
import {
  DIMS, GROUPS, NORMS, batchStats, defaultGroup, evalOut, groupKeys, groupOf, groupStats, leftover, simulate, trainOut, updateRunning, windowStats,
  type Layout, type Norm,
} from "./logic";

const close = (a: number, b: number, eps = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(eps);

/** Count the cells of each statistics group by brute force. */
function sizes(norm: Norm, layout: Layout) {
  const m = new Map<number, number>();
  for (let n = 0; n < DIMS.N; n++) for (let c = 0; c < DIMS.C; c++) for (let s = 0; s < DIMS.S; s++) {
    const k = groupOf(norm, layout, n, c, s);
    m.set(k, (m.get(k) ?? 0) + 1);
  }
  return m;
}

describe("which cells share one mean and variance", () => {
  it("every norm splits the N·C·S cells into equal groups, matching groupStats", () => {
    for (const layout of ["cnn", "seq"] as const) for (const norm of NORMS) {
      const m = sizes(norm, layout);
      const st = groupStats(norm, layout);
      expect(m.size).toBe(st.count);
      for (const v of m.values()) expect(v).toBe(st.size);
      expect(st.count * st.size).toBe(DIMS.N * DIMS.C * DIMS.S);
      expect(groupKeys(norm, layout)).toHaveLength(st.count);
    }
  });
  it("BatchNorm: one group per channel, over the batch and the positions", () => {
    expect(groupStats("batch", "cnn")).toEqual({ count: 6, size: 4 * 5 });
    expect(groupOf("batch", "cnn", 0, 2, 0)).toBe(groupOf("batch", "cnn", 3, 2, 4));
    expect(groupOf("batch", "cnn", 0, 2, 0)).not.toBe(groupOf("batch", "cnn", 0, 3, 0));
  });
  it("LayerNorm: per sample in a CNN, per token in a transformer", () => {
    expect(groupStats("layer", "cnn")).toEqual({ count: 4, size: 6 * 5 });
    expect(groupStats("layer", "seq")).toEqual({ count: 4 * 5, size: 6 });
    expect(groupOf("layer", "seq", 1, 0, 2)).toBe(groupOf("layer", "seq", 1, 5, 2)); // same token, any feature
    expect(groupOf("layer", "seq", 1, 0, 2)).not.toBe(groupOf("layer", "seq", 1, 0, 3)); // next token
    expect(groupOf("layer", "seq", 1, 0, 2)).not.toBe(groupOf("layer", "seq", 2, 0, 2)); // other sample
  });
  it("RMSNorm uses the same cells as LayerNorm", () => {
    for (const layout of ["cnn", "seq"] as const) expect(groupStats("rms", layout)).toEqual(groupStats("layer", layout));
  });
  it("InstanceNorm is GroupNorm with one channel per group; LayerNorm (cnn) is GroupNorm with one group", () => {
    expect(groupStats("instance", "cnn")).toEqual(groupStats("group", "cnn", DIMS, DIMS.C));
    expect(groupStats("layer", "cnn")).toEqual(groupStats("group", "cnn", DIMS, 1));
    expect(groupStats("group", "cnn")).toEqual({ count: 4 * GROUPS, size: 2 * 5 });
  });
  it("the default group touches a visible face (front n = 0, top s = 0 or right c = C − 1)", () => {
    for (const layout of ["cnn", "seq"] as const) for (const norm of NORMS) {
      const g = defaultGroup(norm, layout);
      let visible = false;
      for (let n = 0; n < DIMS.N; n++) for (let c = 0; c < DIMS.C; c++) for (let s = 0; s < DIMS.S; s++)
        if (groupOf(norm, layout, n, c, s) === g && (n === 0 || s === 0 || c === DIMS.C - 1)) visible = true;
      expect(visible).toBe(true);
    }
  });
});

describe("BatchNorm statistics", () => {
  it("batch [1, 3]: mean 2, biased variance 1, unbiased variance 2", () => {
    expect(batchStats([1, 3])).toEqual({ mean: 2, varBiased: 1, varUnbiased: 2 });
    expect(batchStats([5]).varUnbiased).toBeNaN();
  });
  it("running update follows PyTorch: (1 − m) · running + m · batch", () => {
    close(updateRunning(0, 2, 0.1), 0.2);
    close(updateRunning(1, 2, 0.1), 1.1); // running var 1, unbiased batch var 2
    // a constant batch mean b, starting from 0: after k steps running = b · (1 − (1 − m)^k)
    let r = 0;
    for (let k = 0; k < 10; k++) r = updateRunning(r, 3, 0.1);
    close(r, 3 * (1 - 0.9 ** 10));
    close(leftover(0.1, 10), 0.9 ** 10);
    close(leftover(0.01, 100), 0.366032341, 1e-8);
  });
  it("train and eval outputs match hand values", () => {
    const s = { bMean: 2, bVar: 1, rMean: 0, rVar: 1 };
    close(trainOut(3, s, 0), 1);
    close(evalOut(3, s, 0), 3);
    close(evalOut(5, { rMean: 3, rVar: 4 }, 0), 1); // (5 − 3) / 2
  });
  it("is deterministic and converges for a large batch", () => {
    const a = simulate({ batch: 128, momentum: 0.1, steps: 200, mu: 3, sigma: 2 });
    const b = simulate({ batch: 128, momentum: 0.1, steps: 200, mu: 3, sigma: 2 });
    expect(a).toEqual(b);
    expect(a).toHaveLength(200);
    const last = a.at(-1)!;
    expect(Math.abs(last.rMean - 3)).toBeLessThan(0.15);
    expect(Math.abs(last.rVar - 4) / 4).toBeLessThan(0.1);
    // eval output for x = μ + σ is close to the ideal 1
    expect(Math.abs(evalOut(5, last) - 1)).toBeLessThan(0.08);
  });
  it("with batch 2 the biased variance is half the true variance on average: E = (B − 1)/B · σ²", () => {
    const sim = simulate({ batch: 2, momentum: 0.1, steps: 20000, mu: 3, sigma: 2 });
    const avg = sim.reduce((a, s) => a + s.bVar, 0) / sim.length;
    expect(Math.abs(avg - 2) / 2).toBeLessThan(0.05);
  });
  it("small batches make train-mode output jumpy; large batches make it agree with eval mode", () => {
    const small = simulate({ batch: 4, momentum: 0.1, steps: 200, mu: 3, sigma: 2 });
    const large = simulate({ batch: 128, momentum: 0.1, steps: 200, mu: 3, sigma: 2 });
    const ws = windowStats(small, 200, 5), wl = windowStats(large, 200, 5);
    expect(ws.trainStd).toBeGreaterThan(4 * wl.trainStd);
    expect(ws.gap).toBeGreaterThan(4 * wl.gap);
    expect(wl.gap).toBeLessThan(0.1);
  });
  it("a small momentum leaves the running mean far from the truth early on", () => {
    const sim = simulate({ batch: 128, momentum: 0.01, steps: 100, mu: 3, sigma: 2 });
    // expected: 3 · (1 − 0.99^100) ≈ 1.90
    expect(Math.abs(sim.at(-1)!.rMean - 3 * (1 - 0.99 ** 100))).toBeLessThan(0.1);
  });
});
