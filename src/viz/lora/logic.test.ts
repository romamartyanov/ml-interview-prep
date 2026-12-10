import { describe, expect, it } from "vitest";
import {
  ADAM_BYTES, errorCurve, fmtBytes, fmtCount, fmtPct, frob, fullParams, LLAMA2_7B, loraParams, modelLora,
  noiseLike, rankApprox, sub, svd, syntheticUpdate, trainMemory,
} from "./logic";

describe("LoRA parameter counts", () => {
  it("one 4096 × 4096 projection, r = 8: 65,536 trainable vs 16.8M (0.39%)", () => {
    expect(fullParams(4096, 4096)).toBe(16_777_216);
    expect(loraParams(4096, 4096, 8)).toBe(65_536); // 8 × (4096 + 4096)
    expect(loraParams(4096, 4096, 8) / fullParams(4096, 4096)).toBeCloseTo(0.00390625, 10); // = 2r / d
  });
  it("MLP up projection 11008 × 4096, r = 16: 16 × 15,104 = 241,664", () => {
    expect(loraParams(11008, 4096, 16)).toBe(241_664);
  });
  it("Llama-2-7B shape, q and v, r = 8: 4,194,304 trainable (≈ 0.062%), as PEFT prints", () => {
    const p = modelLora(LLAMA2_7B, "qv", 8);
    expect(p.perLayer).toBe(131_072); // 2 modules × 65,536
    expect(p.trainable).toBe(4_194_304); // × 32 layers
    expect(p.share * 100).toBeCloseTo(0.0622, 3);
  });
  it("Llama-2-7B shape, all linear layers, r = 16: 39,976,960 trainable (≈ 0.59%)", () => {
    const p = modelLora(LLAMA2_7B, "all", 16);
    // attention: 4 × 16 × 8192 = 524,288; MLP: 3 × 16 × 15,104 = 724,992; per layer 1,249,280
    expect(p.perLayer).toBe(1_249_280);
    expect(p.trainable).toBe(39_976_960);
    expect(p.share * 100).toBeCloseTo(0.593, 2);
    expect(p.modules).toBe(7);
  });
  it("all attention projections, r = 8 is twice q+v", () => {
    expect(modelLora(LLAMA2_7B, "attn", 8).trainable).toBe(2 * 4_194_304);
  });
  it("Adam state: 8 bytes per trainable parameter", () => {
    const p = modelLora(LLAMA2_7B, "qv", 8);
    expect(p.adamFull).toBe(ADAM_BYTES * 6_738_415_616); // ≈ 53.9 GB
    expect(p.adamLora).toBe(33_554_432); // ≈ 33.6 MB
    expect(p.adapterBytes).toBe(8_388_608); // bf16 adapter file ≈ 8.4 MB
  });
  it("training memory before activations: 7B full ≈ 112 GB, LoRA ≈ 14.6 GB", () => {
    const m = trainMemory(7e9, 40e6);
    expect(m.full).toBe(112e9);
    expect(m.lora).toBe(14e9 + 640e6);
  });
});

describe("formatting", () => {
  it("bytes, percents, counts", () => {
    expect(fmtBytes(112e9)).toBe("112 GB");
    expect(fmtBytes(33_554_432)).toBe("33.6 MB");
    expect(fmtBytes(512)).toBe("512 B");
    expect(fmtPct(0.000622)).toBe("0.062%");
    expect(fmtPct(0.00593)).toBe("0.59%");
    expect(fmtPct(0.0039)).toBe("0.39%");
    expect(fmtPct(0.125)).toBe("13%");
    expect(fmtCount(4_194_304)).toBe("4.19M");
    expect(fmtCount(65_536)).toBe("65.5k");
    expect(fmtCount(6_738_415_616)).toBe("6.74B");
  });
});

describe("SVD and low-rank approximation", () => {
  it("diagonal matrix: singular values are the absolute diagonal, sorted", () => {
    const d = svd([[1, 0, 0], [0, -5, 0], [0, 0, 3]]);
    expect(d.S.map((x) => +x.toFixed(10))).toEqual([5, 3, 1]);
  });
  it("hand-computed 2 × 2: [[3, 0], [4, 5]] has singular values √45 and √5", () => {
    // MᵀM = [[25, 20], [20, 25]] → eigenvalues 45 and 5
    const d = svd([[3, 0], [4, 5]]);
    expect(d.S[0]).toBeCloseTo(Math.sqrt(45), 10);
    expect(d.S[1]).toBeCloseTo(Math.sqrt(5), 10);
  });
  it("U · S · Vᵀ rebuilds the matrix, and U, V have orthonormal columns", () => {
    const M = syntheticUpdate(12, [4, 2, 1], 0.05);
    const d = svd(M);
    expect(frob(sub(rankApprox(d, 12), M))).toBeLessThan(1e-9);
    for (const Q of [d.U, d.V]) {
      for (let a = 0; a < 12; a++) for (let b = 0; b < 12; b++) {
        const dot = Q.reduce((s, row) => s + row[a] * row[b], 0);
        expect(dot).toBeCloseTo(a === b ? 1 : 0, 9);
      }
    }
  });
  it("a rank-1 matrix u·vᵀ is captured exactly by rank 1", () => {
    const u = [1, 2, 3], v = [4, -1, 2];
    const M = u.map((x) => v.map((y) => x * y));
    const d = svd(M);
    expect(d.S[1]).toBeLessThan(1e-9);
    expect(frob(sub(rankApprox(d, 1), M))).toBeLessThan(1e-9);
    expect(d.S[0]).toBeCloseTo(Math.hypot(...u) * Math.hypot(...v), 9);
  });
  it("the error curve from singular values matches the real reconstruction error", () => {
    const M = syntheticUpdate(16, [5, 3, 2, 1], 0.05);
    const d = svd(M);
    const curve = errorCurve(d.S);
    expect(curve[0]).toBeCloseTo(1, 12);
    expect(curve[16]).toBeCloseTo(0, 6);
    for (const r of [1, 3, 4, 8]) {
      const real = frob(sub(M, rankApprox(d, r))) / frob(M);
      expect(curve[r]).toBeCloseTo(real, 9);
    }
    for (let r = 1; r < curve.length; r++) expect(curve[r]).toBeLessThanOrEqual(curve[r - 1] + 1e-12);
  });
  it("approximately low-rank update: rank 4 leaves little error; pure noise of the same size does not compress", () => {
    const M = syntheticUpdate(24, [6, 4, 2.5, 1.5], 0.02);
    const N = noiseLike(M);
    expect(frob(N)).toBeCloseTo(frob(M), 9);
    const eM = errorCurve(svd(M).S), eN = errorCurve(svd(N).S);
    expect(eM[4]).toBeLessThan(0.1);
    expect(eN[4]).toBeGreaterThan(0.6);
  });
  it("is deterministic for a seed", () => {
    expect(syntheticUpdate(5, [1], 0.1, 3)).toEqual(syntheticUpdate(5, [1], 0.1, 3));
  });
});
