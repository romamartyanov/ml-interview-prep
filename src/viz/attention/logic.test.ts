import { describe, expect, it } from "vitest";
import {
  attentionCost, attentionTrace, causalMask, matmul, scalingExperiment, softmax, toyModel, transpose,
} from "./logic";

const close = (a: number, b: number, eps = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(eps);

describe("softmax", () => {
  it("sums to 1 and is stable for large logits", () => {
    const p = softmax([1000, 1001, 1002]);
    close(p.reduce((a, b) => a + b, 0), 1);
    expect(p.every(Number.isFinite)).toBe(true);
    close(p[2] / p[1], Math.E, 1e-9);
  });
  it("gives zero weight to -Infinity and zeros for a fully masked row", () => {
    expect(softmax([0, -Infinity])).toEqual([1, 0]);
    expect(softmax([-Infinity, -Infinity])).toEqual([0, 0]);
  });
});

describe("attention trace", () => {
  const tokens = ["the", "cat", "sat", "on", "the", "mat"];
  const { X, w } = toyModel(tokens, 8);

  it("matches a direct computation of softmax(QKᵀ/√d)V", () => {
    const t = attentionTrace(X, w, { causal: false, scaled: true, head: 0, heads: 1 });
    const Q = matmul(X, w.Wq), K = matmul(X, w.Wk), V = matmul(X, w.Wv);
    const A = matmul(Q, transpose(K)).map((r) => softmax(r.map((x) => x / Math.sqrt(8))));
    const O = matmul(A, V);
    O.forEach((row, i) => row.forEach((x, j) => close(t.O[i][j], x)));
  });

  it("rows of A sum to 1 and causal mask zeroes the future", () => {
    const t = attentionTrace(X, w, { causal: true, scaled: true, head: 1, heads: 2 });
    expect(t.dk).toBe(4);
    t.A.forEach((row, i) => {
      close(row.reduce((a, b) => a + b, 0), 1);
      row.forEach((p, j) => { if (j > i) expect(p).toBe(0); });
    });
    close(t.A[0][0], 1); // first token can only see itself
  });

  it("causalMask only touches j > i", () => {
    expect(causalMask([[1, 2], [3, 4]])).toEqual([[1, -Infinity], [3, 4]]);
  });
});

describe("scaling experiment", () => {
  it("raw logit spread grows like √d_k; scaled spread does not", () => {
    const small = scalingExperiment(4), big = scalingExperiment(1024);
    expect(big.logitStd).toBeGreaterThan(small.logitStd * 5);
    expect(big.scaledStd).toBeLessThan(3);
    expect(big.entropyRaw).toBeLessThan(big.entropyScaled); // unscaled softmax saturates
  });
});

describe("attention cost", () => {
  it("uses 12·L·d² params and crossover n = 6d", () => {
    const c = attentionCost({ d: 4096, layers: 32, n: 4096, heads: 32, bytes: 2, batch: 1 });
    expect(c.params).toBe(12 * 32 * 4096 * 4096);
    expect(c.crossoverFull).toBe(24576);
    // at n = 6d the full-attention FLOPs equal the weight-matmul FLOPs
    const at = attentionCost({ d: 1024, layers: 1, n: 6 * 1024, heads: 8, bytes: 2, batch: 1 });
    close(at.attnFlopsPerTokenFull, at.matmulFlopsPerToken, 1e-6);
    expect(c.scoreMatBytesPerLayer).toBe(32 * 4096 * 4096 * 2);
  });
});
