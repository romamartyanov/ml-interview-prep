import { describe, expect, it } from "vitest";
import {
  PRESETS, TOY, capacity, countParams, decodeRead, denseEquivalent, dispatch, distinctExperts, flopsPerToken, gpusToHold,
  initWeights, makeToy, maxMean, moeStep, route, routerEntropy, softmax, switchAux, tailMean, topk, trainRouter, zLoss,
  type Balance,
} from "./logic";

const close = (a: number, b: number, rel = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(rel * Math.max(1, Math.abs(b)));
const preset = (id: string) => PRESETS.find((p) => p.id === id)!.shape;

describe("routing: softmax, top-k, renormalisation", () => {
  // logits 0, ln 2, ln 4 → probabilities 1/7, 2/7, 4/7 (hand-computed)
  const z = [0, Math.log(2), Math.log(4)];

  it("softmax of [0, ln 2, ln 4] = [1/7, 2/7, 4/7]", () => {
    softmax(z).forEach((p, i) => close(p, [1, 2, 4][i] / 7));
  });

  it("top-2 picks experts 2 and 1; renormalised weights 2/3 and 1/3, raw weights 4/7 and 2/7", () => {
    const a = route(z, 2, true), b = route(z, 2, false);
    expect(a.idx).toEqual([2, 1]);
    close(a.weights[0], 2 / 3); close(a.weights[1], 1 / 3);
    close(b.weights[0], 4 / 7); close(b.weights[1], 2 / 7);
  });

  it("softmax → top-k → renormalise equals top-k → softmax over the chosen logits", () => {
    const zz = [0.3, -1.2, 2.0, 0.9, 1.4, -0.4];
    const a = route(zz, 3, true);
    const b = softmax(a.idx.map((i) => zz[i]));
    a.weights.forEach((w, j) => close(w, b[j], 1e-12));
  });

  it("without renormalisation the weights sum to less than 1 (the output shrinks)", () => {
    const s = route([0.3, -1.2, 2.0, 0.9], 2, false).weights.reduce((x, y) => x + y, 0);
    expect(s).toBeLessThan(1);
  });

  it("ties: the lower index wins", () => {
    expect(topk([1, 1, 0], 1)).toEqual([0]);
    expect(topk([0, 2, 2, 2], 2)).toEqual([1, 2]);
  });

  it("the selection bias changes which experts are picked but not their weights' source", () => {
    const zz = [2, 1, 0];
    const r = route(zz, 1, false, [0, 0, 3]); // expert 2 wins only because of the bias
    expect(r.idx).toEqual([2]);
    close(r.weights[0], softmax(zz)[2]); // gate still from the unbiased probability
  });
});

describe("capacity and drops", () => {
  it("capacity = ceil(CF · k · T / N): 96 tokens, 8 experts, top-2, CF 1.25 → 30; top-1, CF 1 → 12; 10/4 → ceil(2.5) = 3", () => {
    expect(capacity(96, 8, 2, 1.25)).toBe(30);
    expect(capacity(96, 8, 1, 1)).toBe(12);
    expect(capacity(10, 4, 1, 1)).toBe(3);
  });

  it("drops are counted in token order: 3 tokens want expert 0 with capacity 2 → the third is dropped", () => {
    const d = dispatch([[0], [0], [0], [1]], 2, 2);
    expect(d.kept.map((r) => r[0])).toEqual([true, true, false, true]);
    expect(d.counts).toEqual([2, 1]);
    expect(d.load).toEqual([3, 1]);
    expect(d.dropped).toBe(1);
  });

  it("top-2: a token can lose its second choice but keep its first", () => {
    const d = dispatch([[0, 1], [1, 0], [0, 1]], 2, 2);
    // expert 0: tokens 0, 1 kept, token 2 dropped; expert 1: tokens 0, 1 kept, token 2 dropped
    expect(d.kept).toEqual([[true, true], [true, true], [false, false]]);
    expect(d.dropped).toBe(2);
  });

  it("capacity factor 1.0 still drops tokens when the load is uneven", () => {
    const idx = [[0], [0], [0], [1], [2], [3], [3], [3]]; // load 3, 1, 1, 3 over 4 experts
    const d = dispatch(idx, 4, capacity(8, 4, 1, 1)); // capacity 2
    expect(d.dropped).toBe(2);
  });
});

describe("Switch auxiliary loss N · Σ f_i P_i (exact definition, eq. 4–6)", () => {
  it("= 1 at uniform routing (so α · loss = α)", () => {
    const N = 4, probs = Array.from({ length: 8 }, () => new Array(N).fill(1 / N));
    const idx = Array.from({ length: 8 }, (_, t) => [t % N]);
    close(switchAux(probs, idx, N), 1);
  });

  it("= N when every token goes to one expert with probability 1", () => {
    const N = 8, probs = Array.from({ length: 5 }, () => Array.from({ length: N }, (_, i) => (i === 0 ? 1 : 0)));
    close(switchAux(probs, probs.map(() => [0]), N), N);
  });

  it("hand example: 2 tokens, 2 experts, both to expert 0 with p = [0.75, 0.25] → 2 · (1 · 0.75 + 0 · 0.25) = 1.5", () => {
    close(switchAux([[0.75, 0.25], [0.75, 0.25]], [[0], [0]], 2), 1.5);
  });

  it("is larger when imbalanced: 4 tokens split 2/2 → 1; all 4 to expert 0 with p = [0.6, 0.4] → 2 · 0.6 = 1.2", () => {
    const bal = switchAux([[0.6, 0.4], [0.4, 0.6], [0.6, 0.4], [0.4, 0.6]], [[0], [1], [0], [1]], 2);
    const imb = switchAux([[0.6, 0.4], [0.6, 0.4], [0.6, 0.4], [0.6, 0.4]], [[0], [0], [0], [0]], 2);
    close(bal, 1); close(imb, 1.2);
  });

  it("with uniform probabilities it is 1 whatever the load: the gradient acts only through P", () => {
    const probs = Array.from({ length: 4 }, () => [0.5, 0.5]);
    close(switchAux(probs, [[0], [0], [0], [0]], 2), 1);
  });

  it("top-k: f counts every assignment and is divided by T·k, so uniform top-2 is also 1", () => {
    const N = 4, probs = Array.from({ length: 4 }, () => new Array(N).fill(0.25));
    close(switchAux(probs, [[0, 1], [2, 3], [0, 1], [2, 3]], N), 1);
  });
});

describe("other router metrics", () => {
  it("max/mean load: even = 1, all on one of 4 experts = 4", () => {
    close(maxMean([3, 3, 3, 3]), 1); close(maxMean([12, 0, 0, 0]), 4);
  });
  it("router entropy / ln N: uniform = 1, one-hot = 0", () => {
    close(routerEntropy([[0.25, 0.25, 0.25, 0.25]]), 1); close(routerEntropy([[1, 0, 0, 0]]), 0);
  });
  it("z-loss of logits [0, 0] = (ln 2)² ≈ 0.4805", () => {
    close(zLoss([[0, 0]]), Math.log(2) ** 2);
  });
});

describe("toy training: the hand-written gradient is right", () => {
  const toy = makeToy(TOY.seed, 24);
  const { X, y } = toy;
  for (const [k, mode] of [[1, "none"], [2, "none"], [2, "aux"], [3, "aux"]] as [number, Balance][]) {
    it(`finite differences match moeStep's gradient (k = ${k}, mode ${mode})`, () => {
      const N = 5, D = X[0].length;
      const { W, th } = initWeights(4, D, N);
      W.forEach((row) => row.forEach((_, i) => { row[i] *= 8; })); // larger router weights: a non-trivial softmax
      const c = { k, cap: capacity(X.length, N, k, 1.0), mode, alpha: 0.5 };
      const base = moeStep(X, y, W, th, c);
      const h = 1e-6;
      const check = (get: () => number, set: (v: number) => void, analytic: number) => {
        const v0 = get();
        set(v0 + h); const lp = moeStep(X, y, W, th, c).loss;
        set(v0 - h); const lm = moeStep(X, y, W, th, c).loss;
        set(v0);
        const num = (lp - lm) / (2 * h);
        expect(Math.abs(num - analytic)).toBeLessThan(1e-5 + 1e-4 * Math.abs(num));
      };
      for (const [q, i] of [[0, 0], [3, 2], [D - 1, N - 1], [5, 1]]) check(() => W[q][i], (v) => { W[q][i] = v; }, base.dW[q][i]);
      for (const [i, q] of [[0, 0], [2, D], [4, 3], [1, 6]]) check(() => th[i][q], (v) => { th[i][q] = v; }, base.dth[i][q]);
    });
  }

  it("training lowers the task loss (k = 2, no balancing)", () => {
    const r = trainRouter({ experts: 8, k: 2, cf: 1.25, mode: "none", alpha: 0, gamma: 0 });
    expect(r.steps.at(-1)!.taskLoss).toBeLessThan(0.25 * r.steps[0].taskLoss);
  });
});

describe("toy training: collapse without balancing, recovery with it (top-1, 8 experts, seeds 1–8)", () => {
  const seeds = [1, 2, 3, 4, 5, 6, 7, 8];
  const run = (mode: Balance, seed: number) => trainRouter({ experts: 8, k: 1, cf: 1.25, mode, alpha: 0.3, gamma: 0.05, seed });
  const runs = Object.fromEntries((["none", "aux", "bias"] as Balance[]).map((m) => [m, seeds.map((s) => run(m, s))]));
  const avg = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

  it("no balancing: max/mean stays above 2 on every seed (2.5 on average) and at least one expert gets no tokens", () => {
    const mm = runs.none.map((r) => tailMean(r, "maxMean"));
    mm.forEach((v) => expect(v).toBeGreaterThan(2));
    expect(avg(mm)).toBeGreaterThan(2.5);
    runs.none.forEach((r) => expect(r.steps.at(-1)!.load.filter((l) => l === 0).length).toBeGreaterThanOrEqual(1));
  });

  it("aux loss (α = 0.3) and bias balancing (γ = 0.05): max/mean below 2 on every seed and below 1.5 on average", () => {
    for (const m of ["aux", "bias"] as const) {
      const mm = runs[m].map((r) => tailMean(r, "maxMean"));
      mm.forEach((v) => expect(v).toBeLessThan(2));
      expect(avg(mm)).toBeLessThan(1.5);
    }
  });

  it("balancing also lowers the drop rate and the task loss on average", () => {
    for (const m of ["aux", "bias"] as const) {
      expect(avg(runs[m].map((r) => tailMean(r, "dropRate")))).toBeLessThan(0.5 * avg(runs.none.map((r) => tailMean(r, "dropRate"))));
      expect(avg(runs[m].map((r) => tailMean(r, "taskLoss")))).toBeLessThan(avg(runs.none.map((r) => tailMean(r, "taskLoss"))));
    }
  });

  it("the default seed shows the same pattern (it is not a cherry-picked extreme)", () => {
    const n = tailMean(runs.none[0], "maxMean"), all = runs.none.map((r) => tailMean(r, "maxMean")).sort((a, b) => a - b);
    expect(n).toBeGreaterThanOrEqual(all[1]); expect(n).toBeLessThanOrEqual(all[6]);
  });
});

describe("parameter counts from the official configs", () => {
  it("Mixtral 8x7B: 46.70B total, 12.88B active (published 46.7B / 12.9B), within 1%", () => {
    const c = countParams(preset("mixtral"));
    expect(Math.abs(c.total / 46.7e9 - 1)).toBeLessThan(0.01);
    expect(Math.abs(c.active / 12.9e9 - 1)).toBeLessThan(0.01);
    // hand: expert 3·4096·14336 = 176,160,768; attention 2·4096² + 2·4096·1024 = 41,943,040 per layer
    expect(c.expert).toBe(176160768);
    expect(c.attn).toBe(32 * 41943040);
  });

  it("Mixtral is not 8 × 7B = 56B: only the FFNs are copied 8 times; attention and embeddings are shared", () => {
    const c = countParams(preset("mixtral"));
    expect(c.total).toBeLessThan(50e9);
    close(c.total - c.routed, c.attn + c.embed + c.head + c.router + c.norms);
  });

  it("DeepSeek-V3: ≈ 671B total and ≈ 37.5B active (published 671B / 37B, MTP module not counted), within 2%", () => {
    const c = countParams(preset("dsv3"));
    expect(Math.abs(c.total / 671e9 - 1)).toBeLessThan(0.02);
    expect(Math.abs(c.active / 37e9 - 1)).toBeLessThan(0.02);
  });

  it("Qwen3-235B-A22B and Kimi K2 within 2% of their model cards", () => {
    for (const id of ["qwen3", "kimi"]) {
      const p = PRESETS.find((x) => x.id === id)!, c = countParams(p.shape);
      expect(Math.abs(c.total / p.published.total - 1)).toBeLessThan(0.02);
      expect(Math.abs(c.active / p.published.active - 1)).toBeLessThan(0.02);
    }
  });

  it("totals match the released checkpoints (Hugging Face safetensors parameter counts)", () => {
    // huggingface.co/api/models/<repo>?expand[]=safetensors, read 2026-12-30
    expect(countParams(preset("mixtral")).total).toBe(46_702_792_704);
    expect(countParams(preset("qwen3")).total).toBe(235_093_634_560);
    // Kimi-K2-Instruct: 1,026,408,235,864, of which 23,040 are the fp32 routing-bias vectors (60 layers × 384), not counted here
    expect(Math.abs(countParams(preset("kimi")).total / 1_026_408_235_864 - 1)).toBeLessThan(1e-6);
  });

  it("FLOPs per token ≈ 2 × active weights in matrix products (Mixtral ≈ 25.5 GFLOPs)", () => {
    const m = preset("mixtral"), c = countParams(m);
    close(flopsPerToken(m), 2 * (c.active - c.embed));
    expect(Math.abs(flopsPerToken(m) / 25.5e9 - 1)).toBeLessThan(0.01);
  });

  it("dense equivalent: same active params, memory ratio total / active (Mixtral ≈ 3.6×)", () => {
    const d = denseEquivalent(preset("mixtral"), 2);
    expect(d.ratio).toBeGreaterThan(3.5); expect(d.ratio).toBeLessThan(3.7);
  });

  it("GPUs to hold weights: 1.03T params in bf16 = 2.05 TB → 26 × 80 GB; in fp8 → 13", () => {
    const c = countParams(preset("kimi"));
    expect(gpusToHold(c.total * 2, 80e9)).toBe(26);
    expect(gpusToHold(c.total * 1, 80e9)).toBe(13);
  });
});

describe("expected distinct experts and decode reads (uniform routing)", () => {
  it("B = 1 gives k; B → ∞ gives N", () => {
    close(distinctExperts(8, 2, 1), 2);
    close(distinctExperts(256, 8, 1), 8);
    expect(distinctExperts(8, 2, 1000)).toBeGreaterThan(7.999);
  });
  it("hand values: N = 8, k = 2, B = 4 → 8 · (1 − 0.75⁴) = 5.47; N = 256, k = 8, B = 64 → ≈ 222.5", () => {
    close(distinctExperts(8, 2, 4), 8 * (1 - 0.75 ** 4));
    close(distinctExperts(256, 8, 64), 256 * (1 - (31 / 32) ** 64));
    expect(Math.abs(distinctExperts(256, 8, 64) - 222.5)).toBeLessThan(0.1);
  });
  it("decode reads at B = 1 equal the active weights; at large B they approach all weights", () => {
    const m = preset("mixtral"), c = countParams(m);
    close(decodeRead(m, 1, 2).total, c.active * 2);
    expect(decodeRead(m, 512, 2).total / (c.total * 2)).toBeGreaterThan(0.999);
    expect(decodeRead(m, 64, 2).perToken).toBeLessThan(decodeRead(m, 1, 2).perToken / 10);
  });
});
