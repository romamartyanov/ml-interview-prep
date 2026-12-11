import { describe, expect, it } from "vitest";
import {
  OFF, SCENARIOS, TOY_LOGITS, acceptProb, acceptanceRate, argmax, entropyBits, expectedTokens, outputParts, pipeline,
  residual, rng, sampleIndex, sampleMany, softmaxT, specRound, speculativeSample, speedup,
} from "./logic";

const close = (a: number, b: number, eps = 1e-4) => expect(Math.abs(a - b)).toBeLessThan(eps);
const closeAll = (a: number[], b: number[], eps = 1e-4) => { expect(a.length).toBe(b.length); a.forEach((v, i) => close(v, b[i], eps)); };
const sum = (x: number[]) => x.reduce((a, b) => a + b, 0);
const freq = (xs: number[], n: number) => { const f = Array(n).fill(0); xs.forEach((x) => f[x]++); return f.map((c) => c / xs.length); };

describe("softmax with temperature", () => {
  it("matches the worked example: logits [2, 1, 0]", () => {
    closeAll(softmaxT([2, 1, 0], 1), [0.6652, 0.2447, 0.09]);
    closeAll(softmaxT([2, 1, 0], 0.5), [0.8668, 0.1173, 0.0159]);
    closeAll(softmaxT([2, 1, 0], 2), [0.5065, 0.3072, 0.1863]);
  });
  it("is stable for large logits and handles −∞", () => {
    closeAll(softmaxT([1000, 1001], 1), [0.2689, 0.7311]);
    closeAll(softmaxT([0, -Infinity, 0], 1), [0.5, 0, 0.5]);
    closeAll(softmaxT([3, 1], 1e-6), [1, 0]);
  });
  it("T = 0 is greedy, large T tends to uniform", () => {
    expect(softmaxT([1, 5, 2, 5], 0)).toEqual([0, 1, 0, 0]);
    expect(argmax([1, 5, 2, 5])).toBe(1);
    closeAll(softmaxT([2, 1, 0], 1e6), [1 / 3, 1 / 3, 1 / 3]);
  });
  it("never changes the ranking", () => {
    for (const T of [0.3, 1, 3]) {
      const p = softmaxT(TOY_LOGITS, T);
      for (let i = 1; i < p.length; i++) expect(p[i]).toBeLessThanOrEqual(p[i - 1]);
    }
  });
});

describe("entropy", () => {
  it("is 2 bits for 4 equal tokens, 0 for one token", () => {
    close(entropyBits([0.25, 0.25, 0.25, 0.25]), 2);
    expect(entropyBits([0, 1, 0])).toBe(0);
  });
  it("rises with temperature", () => {
    expect(entropyBits(softmaxT(TOY_LOGITS, 0.5))).toBeLessThan(entropyBits(softmaxT(TOY_LOGITS, 1)));
    expect(entropyBits(softmaxT(TOY_LOGITS, 1))).toBeLessThan(entropyBits(softmaxT(TOY_LOGITS, 2)));
  });
});

describe("filters", () => {
  const l = [2, 1, 0];
  it("everything off = plain softmax", () => {
    const r = pipeline(TOY_LOGITS, OFF);
    closeAll(r.final, softmaxT(TOY_LOGITS, 1), 1e-12);
    expect(r.kept).toBe(TOY_LOGITS.length);
    close(r.removedMass, 0, 1e-12);
  });
  it("top-p 0.9 on [2, 1, 0]: 0.665 < 0.9, 0.665 + 0.245 = 0.910 ≥ 0.9 → keep 2, renormalise", () => {
    const r = pipeline(l, { ...OFF, topP: 0.9 });
    expect(r.cut).toEqual([null, null, "topp"]);
    closeAll(r.final, [0.7311, 0.2689, 0]);
    close(r.removedMass, 0.09);
  });
  it("temperature changes what top-p keeps; top-k does not care", () => {
    expect(pipeline(l, { ...OFF, temperature: 2, topP: 0.9 }).kept).toBe(3); // 0.506 + 0.307 = 0.813 < 0.9
    expect(pipeline(l, { ...OFF, temperature: 0.5, topP: 0.9 }).kept).toBe(2);
    for (const T of [0.3, 1, 2]) expect(pipeline(TOY_LOGITS, { ...OFF, temperature: T, topK: 4 }).kept).toBe(4);
  });
  it("min-p: threshold = min_p × top probability", () => {
    expect(pipeline(l, { ...OFF, minP: 0.1 }).kept).toBe(3); // 0.090 ≥ 0.0665
    expect(pipeline(l, { ...OFF, minP: 0.2 }).cut).toEqual([null, null, "minp"]); // 0.090 < 0.133
  });
  it("top-k: keeps k best, ignores k ≥ vocab; k = 1 equals greedy", () => {
    const r = pipeline(TOY_LOGITS, { ...OFF, topK: 3 });
    expect(r.cut.slice(0, 3)).toEqual([null, null, null]);
    expect(r.cut.slice(3).every((c) => c === "topk")).toBe(true);
    close(sum(r.final), 1, 1e-12);
    expect(pipeline(TOY_LOGITS, { ...OFF, topK: 50 }).kept).toBe(12);
    expect(pipeline(TOY_LOGITS, { ...OFF, topK: 1 }).final).toEqual(pipeline(TOY_LOGITS, { ...OFF, temperature: 0 }).final);
  });
  it("labels each removed token with the first filter that removed it, always keeps the top token", () => {
    const r = pipeline(TOY_LOGITS, { temperature: 1, topK: 6, topP: 0.7, minP: 0.3 });
    expect(r.cut[11]).toBe("topk");
    expect(r.cut[0]).toBeNull();
    expect(pipeline(TOY_LOGITS, { ...OFF, topP: 0.01 }).kept).toBe(1);
    expect(pipeline(TOY_LOGITS, { ...OFF, minP: 1 }).kept).toBe(1);
    const g = pipeline(TOY_LOGITS, { ...OFF, temperature: 0 });
    expect(g.kept).toBe(1);
    expect(g.cut[1]).toBe("greedy");
  });
});

describe("seeded sampling", () => {
  it("is repeatable and follows the distribution", () => {
    const p = [0.5, 0.3, 0.2];
    expect(sampleMany(p, 20, 7)).toEqual(sampleMany(p, 20, 7));
    closeAll(freq(sampleMany(p, 50_000, 1), 3), p, 0.01);
  });
  it("inverse CDF: picks the first index whose cumulative probability passes u", () => {
    expect(sampleIndex([0.5, 0.3, 0.2], 0.49)).toBe(0);
    expect(sampleIndex([0.5, 0.3, 0.2], 0.5)).toBe(1);
    expect(sampleIndex([0.5, 0.3, 0.2], 0.95)).toBe(2);
    expect(sampleIndex([0, 1, 0], 0.999999)).toBe(1);
    const r = rng(3);
    for (let i = 0; i < 1000; i++) { const u = r(); expect(u).toBeGreaterThanOrEqual(0); expect(u).toBeLessThan(1); }
  });
  it("never samples a removed token", () => {
    const r = pipeline(TOY_LOGITS, { temperature: 1.5, topK: 5, topP: 0.9, minP: 0 });
    for (const i of sampleMany(r.final, 5000, 11)) expect(r.cut[i]).toBeNull();
  });
});

describe("speculative sampling", () => {
  it("accept rule: min(1, p / q)", () => {
    close(acceptProb(0.6, 0.7), 0.857142857);
    expect(acceptProb(0.5, 0.45)).toBe(1);
    close(acceptProb(0.2, 0.5), 0.4);
  });
  it("residual = norm(max(0, p − q)): hand-computed for the rejected token", () => {
    const d = SCENARIOS.typical.draft[2];
    closeAll(residual(d.p, d.q), [0, 2 / 3, 1 / 3, 0, 0]); // [0, 0.2, 0.1, 0, 0] / 0.3
    const b = SCENARIOS.bad.draft[0];
    closeAll(residual(b.p, b.q), [0, 0.35 / 0.55, 0.12 / 0.55, 0.08 / 0.55, 0]);
    closeAll(residual([0.3, 0.7], [0.3, 0.7]), [0.3, 0.7]);
  });
  it("accepted part + resampled part = p exactly, at every position", () => {
    for (const s of Object.values(SCENARIOS)) for (const d of s.draft) {
      const o = outputParts(d.p, d.q);
      closeAll(o.total, d.p, 1e-12);
      close(sum(o.accepted), acceptanceRate(d.p, d.q), 1e-12);
    }
  });
  it("Monte Carlo: speculative samples follow the target, not the draft", () => {
    const { p, q } = SCENARIOS.typical.draft[2];
    const next = rng(42);
    const toks: number[] = [];
    let acc = 0;
    for (let i = 0; i < 200_000; i++) { const s = speculativeSample(p, q, next); toks.push(s.token); acc += +s.accepted; }
    closeAll(freq(toks, p.length), p, 0.005);
    close(acc / 200_000, acceptanceRate(p, q), 0.005); // β = 0.2 + 0.1 + 0.2 + 0.1 + 0.1 = 0.7
  });
  it("expected tokens and speed-up: α = 0.8, k = 4, c = 0.05", () => {
    close(expectedTokens(0.8, 4), (1 - 0.8 ** 5) / 0.2); // 3.3616
    close(expectedTokens(0.8, 4), 1 + 0.8 + 0.64 + 0.512 + 0.4096);
    close(speedup(0.8, 4, 0.05), 3.3616 / 1.2);
    expect(expectedTokens(1, 4)).toBe(5);
    expect(expectedTokens(0, 4)).toBe(1);
  });
  it("walks the three toy rounds", () => {
    const t = specRound(SCENARIOS.typical);
    expect(t.output).toEqual(["mat", ".", "She"]);
    expect(t.accepted).toBe(2);
    expect(t.steps.map((s) => s.kind)).toEqual(["draft", "verify", "check", "check", "check", "resample", "done"]);
    const g = specRound(SCENARIOS.good);
    expect(g.output).toEqual(["mat", ".", "It", "was", "asleep"]);
    expect(g.steps.at(-2)?.kind).toBe("bonus");
    const b = specRound(SCENARIOS.bad);
    expect(b.output).toEqual(["floor"]);
    expect(b.accepted).toBe(0);
  });
});
