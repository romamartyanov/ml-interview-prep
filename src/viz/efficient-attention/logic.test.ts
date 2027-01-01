import { describe, expect, it } from "vitest";
import {
  BODY_PARAMS, GiB, KiB, MiB, PUBLISHED, TOY_N, TOY_ROW, attnFlopsPerCacheByte, bodyArchs, cacheBudget, causalPairs, crossing,
  decodeBytesPerToken, decodeMixerFlops, flashRun, maxAbsDiff, naiveAttention, naiveHbm, prefillLinearFlops, prefillMixerFlops,
  scores, seqBytes, seqParts, sramElems, tileMasked, tileOrder, tiledHbm, toyQKV,
} from "./logic";

const toy = toyQKV();
const arch = (id: string, k = 4) => bodyArchs(k).find((a) => a.id === id)!;
const pub = (id: string) => PUBLISHED.find((a) => a.id === id)!;

describe("FlashAttention toy: tiled output equals naive softmax attention", () => {
  for (const order of ["fa1", "fa2"] as const)
    for (const causal of [false, true])
      for (const [br, bc] of [[2, 2], [2, 4], [4, 2], [4, 4]])
        it(`${order}, causal=${causal}, Br=${br}, Bc=${bc}`, () => {
          const r = flashRun(toy.Q, toy.K, toy.V, br, bc, causal, order);
          const ref = naiveAttention(toy.Q, toy.K, toy.V, causal);
          expect(maxAbsDiff(r.O, ref.O)).toBeLessThan(1e-14);
          // the logsumexp L = m + log ℓ equals log Σ exp(S) over the visible keys
          const S = scores(toy.Q, toy.K);
          r.lse.forEach((L, i) => {
            const row = S[i].filter((_, j) => !causal || j <= i);
            const m = Math.max(...row);
            expect(L).toBeCloseTo(m + Math.log(row.reduce((a, x) => a + Math.exp(x - m), 0)), 12);
          });
        });

  it("also works with very large scores (no overflow): scale Q by 1000", () => {
    const Q = toy.Q.map((r) => r.map((x) => x * 1000));
    const r = flashRun(Q, toy.K, toy.V, 2, 2, false, "fa2");
    const ref = naiveAttention(Q, toy.K, toy.V, false);
    expect(r.O.flat().every(Number.isFinite)).toBe(true);
    expect(maxAbsDiff(r.O, ref.O)).toBeLessThan(1e-12);
  });

  it("the highlighted row really rescales: its running max goes up after the first tile", () => {
    const ev = flashRun(toy.Q, toy.K, toy.V, 2, 2, false, "fa2").events[TOY_ROW];
    expect(ev.length).toBe(4);
    const rises = ev.slice(1).filter((e) => e.mNew > e.mOld);
    expect(rises.length).toBeGreaterThanOrEqual(2);
    for (const e of rises) expect(e.alpha).toBeLessThan(1);
    // first tile: nothing to rescale
    expect(ev[0].alpha).toBe(0);
    expect(ev[0].mOld).toBe(-Infinity);
  });

  it("each step updates ℓ and Õ exactly as the online-softmax formulas say", () => {
    const ev = flashRun(toy.Q, toy.K, toy.V, 2, 2, true, "fa2").events[TOY_ROW];
    for (const e of ev) {
      const p = e.s.map((x) => (x === -Infinity ? 0 : Math.exp(x - e.mNew)));
      expect(e.lNew).toBeCloseTo(e.alpha * e.lOld + p.reduce((a, b) => a + b, 0), 14);
      expect(e.mNew).toBe(Math.max(e.mOld, ...e.s));
    }
    // row 5 under the causal mask sees keys 0..5: three tiles of width 2 (the tile with keys 6, 7 is skipped)
    expect(ev.map((e) => e.tile.j)).toEqual([0, 1, 2]);
  });
});

describe("tile order and the causal skip", () => {
  it("FA-2 walks Q blocks outside, FA-1 walks K/V blocks outside", () => {
    expect(tileOrder(8, 4, 4, false, "fa2")).toEqual([{ i: 0, j: 0 }, { i: 0, j: 1 }, { i: 1, j: 0 }, { i: 1, j: 1 }]);
    expect(tileOrder(8, 4, 4, false, "fa1")).toEqual([{ i: 0, j: 0 }, { i: 1, j: 0 }, { i: 0, j: 1 }, { i: 1, j: 1 }]);
  });
  it("causal: 3 of 4 tiles at block 4, 10 of 16 at block 2 (about half for large N)", () => {
    expect(tileOrder(8, 4, 4, true, "fa2").length).toBe(3);
    expect(tileOrder(8, 2, 2, true, "fa2").length).toBe(10);
    const big = tiledHbm(8192, 128, 128, 128, true, "fa2");
    expect(big.tiles).toBe((64 * 65) / 2);
    expect(big.tiles / big.allTiles).toBeCloseTo(0.5078, 4);
  });
  it("tileMasked: the tile above the diagonal is skipped, the diagonal one is not", () => {
    expect(tileMasked(0, 1, 4, 4, 8)).toBe(true);
    expect(tileMasked(1, 1, 4, 4, 8)).toBe(false);
    expect(tileMasked(1, 0, 4, 4, 8)).toBe(false);
  });
});

describe("HBM traffic model (elements)", () => {
  it("naive (Algorithm 0): reads 2N² + 3Nd, writes 2N² + Nd → 224 + 160 for N = 8, d = 4", () => {
    expect(naiveHbm(8, 4)).toEqual({ reads: 224, writes: 160 });
  });
  it("FA-2, Br = Bc = 2: Q once (32) + K,V for 16 tiles (16 × 16) = 288 reads; O + L per block = 40 writes", () => {
    const h = tiledHbm(TOY_N, 4, 2, 2, false, "fa2");
    expect(h.reads).toBe(288);
    expect(h.writes).toBe(40);
  });
  it("FA-2 causal, Br = Bc = 4: 32 + 3 × 32 = 128 reads, 40 writes", () => {
    expect(tiledHbm(8, 4, 4, 4, true, "fa2")).toMatchObject({ reads: 128, writes: 40 });
  });
  it("FA-1, Br = Bc = 2: K,V once per block (64) + Q,O,ℓ,m per tile (16 × 20) = 384 reads; 48 init + 16 × 12 = 240 writes", () => {
    expect(tiledHbm(8, 4, 2, 2, false, "fa1")).toMatchObject({ reads: 384, writes: 240 });
  });
  it("at real size the K/V re-reads are 2N²d/Br: N = 8192, d = 128, Br = 128 → 2N² plus Nd", () => {
    const h = tiledHbm(8192, 128, 128, 128, false, "fa2");
    expect(h.reads).toBe(8192 * 128 + 2 * 8192 * 8192);
    const nv = naiveHbm(8192, 128);
    expect((nv.reads + nv.writes) / (h.reads + h.writes)).toBeCloseTo(2.0, 2);
    // head dim 64: the re-reads halve, so about 4× less traffic
    const h64 = tiledHbm(8192, 64, 128, 128, false, "fa2"), n64 = naiveHbm(8192, 64);
    expect((n64.reads + n64.writes) / (h64.reads + h64.writes)).toBeCloseTo(3.97, 2);
  });
  it("causal at real size: 2,080 of 4,096 tiles, 70.3M elements against 272.6M → 3.9× (the caption and ea-io-complexity)", () => {
    const h = tiledHbm(8192, 128, 128, 128, true, "fa2"), nv = naiveHbm(8192, 128);
    expect(h.tiles).toBe(2080);
    expect(h.reads + h.writes).toBe(8192 * 128 + 2080 * 2 * 128 * 128 + 8192 * 128 + 8192);
    expect(nv.reads + nv.writes).toBe(4 * 8192 ** 2 + 4 * 8192 * 128);
    expect((nv.reads + nv.writes) / (h.reads + h.writes)).toBeCloseTo(3.88, 2);
  });
  it("on-chip elements per tile: Q, K, V, S, Õ, m, ℓ = 40 for 2 × 2 × 4", () => {
    expect(sramElems(2, 2, 4)).toBe(8 + 16 + 4 + 8 + 4);
  });
});

describe("planner: cache and state memory", () => {
  it("GQA 8B shape = 128 KiB per token, 1 GiB per 8k sequence (agrees with the KV-cache page)", () => {
    expect(seqBytes(arch("gqa"), 1, 2)).toBe(128 * KiB);
    expect(seqBytes(arch("gqa"), 8192, 2)).toBe(GiB);
    expect(seqBytes(pub("llama"), 8192, 2)).toBe(GiB);
  });
  it("MHA 8B shape = 512 KiB per token (4× GQA-8)", () => {
    expect(seqBytes(arch("mha"), 1, 2)).toBe(512 * KiB);
  });
  it("MLA = (d_c + d_R) × layers × bytes: DeepSeek-V3 576 × 61 × 2 = 70,272 B per token; 8B body 576 × 32 × 2", () => {
    expect(seqBytes(pub("dsv3"), 1, 2)).toBe(70272);
    expect(seqBytes(arch("mla"), 1, 2)).toBe(576 * 32 * 2);
    // 128k tokens of DeepSeek-V3 in bf16 ≈ 8.58 GiB
    expect(seqBytes(pub("dsv3"), 131072, 2) / GiB).toBeCloseTo(8.578, 3);
  });
  it("sliding window caps at W = 4096: 8k and 1M cost the same as 4k (512 MiB)", () => {
    const a = arch("swa");
    expect(seqBytes(a, 8192, 2)).toBe(seqBytes(a, 4096, 2));
    expect(seqBytes(a, 1 << 20, 2)).toBe(512 * MiB);
    expect(seqBytes(a, 1024, 2)).toBe(128 * MiB);
  });
  it("SSM state is constant in n: 32 × (1,048,576 + 30,720) × 2 bytes ≈ 65.9 MiB", () => {
    const a = arch("ssm");
    expect(seqBytes(a, 1024, 2)).toBe(seqBytes(a, 1 << 20, 2));
    expect(seqBytes(a, 1024, 2)).toBe(32 * 1_079_296 * 2);
  });
  it("hybrid = weighted mix: 1-in-4 → 8 GQA layers + 24 SSM layers; 1-in-8 → 4 + 28", () => {
    const h4 = arch("hybrid", 4), h8 = arch("hybrid", 8);
    for (const n of [1024, 131072]) {
      expect(seqBytes(h4, n, 2)).toBe(8 * 8 * 256 * 2 * n + 24 * 1_079_296 * 2);
      expect(seqBytes(h8, n, 2)).toBe(4 * 8 * 256 * 2 * n + 28 * 1_079_296 * 2);
      const gq = seqBytes(arch("gqa"), n, 2), ss = seqBytes(arch("ssm"), n, 2);
      expect(seqBytes(h4, n, 2)).toBeCloseTo(gq / 4 + (ss * 3) / 4, 6);
    }
  });
  it("Jamba: 4 attention layers → 4 GiB at 256k (report: 4GB), Llama-shape 32 GiB (report's Mistral/Mixtral: 32GB)", () => {
    expect(seqParts(pub("jamba"), 262144, 2).cache).toBe(4 * GiB);
    expect(seqBytes(pub("llama"), 262144, 2)).toBe(32 * GiB);
  });
  it("Nemotron-H-8B at 128k: 2 GiB of KV (4 layers) + 24 Mamba-2 states (49.4 MiB)", () => {
    const p = seqParts(pub("nemotron"), 131072, 2);
    expect(p.cache).toBe(2 * GiB);
    expect(p.state).toBe(24 * 1_079_296 * 2);
    expect(p.state / MiB).toBeCloseTo(49.41, 2);
  });
  it("published state shapes match config.json and vLLM's state-shape formulas", () => {
    // Nemotron-H-8B: mamba_num_heads 128, mamba_head_dim 64, ssm_state_size 128, n_groups 8, conv_kernel 4
    expect(pub("nemotron").mixers[1]).toMatchObject({ layers: 24, state: 128 * 64 * 128, conv: 3 * (8192 + 2 * 8 * 128) });
    // Qwen3-Next: 32 value heads × 128 × 128; conv over 2·16·128 + 32·128 channels, kernel 4
    expect(pub("qwen3next").mixers[1]).toMatchObject({ layers: 36, state: 32 * 128 * 128, conv: 3 * (2 * 16 * 128 + 32 * 128) });
    // Jamba v0.1: d_inner = 2 × 4096, d_state 16, d_conv 4; 4 attention layers (period 8) of 32
    expect(pub("jamba").mixers[1]).toMatchObject({ layers: 28, state: 8192 * 16, conv: 3 * 8192 });
    expect(pub("jamba").mixers[0]).toMatchObject({ layers: 4, kvHeads: 8, dqk: 128 });
  });
  it("fp8 halves everything", () => {
    for (const a of [...bodyArchs(4), ...PUBLISHED]) expect(seqBytes(a, 65536, 1)).toBe(seqBytes(a, 65536, 2) / 2);
  });
});

describe("planner: FLOPs and bytes", () => {
  it("causalPairs = n(n+1)/2, or with a window: W(W+1)/2 + (n − W)W (checked by brute force)", () => {
    const brute = (n: number, w: number | null) => {
      let s = 0;
      for (let i = 0; i < n; i++) s += w === null ? i + 1 : Math.min(i + 1, w);
      return s;
    };
    for (const [n, w] of [[4, null], [10, 4], [10, 10], [10, 20], [1000, 37]] as const) expect(causalPairs(n, w)).toBe(brute(n, w));
  });
  it("prefill mixer FLOPs by hand: GQA 8B, n = 2 → 32 layers × 2 × 32 heads × 256 × 3 pairs", () => {
    expect(prefillMixerFlops(arch("gqa"), 2)).toBe(32 * 2 * 32 * 256 * 3);
    // MHA and GQA do the same attention FLOPs: sharing K/V saves memory, not maths
    expect(prefillMixerFlops(arch("mha"), 4096)).toBe(prefillMixerFlops(arch("gqa"), 4096));
  });
  it("at 128k the quadratic part is about 68% of an 8B prefill (causal, averaged over the prompt)", () => {
    const a = arch("gqa"), n = 131072;
    const att = prefillMixerFlops(a, n), lin = prefillLinearFlops(a, n);
    expect(lin).toBe(2 * BODY_PARAMS * n);
    expect(att / (att + lin)).toBeCloseTo(0.682, 3);
  });
  it("state layers cost FLOPs linear in n: doubling n doubles them", () => {
    const a = arch("ssm");
    expect(prefillMixerFlops(a, 2048)).toBe(2 * prefillMixerFlops(a, 1024));
  });
  it("decode FLOPs per cached byte: MHA 1, GQA-8 4, DeepSeek-V3 MLA ≈ 242 (absorbed: 2·128·1088 / (576·2))", () => {
    expect(attnFlopsPerCacheByte(arch("mha"), 8192, 2)).toBe(1);
    expect(attnFlopsPerCacheByte(arch("gqa"), 8192, 2)).toBe(4);
    expect(attnFlopsPerCacheByte(pub("dsv3"), 8192, 2)).toBeCloseTo((2 * 128 * 1088) / 1152, 9);
    expect(attnFlopsPerCacheByte(arch("ssm"), 8192, 2)).toBeNull();
    // MLA on the 8B body has 32 query heads, not 128: 2·32·1088 / 1152 ≈ 60.4
    expect(attnFlopsPerCacheByte(arch("mla"), 8192, 2)).toBeCloseTo((2 * 32 * 1088) / 1152, 9);
    expect(decodeMixerFlops(pub("dsv3"), 1)).toBe(61 * 2 * 128 * 1088);
  });
  it("decode bytes per token = own cache + active weights / B", () => {
    const a = arch("gqa");
    expect(decodeBytesPerToken(a, 8192, 32, 2, 2)).toBe(GiB + (8e9 * 2) / 32);
  });
});

describe("planner: budget and crossing", () => {
  it("budget on one 80 GiB GPU after 10% overhead and 16 GB of weights ≈ 57.1 GiB (KV-cache page: 57 GiB)", () => {
    expect(cacheBudget(80, 16e9) / GiB).toBeCloseTo(57.099, 3);
  });
  it("one GQA sequence crosses the budget at floor(budget / 128 KiB) + 1 tokens", () => {
    const b = cacheBudget(80, 16e9);
    expect(crossing(arch("gqa"), 1, 2, b)).toBe(Math.floor(b / (128 * KiB)) + 1);
  });
  it("sliding window and SSM never cross for 32 users; 1,000 users of the SSM already do at 1k", () => {
    const b = cacheBudget(80, 16e9);
    expect(crossing(arch("swa"), 32, 2, b)).toBeNull();
    expect(crossing(arch("ssm"), 32, 2, b)).toBeNull();
    expect(crossing(arch("ssm"), 1000, 2, b)).toBe(1024);
  });
});
