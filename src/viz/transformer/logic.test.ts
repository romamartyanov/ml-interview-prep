import { describe, expect, it } from "vitest";
import { blockSteps, diagramNodes, divisors, flopsPerToken, fmtNum, fmtTokens, headOptions, layerParams, paramCount, PRESETS, rule12, swigluHidden, withToggles, type ArchConfig } from "./logic";

const gpt2: ArchConfig = { ...PRESETS.gpt2 };
const llama2: ArchConfig = { ...PRESETS.llama2 };
const llama3: ArchConfig = { ...PRESETS.llama3 };

describe("parameter counts match the published models", () => {
  it("GPT-2 small: 124,439,808 (the well-known 124M)", () => {
    // wte 50257·768 + wpe 1024·768 + 12 × 7,087,872 per block + final LayerNorm 1,536
    expect(layerParams(gpt2).total).toBe(7_087_872);
    expect(paramCount(gpt2).total).toBe(124_439_808);
    expect(paramCount(gpt2).head).toBe(0); // tied
  });
  it("Llama 2 7B: 6,738,415,616", () => {
    // per block: 4·4096² + 3·4096·11008 + 2·4096 = 202,383,360
    expect(layerParams(llama2).total).toBe(202_383_360);
    expect(paramCount(llama2).total).toBe(6_738_415_616);
  });
  it("Llama 3 8B (GQA, 8 KV heads): 8,030,261,248", () => {
    // attention: 2·4096² + 2·4096·1024 = 41,943,040; FFN 3·4096·14336 = 176,160,768
    expect(layerParams(llama3).attnW).toBe(41_943_040);
    expect(layerParams(llama3).ffnW).toBe(176_160_768);
    expect(paramCount(llama3).total).toBe(8_030_261_248);
    // embeddings + head are 1.05B of the 8B
    expect(paramCount(llama3).tok + paramCount(llama3).head).toBe(1_050_673_152);
  });
});

describe("rules of thumb", () => {
  it("12·d² per layer: GPT-2 non-embedding ≈ 85M, GPT-3 shape ≈ 174B", () => {
    expect(rule12(768, 12)).toBe(84_934_656);
    expect(paramCount(gpt2).nonEmbedding / rule12(768, 12)).toBeCloseTo(1.0011, 3);
    expect(rule12(12288, 96) / 1e9).toBeCloseTo(173.95, 1);
  });
  it("SwiGLU hidden size: 8/3·d rounded up to 256 → 11008 for d = 4096, 2048 for d = 768", () => {
    expect(swigluHidden(4096)).toBe(11008);
    expect(swigluHidden(768)).toBe(2048);
    // so the SwiGLU FFN has about the same parameters as a 4d GELU FFN: 3·d·(8d/3) = 8d²
    expect(3 * 768 * swigluHidden(768)).toBe(8 * 768 * 768);
  });
  it("attention FLOPs equal the block matmul FLOPs at n = 6d (no head)", () => {
    const noHead = { ...gpt2, vocab: 0, bias: false };
    const f = flopsPerToken(noHead, 6 * 768);
    expect(f.crossoverN).toBeCloseTo(6 * 768, 6);
    expect(f.attnShare).toBeCloseTo(0.5, 9);
  });
  it("forward ≈ 2 FLOPs per weight; training ≈ 3× forward", () => {
    const f = flopsPerToken(llama2, 0);
    // 2 × (32 × 202,375,168 block weights + 131,072,000 head weights)
    expect(f.matmul).toBe(13_214_154_752);
    expect(f.matmul / (2 * paramCount(llama2).total)).toBeCloseTo(0.98, 2);
    expect(f.train).toBe(3 * f.total);
  });
  it("GPT-2 small at n = 1024: attention is about 13% of forward FLOPs", () => {
    const f = flopsPerToken(gpt2, 1024);
    expect(f.attn).toBe(4 * 12 * 1024 * 768); // 37,748,736
    expect(f.attnShare).toBeCloseTo(37_748_736 / (247_064_064 + 37_748_736), 9);
    expect(f.attnShare).toBeCloseTo(0.1325, 3);
  });
  it("Llama 2 7B: attention share grows from ~14% at 4k to ~84% at 128k", () => {
    // 4·32·4096·4096 = 2.15 GFLOPs vs 13.21 GFLOPs of matmuls
    expect(flopsPerToken(llama2, 4096).attnShare).toBeCloseTo(2_147_483_648 / (2_147_483_648 + 13_214_154_752), 9);
    expect(flopsPerToken(llama2, 4096).attnShare).toBeCloseTo(0.1398, 3);
    expect(flopsPerToken(llama2, 131072).attnShare).toBeCloseTo(0.8387, 3);
  });
  it("GQA cuts attention parameters but not attention-score FLOPs", () => {
    const mha = { ...llama3, kvHeads: 32 };
    expect(layerParams(llama3).attnW).toBeLessThan(layerParams(mha).attnW);
    expect(flopsPerToken(llama3, 8192).attn).toBe(flopsPerToken(mha, 8192).attn);
  });
});

describe("block explorer", () => {
  it("pre-norm has 13 steps and a final norm; post-norm has 12 and none", () => {
    expect(blockSteps(gpt2, 1024, "pre")).toHaveLength(13);
    expect(blockSteps(gpt2, 1024, "post")).toHaveLength(12);
    expect(diagramNodes("pre")).toContain("final");
    expect(diagramNodes("post")).not.toContain("final");
  });
  it("step params of one block add up to the block total, and the model total adds up", () => {
    for (const c of [gpt2, llama2, llama3, withToggles(gpt2, "swiglu"), withToggles(llama2, "gelu")])
      for (const pos of ["pre", "post"] as const) {
        const steps = blockSteps(c, 64, pos);
        const inBlock = steps.filter((s) => !["tokens", "embed_learned", "embed_rope", "stack", "final", "head", "head_tied", "out"].includes(s.key));
        expect(inBlock.reduce((a, s) => a + s.params, 0)).toBe(layerParams(c).total);
        const stack = steps.find((s) => s.key === "stack")!;
        const embed = steps[1].params, head = steps.find((s) => s.key.startsWith("head"))!.params;
        expect(embed + stack.params + layerParams(c).oneNorm + head).toBe(paramCount(c).total);
      }
  });
  it("shapes: the residual stream stays (n, d); scores are (h, n, n); logits are (n, V)", () => {
    const s = blockSteps(llama3, 8192, "pre");
    expect(s.find((x) => x.key === "ffn_down")!.tensors[0].dims).toEqual([8192, 4096]);
    expect(s.find((x) => x.key === "scores")!.tensors[0].dims).toEqual([32, 8192, 8192]);
    expect(s.find((x) => x.key.startsWith("qkv"))!.tensors[1].dims).toEqual([8, 8192, 128]); // 8 KV heads
    expect(s.find((x) => x.key === "head")!.tensors[0].dims).toEqual([8192, 128256]);
  });
  it("toggling the FFN keeps the FFN size about the same", () => {
    expect(withToggles(gpt2, "swiglu").dFF).toBe(2048);
    expect(withToggles(llama2, "gelu").dFF).toBe(16384);
    expect(withToggles(llama2, "swiglu").dFF).toBe(11008);
    expect(layerParams(withToggles(gpt2, "swiglu")).ffnW).toBe(layerParams({ ...gpt2 }).ffnW);
  });
});

describe("helpers", () => {
  it("formats numbers and token counts", () => {
    expect(fmtNum(124_439_808)).toBe("124.4M");
    expect(fmtNum(6_738_415_616, 2)).toBe("6.74B");
    expect(fmtTokens(1024)).toBe("1k");
    expect(fmtTokens(131072)).toBe("128k");
    expect(fmtTokens(1048576)).toBe("1M");
  });
  it("head options divide d and keep head dim ≥ 16", () => {
    expect(headOptions(768)).toContain(12);
    expect(headOptions(768).every((h) => 768 % h === 0 && 768 / h >= 16)).toBe(true);
    expect(divisors(32)).toEqual([1, 2, 4, 8, 16, 32]);
  });
});
