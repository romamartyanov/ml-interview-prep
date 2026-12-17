import { describe, expect, it } from "vitest";
import {
  cosine, delta, fileBytes, FLUX, fluxLoraParams, METHODS, mix, numRank, partState, SD15_BLOCK_WIDTHS,
  sd15LoraParams, shareOfBase, toyLoras, trainableParams, unmix,
} from "./logic";

describe("LoRA parameter counts on real denoisers", () => {
  it("SD 1.5 U-Net has 16 transformer blocks; their widths sum to 12,480", () => {
    expect(SD15_BLOCK_WIDTHS).toHaveLength(16);
    expect(SD15_BLOCK_WIDTHS.reduce((s, d) => s + d, 0)).toBe(12_480); // 320×5 + 640×5 + 1280×6
  });
  it("SD 1.5, all attention projections: 199,296 per unit of rank", () => {
    // per block: self 4 × 2d·r + cross (2 × 2d·r + 2 × (d + 768)·r) = (14d + 1536)·r
    // sum: 14 × 12,480 + 1536 × 16 = 174,720 + 24,576 = 199,296
    expect(sd15LoraParams(1)).toBe(199_296);
  });
  it("SD 1.5, r = 4: 797,184 params ≈ 3.2 MB in fp32 (HF blog: a 3.29 MB file)", () => {
    expect(sd15LoraParams(4)).toBe(797_184);
    expect(fileBytes(sd15LoraParams(4), 4)).toBe(3_188_736);
  });
  it("FLUX.1-dev, r = 4 on to_q/k/v/out: 4,669,440 trainable, as the HF QLoRA post reports", () => {
    // per unit rank: 19 × 4 × 6144 + 38 × 3 × 6144 = 466,944 + 700,416 = 1,167,360
    expect(fluxLoraParams(1)).toBe(1_167_360);
    expect(fluxLoraParams(4)).toBe(4_669_440);
    expect(shareOfBase(fluxLoraParams(4), "flux") * 100).toBeCloseTo(0.0392, 3);
    expect(FLUX.total).toBe(11_906_077_760);
  });
  it("rank scales LoRA size linearly", () => {
    expect(sd15LoraParams(64)).toBe(16 * sd15LoraParams(4));
  });
});

describe("trainable parameters per method (SD 1.5)", () => {
  it("textual inversion trains one 768-number vector: 3,072 bytes in fp32", () => {
    expect(trainableParams("ti")).toBe(768);
    expect(fileBytes(768, 4)).toBe(3_072);
    expect(trainableParams("ti", 4, "sd15", 2)).toBe(1_536);
  });
  it("DreamBooth trains the whole ~860M U-Net: ~1.72 GB in fp16", () => {
    expect(fileBytes(trainableParams("db"), 2)).toBe(1.72e9);
  });
  it("ControlNet ~361M → ~1.44 GB fp32 / ~722 MB fp16 (matches the 1.45 GB / 723 MB files)", () => {
    expect(fileBytes(trainableParams("controlnet"), 4)).toBe(1.444e9);
    expect(fileBytes(trainableParams("controlnet"), 2)).toBe(7.22e8);
  });
  it("T2I-Adapter ~77M → ~308 MB fp32 (paper: ~300M storage); IP-Adapter ~22M → 44 MB fp16", () => {
    expect(fileBytes(trainableParams("t2i"), 4)).toBe(3.08e8);
    expect(fileBytes(trainableParams("ip"), 2)).toBe(4.4e7);
  });
  it("ordering: TI ≪ LoRA ≪ IP-Adapter < T2I-Adapter < ControlNet < DreamBooth", () => {
    const p = (m: (typeof METHODS)[number]) => trainableParams(m, 4);
    expect(p("ti")).toBeLessThan(p("lora"));
    expect(p("lora")).toBeLessThan(p("ip"));
    expect(p("ip")).toBeLessThan(p("t2i"));
    expect(p("t2i")).toBeLessThan(p("controlnet"));
    expect(p("controlnet")).toBeLessThan(p("db"));
  });
});

describe("which parts each method trains", () => {
  it("textual inversion: only the embedding row", () => {
    expect(partState("ti", "emb")).toBe("trained");
    expect(partState("ti", "attn")).toBe("frozen");
    expect(partState("ti", "lora")).toBe("hidden");
  });
  it("DreamBooth: the whole denoiser, text encoder optional", () => {
    expect(partState("db", "attn")).toBe("trained");
    expect(partState("db", "resnet")).toBe("trained");
    expect(partState("db", "textenc")).toBe("optional");
    expect(partState("db", "vae")).toBe("frozen");
  });
  it("LoRA / ControlNet / T2I / IP add new modules and freeze the base", () => {
    expect(partState("lora", "lora")).toBe("new");
    expect(partState("lora", "attn")).toBe("frozen");
    expect(partState("controlnet", "ctrl")).toBe("new");
    expect(partState("controlnet", "resnet")).toBe("frozen");
    expect(partState("t2i", "adapter")).toBe("new");
    expect(partState("ip", "ipkv")).toBe("new");
    expect(partState("ip", "imgenc")).toBe("frozen");
    expect(partState("ip", "ctrl")).toBe("hidden");
  });
});

describe("mixing two LoRAs", () => {
  it("each toy LoRA has rank 2; their weighted sum has rank ≤ 4", () => {
    const { subject, style, W, probe } = toyLoras(8, false);
    expect(numRank(delta(subject))).toBe(2);
    expect(numRank(delta(style))).toBe(2);
    const m = mix(W, subject, style, 1, 1, probe);
    expect(m.rank).toBe(4);
    expect(mix(W, subject, style, 1, 0, probe).rank).toBe(2);
  });
  it("disjoint inputs: no bleeding (style does not react to the subject input) and cosine 0", () => {
    const { subject, style, W, probe } = toyLoras(8, false);
    const m = mix(W, subject, style, 1, 1, probe);
    expect(m.bleed).toBe(0);
    expect(m.cos).toBeCloseTo(0, 12);
  });
  it("overlapping inputs: the style LoRA leaks into subject-only prompts, growing linearly with its strength", () => {
    const { subject, style, W, probe } = toyLoras(8, true);
    const a = mix(W, subject, style, 1, 0.5, probe);
    const b = mix(W, subject, style, 1, 1, probe);
    expect(a.bleed).toBeGreaterThan(0);
    expect(b.bleed).toBeCloseTo(2 * a.bleed, 10);
  });
  it("strength 0 for both gives the base weight back; unmix inverts mix", () => {
    const { subject, style, W, probe } = toyLoras(8, true);
    expect(mix(W, subject, style, 0, 0, probe).merged).toEqual(W);
    const m = mix(W, subject, style, 0.8, 1.2, probe);
    const back = unmix(m.merged, subject, style, 0.8, 1.2);
    back.forEach((r, i) => r.forEach((x, j) => expect(x).toBeCloseTo(W[i][j], 12)));
  });
  it("cosine of a matrix with itself is 1, with its negative −1", () => {
    const { subject } = toyLoras();
    const d = delta(subject);
    expect(cosine(d, d)).toBeCloseTo(1, 12);
    expect(cosine(d, d.map((r) => r.map((x) => -x)))).toBeCloseTo(-1, 12);
  });
});
