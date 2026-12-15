import { describe, expect, it } from "vitest";
import { activationBytes, dpo, fmtCount, fmtGB, loraParams, lossCurve, MODELS, NF4_BYTES, sigmoid, softplus, trainMemory, type TrainInput } from "./logic";

const base: TrainInput = {
  model: MODELS["7b"], method: "full", optim: "adam", precision: "mixed", shard: "none", gpus: 1,
  checkpointing: true, microBatch: 1, seq: 2048, rank: 16, gpuGB: 80,
};
const states = (p: Partial<TrainInput>) => {
  const r = trainMemory({ ...base, ...p });
  return r.weights + r.grads + r.optimizer;
};

describe("LoRA parameter count (all linear layers)", () => {
  it("Llama 2 7B shape, r = 16: 39,976,960 (same as the LoRA page)", () => {
    expect(loraParams(MODELS["7b"], 16)).toBe(39_976_960);
    expect(loraParams(MODELS["7b"], 8)).toBe(19_988_480);
  });
  it("Llama 3 8B shape (GQA), r = 16: 41,943,040 (what PEFT prints)", () => {
    expect(loraParams(MODELS["8b"], 16)).toBe(41_943_040);
  });
});

describe("weights + gradients + optimizer states", () => {
  it("full fine-tuning of 7B with Adam in mixed precision: 16 bytes × 6.74B = 107.84 GB", () => {
    const r = trainMemory(base);
    expect(r.bytesPerTrainable).toBe(16);
    expect(r.weights).toBeCloseTo(13.48e9, -3);
    expect(r.grads).toBeCloseTo(13.48e9, -3);
    expect(r.optimizer).toBeCloseTo(80.88e9, -3);
    expect(states({})).toBeCloseTo(107.84e9, -3);
  });
  it("fp32 training is also 16 bytes per parameter (4 + 4 + 8, no master copy)", () => {
    expect(trainMemory({ ...base, precision: "fp32" }).bytesPerTrainable).toBe(16);
    expect(states({ precision: "fp32" })).toBeCloseTo(107.84e9, -3);
  });
  it("8-bit Adam: 2 + 2 + 4 + 2 = 10 bytes per parameter", () => {
    expect(states({ optim: "adam8" })).toBeCloseTo(67.4e9, -3);
  });
  it("ZeRO stages on 8 GPUs: 37.07, 25.275 and 13.48 GB per GPU", () => {
    expect(states({ shard: "z1", gpus: 8 })).toBeCloseTo(13.48e9 * 2 + 80.88e9 / 8, -3);
    expect(states({ shard: "z1", gpus: 8 }) / 1e9).toBeCloseTo(37.07, 2);
    expect(states({ shard: "z2", gpus: 8 }) / 1e9).toBeCloseTo(25.275, 2);
    expect(states({ shard: "z3", gpus: 8 }) / 1e9).toBeCloseTo(13.48, 2);
  });
  it("sharding on 1 GPU changes nothing", () => {
    expect(states({ shard: "z3", gpus: 1 })).toBeCloseTo(states({}), -3);
  });
  it("LoRA on a bf16 7B base: 13.48 GB frozen + 40M × 16 bytes ≈ 14.12 GB", () => {
    expect(states({ method: "lora" }) / 1e9).toBeCloseTo(13.48 + 0.63963136, 4);
  });
  it("QLoRA: transformer weights in NF4 (≈ 4.127 bits), embeddings and head stay 16-bit", () => {
    const m = MODELS["7b"];
    const frozen = (m.params - m.embedParams) * NF4_BYTES + m.embedParams * 2;
    expect(frozen / 1e9).toBeCloseTo(3.866, 2);
    expect(trainMemory({ ...base, method: "qlora" }).frozen).toBeCloseTo(frozen, -2);
    expect(states({ method: "qlora" }) / 1e9).toBeCloseTo(3.866 + 0.6396, 2);
  });
});

describe("activations (rough)", () => {
  it("7B, batch 1, 2048 tokens, no checkpointing: 32 × 34 × 2048 × 4096 ≈ 9.13 GB plus 0.26 GB logits", () => {
    const a = activationBytes({ ...base, checkpointing: false });
    expect(a.layers).toBe(9_126_805_504);
    expect(a.logits).toBe(262_144_000);
  });
  it("checkpointing keeps one input per layer plus one full layer: ≈ 0.82 GB", () => {
    expect(activationBytes(base).layers).toBe(32 * 2 * 2048 * 4096 + 34 * 2048 * 4096);
  });
  it("activations grow linearly with batch × sequence and do not shrink with ZeRO", () => {
    const a = activationBytes({ ...base, microBatch: 4, seq: 4096 });
    expect(a.total / activationBytes(base).total).toBeCloseTo(8, 10);
    const r1 = trainMemory({ ...base, shard: "z3", gpus: 8 });
    expect(r1.activations).toBe(activationBytes(base).total);
  });
});

describe("fit verdict", () => {
  it("7B full fine-tuning does not fit on one 80 GB GPU; ZeRO-3 on 8 does", () => {
    expect(trainMemory(base).verdict).toBe("no");
    expect(trainMemory({ ...base, shard: "z3", gpus: 8 }).verdict).toBe("fits");
  });
  it("QLoRA 7B fits on a 24 GB card at batch 1", () => {
    expect(trainMemory({ ...base, method: "qlora", gpuGB: 24 }).verdict).toBe("fits");
  });
});

describe("DPO", () => {
  it("policy = reference: rewards 0, loss = log 2, weight 0.5", () => {
    const d = dpo({ piChosen: -30, piRejected: -28, refChosen: -30, refRejected: -28, beta: 0.1 });
    expect(d.rewardChosen).toBe(0);
    expect(d.rewardRejected).toBe(0);
    expect(d.loss).toBeCloseTo(Math.log(2), 12);
    expect(d.weight).toBeCloseTo(0.5, 12);
  });
  it("chosen up by 5 nats, β = 0.1: margin 0.5, loss 0.474077, weight 0.377541", () => {
    const d = dpo({ piChosen: -25, piRejected: -28, refChosen: -30, refRejected: -28, beta: 0.1 });
    expect(d.rewardChosen).toBeCloseTo(0.5, 12);
    expect(d.margin).toBeCloseTo(0.5, 12);
    expect(d.loss).toBeCloseTo(0.474077, 6);
    expect(d.weight).toBeCloseTo(0.377541, 6);
    expect(d.gradChosen).toBeCloseTo(-0.0377541, 7);
    expect(d.gradRejected).toBeCloseTo(0.0377541, 7);
  });
  it("both log-probs fall, but rejected falls more: margin 1.2, loss 0.263282", () => {
    const d = dpo({ piChosen: -33, piRejected: -45, refChosen: -30, refRejected: -30, beta: 0.1 });
    expect(d.rewardChosen).toBeCloseTo(-0.3, 12);
    expect(d.rewardRejected).toBeCloseTo(-1.5, 12);
    expect(d.loss).toBeCloseTo(0.263282, 6);
  });
  it("wrong order: margin −1, loss 1.313262, weight 0.731059", () => {
    const d = dpo({ piChosen: -35, piRejected: -25, refChosen: -30, refRejected: -30, beta: 0.1 });
    expect(d.loss).toBeCloseTo(1.313262, 6);
    expect(d.weight).toBeCloseTo(0.731059, 6);
    expect(d.prob).toBeCloseTo(0.268941, 6);
  });
  it("matches finite differences of the loss", () => {
    const p = { piChosen: -27, piRejected: -31, refChosen: -30, refRejected: -29, beta: 0.3 };
    const eps = 1e-6;
    const num = (dpo({ ...p, piChosen: p.piChosen + eps }).loss - dpo({ ...p, piChosen: p.piChosen - eps }).loss) / (2 * eps);
    expect(dpo(p).gradChosen).toBeCloseTo(num, 6);
  });
  it("stable for huge margins", () => {
    expect(softplus(-1000)).toBe(0);
    expect(softplus(1000)).toBe(1000);
    expect(sigmoid(-1000)).toBe(0);
    expect(sigmoid(1000)).toBe(1);
  });
  it("loss curve is decreasing and passes log 2 at 0", () => {
    const c = lossCurve(-4, 4, 9);
    expect(c[4][0]).toBe(0);
    expect(c[4][1]).toBeCloseTo(Math.log(2), 12);
    for (let i = 1; i < c.length; i++) expect(c[i][1]).toBeLessThan(c[i - 1][1]);
  });
});

describe("formatting", () => {
  it("formats bytes and counts", () => {
    expect(fmtGB(107.84e9)).toBe("108 GB");
    expect(fmtGB(14.12e9)).toBe("14.1 GB");
    expect(fmtGB(0.64e9)).toBe("0.64 GB");
    expect(fmtGB(80e6)).toBe("80 MB");
    expect(fmtCount(39_976_960)).toBe("40M");
    expect(fmtCount(6.74e9)).toBe("6.74B");
  });
});
