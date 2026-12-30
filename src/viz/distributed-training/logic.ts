// Pure maths for the distributed-training visualisations. No React, no strings: unit-tested in logic.test.ts.
//
// Sources for the formulas:
// - ZeRO (Rajbhandari et al., arXiv 1910.02054): 16 bytes per parameter with mixed-precision Adam, the per-GPU memory of
//   stages 1–3, and the DP traffic (2Ψ for DDP / ZeRO-1 / ZeRO-2, 3Ψ for ZeRO-3).
// - Megatron-LM (Shoeybi et al., arXiv 1909.08053): tensor parallelism, 2 all-reduces in the forward and 2 in the backward
//   of every transformer layer.
// - Korthikanti et al. (arXiv 2205.05198): activation memory per layer s·b·h·(34 + 5·a·s/h) bytes, its versions with
//   tensor and sequence parallelism, and the first pipeline stage holding p micro-batches with 1F1B.
// - GPipe (arXiv 1811.06965), 1F1B and the interleaved schedule (Narayanan et al., arXiv 2104.04473): pipeline bubbles.

/** Bytes in a GB. The whole planner uses decimal GB (10⁹ bytes), like the ZeRO paper's arithmetic. */
export const GB = 1e9;

// ---------------- hardware and run assumptions (rough, labelled in the UI) ----------------

/** H100 SXM memory. Used as 80 × 10⁹ bytes, slightly below the real ~85 × 10⁹, so the line is a little conservative. */
export const GPU_MEM = 80 * GB;
/** Fixed reserve for the CUDA context, communication buffers, temporary buffers and allocator fragmentation. An assumption. */
export const RESERVE = 6 * GB;
export const GPUS_PER_NODE = 8;
/** Effective NVLink bandwidth per GPU for collectives. H100 NVLink is ~900 GB/s counting both directions; we assume ~400 usable. */
export const NVLINK_BW = 400 * GB;
/** Network (InfiniBand) bandwidth per GPU between nodes, ~400 Gb/s ≈ 50 GB/s, at best. */
export const NET_BW = 50 * GB;
/** H100 SXM dense BF16 peak, roughly. */
export const PEAK_FLOPS = 989e12;
/** Assumed share of peak that training reaches (model FLOPs utilisation). */
export const MFU = 0.4;
/** Micro-batches each data-parallel replica runs per optimizer step (gradient accumulation / pipeline micro-batches). */
export const MICRO_BATCHES = 8;

// ---------------- models ----------------

export interface ModelShape {
  params: number; // nominal parameter count Ψ
  layers: number; // L
  hidden: number; // h
  heads: number; // a (query heads)
}

// Nominal sizes so the arithmetic stays round (Llama 2 7B really has 6.74B parameters, 70B has 69B).
// 1.3B: a GPT-style shape (24 layers, h = 2048, 16 heads), as in GPT-Neo 1.3B. 7B / 13B / 70B: Llama 2 shapes.
// 70B uses GQA (8 KV heads); the activation formula ignores it.
export const MODELS: Record<string, ModelShape> = {
  "1.3b": { params: 1.3e9, layers: 24, hidden: 2048, heads: 16 },
  "7b": { params: 7e9, layers: 32, hidden: 4096, heads: 32 },
  "13b": { params: 13e9, layers: 40, hidden: 5120, heads: 40 },
  "70b": { params: 70e9, layers: 80, hidden: 8192, heads: 64 },
};

// ---------------- model states (weights, gradients, optimizer) ----------------

export type ZeroStage = 0 | 1 | 2 | 3;

/** Bytes per parameter with mixed-precision Adam: bf16 weights, bf16 grads, fp32 master weights + Adam m + Adam v. */
export const BYTES = { params: 2, grads: 2, optimizer: 12 } as const;

/**
 * Model-state bytes on one GPU. TP and PP split the model first (Ψ_local = Ψ / (tp·pp), ignoring the small replicated
 * LayerNorms and the embedding), then ZeRO shards over the DP degree:
 * DDP 16Ψ · ZeRO-1 4Ψ + 12Ψ/N · ZeRO-2 2Ψ + 14Ψ/N · ZeRO-3 16Ψ/N.
 */
export function modelStateBytes(params: number, zero: ZeroStage, dp: number, tp = 1, pp = 1) {
  const local = params / (tp * pp);
  const n = Math.max(1, dp);
  const p = (BYTES.params * local) / (zero >= 3 ? n : 1);
  const g = (BYTES.grads * local) / (zero >= 2 ? n : 1);
  const o = (BYTES.optimizer * local) / (zero >= 1 ? n : 1);
  return { local, params: p, grads: g, optimizer: o, total: p + g + o };
}

// ---------------- activations ----------------

export type Schedule = "gpipe" | "1f1b" | "interleaved";

export interface ActInput {
  model: ModelShape;
  seq: number; // s
  micro: number; // b, sequences per micro-batch
  tp: number;
  sp: boolean; // sequence parallelism (only matters when tp > 1)
  checkpointing: boolean; // full activation checkpointing: keep only each layer's input
  flash: boolean; // FlashAttention-style kernel: the s × s attention scores are not stored
  pp: number;
  schedule?: "gpipe" | "1f1b"; // pipeline schedule for the in-flight count (default 1F1B)
  m?: number; // micro-batches per step (default MICRO_BATCHES)
}

/**
 * Activation bytes kept by one layer for one micro-batch, 16-bit, no recomputation (Korthikanti et al., Table 2):
 * - no TP:            s·b·h·(34 + 5·a·s/h)
 * - TP, no SP:        s·b·h·(10 + 24/t + 5·a·s/(h·t))   (LayerNorms, dropouts and the layer input stay replicated)
 * - TP + SP:          s·b·h·(34 + 5·a·s/h) / t
 * The 5·a·s/h part is the s × s attention scores, softmax and its dropout mask; FlashAttention does not store it.
 */
export function layerActBytes(model: ModelShape, seq: number, micro: number, tp: number, sp: boolean, flash: boolean): number {
  const sbh = seq * micro * model.hidden;
  const attn = flash ? 0 : (5 * model.heads * seq) / model.hidden;
  if (tp <= 1) return sbh * (34 + attn);
  if (sp) return (sbh * (34 + attn)) / tp;
  return sbh * (10 + 24 / tp + attn / tp);
}

/** Bytes kept per layer with full checkpointing: the layer input, s·b·h·2 (split over t with sequence parallelism). */
export function layerInputBytes(model: ModelShape, seq: number, micro: number, tp: number, sp: boolean): number {
  return (2 * seq * micro * model.hidden) / (tp > 1 && sp ? tp : 1);
}

/**
 * Activation memory on the busiest GPU (the first pipeline stage).
 * Layers per stage = ceil(L/p). Micro-batches in flight on stage 1: 1 without PP, min(p, m) with 1F1B, m with GPipe.
 * Without checkpointing every in-flight micro-batch keeps all its layers' activations. With full checkpointing it keeps
 * only each layer's input, plus one layer's full activations while that layer is recomputed in the backward pass.
 */
export function activationBytes(a: ActInput) {
  const m = a.m ?? MICRO_BATCHES;
  const perLayer = layerActBytes(a.model, a.seq, a.micro, a.tp, a.sp, a.flash);
  const perLayerInput = layerInputBytes(a.model, a.seq, a.micro, a.tp, a.sp);
  const layersPerStage = Math.ceil(a.model.layers / Math.max(1, a.pp));
  const inFlight = a.pp <= 1 ? 1 : a.schedule === "gpipe" ? m : Math.min(a.pp, m);
  const stored = inFlight * layersPerStage * (a.checkpointing ? perLayerInput : perLayer);
  const working = a.checkpointing ? perLayer : 0;
  return { perLayer, perLayerInput, layersPerStage, inFlight, stored, working, total: stored + working };
}

// ---------------- communication ----------------

export type Link = "nvlink" | "net";

/** Bytes each GPU sends in a ring all-reduce of S bytes over N GPUs: 2(N−1)/N × S (reduce-scatter + all-gather). */
export const ringAllReduceBytes = (size: number, n: number) => (n <= 1 ? 0 : (2 * (n - 1) * size) / n);

export interface CommInput {
  model: ModelShape;
  zero: ZeroStage;
  dp: number;
  tp: number;
  pp: number;
  seq: number;
  micro: number;
  checkpointing: boolean;
  m?: number;
  gpusPerNode?: number;
}

/**
 * Bytes one GPU sends per optimizer step, by kind, with the link each one uses.
 * Rank order TP → DP → PP (TP neighbours are adjacent GPUs, as in Megatron-LM's default), so a group stays inside one
 * node when stride × size ≤ GPUs per node: TP if t ≤ 8, DP if t·N ≤ 8, PP only if the whole job fits in one node.
 * - DP, per forward-backward pass (the ZeRO paper's accounting): 2 passes over the bf16 model, 2(N−1)/N × 2Ψ_local bytes,
 *   for DDP / ZeRO-1 / ZeRO-2 (reduce-scatter + all-gather); 3 passes for ZeRO-3 (weights gathered for forward and again
 *   for backward, gradients reduce-scattered), i.e. 1.5×.
 *   Per optimizer step with m accumulated micro-batches (default DeepSpeed / FSDP behaviour): DDP (no_sync) and ZeRO-1
 *   sync once per step (2 passes); ZeRO-2 reduce-scatters its gradient shard after every micro-batch and all-gathers the
 *   updated weights once (m + 1 passes); ZeRO-3 repeats all 3 passes for every micro-batch (3m).
 * - TP: 2 all-reduces forward + 2 backward per layer (+2 more when checkpointing recomputes the forward), each of the
 *   b·s·h bf16 activations: per layer per micro-batch (4 or 6) × 2(t−1)/t × b·s·h·2 bytes.
 * - PP: an inner stage sends its output activations forward and a gradient of the same size backward, b·s·h·2 bytes
 *   each, per micro-batch, split over the t TP ranks (Megatron's scatter/gather trick).
 */
export function commPerStep(c: CommInput) {
  const m = c.m ?? MICRO_BATCHES;
  const gpn = c.gpusPerNode ?? GPUS_PER_NODE;
  const { local } = modelStateBytes(c.model.params, c.zero, c.dp, c.tp, c.pp);
  const pass = c.dp > 1 ? ((c.dp - 1) * BYTES.grads * local) / c.dp : 0; // one ring pass over the bf16 model shard
  const dpPerPass = (c.zero === 3 ? 3 : 2) * pass; // one forward-backward, as the ZeRO paper counts it
  const dp = (c.zero === 3 ? 3 * m : c.zero === 2 ? m + 1 : 2) * pass; // per optimizer step
  const act = c.micro * c.seq * c.model.hidden * 2; // one micro-batch of bf16 activations, b·s·h·2 bytes
  const layersPerStage = Math.ceil(c.model.layers / Math.max(1, c.pp));
  const tpAllReduces = 4 + (c.checkpointing ? 2 : 0);
  const tpPerLayer = tpAllReduces * ringAllReduceBytes(act, c.tp);
  const tp = tpPerLayer * layersPerStage * m;
  const pp = c.pp > 1 ? (2 * act * m) / c.tp : 0;
  const link = {
    tp: (c.tp <= gpn ? "nvlink" : "net") as Link,
    dp: (c.tp * c.dp <= gpn ? "nvlink" : "net") as Link,
    pp: (c.tp * c.dp * c.pp <= gpn ? "nvlink" : "net") as Link,
  };
  const bw = (l: Link) => (l === "nvlink" ? NVLINK_BW : NET_BW);
  return {
    dp, dpPerPass, tp, pp, tpPerLayer, tpAllReduces, act, m,
    link,
    time: { dp: dp / bw(link.dp), tp: tp / bw(link.tp), pp: pp / bw(link.pp) },
  };
}

/** Compute time per step on one GPU: 6Ψ FLOPs per token (8Ψ with full checkpointing), split over t·p GPUs, at MFU × peak. */
export function computeSeconds(model: ModelShape, tp: number, pp: number, seq: number, micro: number, checkpointing: boolean, m = MICRO_BATCHES) {
  const tokens = m * micro * seq; // tokens per data-parallel replica per step
  const flops = ((checkpointing ? 8 : 6) * model.params * tokens) / (tp * pp);
  return flops / (PEAK_FLOPS * MFU);
}

// ---------------- the whole plan ----------------

export interface PlanInput {
  model: ModelShape;
  gpus: number;
  zero: ZeroStage;
  tp: number;
  pp: number;
  seq: number;
  micro: number;
  checkpointing: boolean;
  sp: boolean;
  flash: boolean;
}

export type Warning = "invalid" | "tpCross" | "layers" | "heads" | "spNoTp" | "zeroPp" | "noFit";

/** Planner warnings, most serious first. "invalid" means TP × PP does not divide the GPU count (no whole DP degree). */
export function planWarnings(p: PlanInput, total?: number): Warning[] {
  const w: Warning[] = [];
  if (p.tp * p.pp > p.gpus || p.gpus % (p.tp * p.pp) !== 0) w.push("invalid");
  if (total !== undefined && total > GPU_MEM) w.push("noFit");
  if (p.tp > GPUS_PER_NODE) w.push("tpCross");
  if (p.model.layers % p.pp !== 0) w.push("layers");
  if (p.model.heads % p.tp !== 0) w.push("heads");
  if (p.sp && p.tp === 1) w.push("spNoTp");
  if (p.zero >= 2 && p.pp > 1) w.push("zeroPp");
  return w;
}

export const fits = (bytes: number, mem = GPU_MEM) => bytes <= mem;

/** Everything the planner shows. Returns null parts when the layout is invalid (no whole DP degree). */
export function plan(p: PlanInput) {
  const valid = p.tp * p.pp <= p.gpus && p.gpus % (p.tp * p.pp) === 0;
  if (!valid) return { valid: false as const, dp: p.gpus / (p.tp * p.pp), warnings: planWarnings(p) };
  const dp = p.gpus / (p.tp * p.pp);
  const states = modelStateBytes(p.model.params, p.zero, dp, p.tp, p.pp);
  const act = activationBytes({ model: p.model, seq: p.seq, micro: p.micro, tp: p.tp, sp: p.sp, checkpointing: p.checkpointing, flash: p.flash, pp: p.pp });
  const total = states.total + act.total + RESERVE;
  const comm = commPerStep({ model: p.model, zero: p.zero, dp, tp: p.tp, pp: p.pp, seq: p.seq, micro: p.micro, checkpointing: p.checkpointing });
  const compute = computeSeconds(p.model, p.tp, p.pp, p.seq, p.micro, p.checkpointing);
  const bubble = p.pp > 1 ? bubbleClosedForm(p.pp, MICRO_BATCHES, "1f1b") : 0;
  const globalSeqs = dp * MICRO_BATCHES * p.micro;
  return {
    valid: true as const, dp, states, act, reserve: RESERVE, total, fits: fits(total), comm, compute, bubble,
    globalSeqs, globalTokens: globalSeqs * p.seq, warnings: planWarnings(p, total),
  };
}

/** Smallest GPU count from `options` at which the plan is valid and fits (other settings unchanged), or null. */
export function minGpusToFit(p: PlanInput, options: readonly number[]): number | null {
  for (const g of [...options].sort((a, b) => a - b)) {
    const r = plan({ ...p, gpus: g });
    if (r.valid && r.fits) return g;
  }
  return null;
}

// ---------------- pipeline schedules ----------------

export interface PipeOp {
  stage: number; // device (GPU) index, 0-based
  kind: "F" | "B";
  mb: number; // micro-batch, 0-based
  chunk: number; // model chunk on this device (always 0 unless interleaved)
  start: number;
  end: number;
}

type Planned = Omit<PipeOp, "start" | "end">;

/** Interleaved schedules process micro-batches in groups of p, so m must be a multiple of p (Megatron-LM's rule). */
export const interleavedM = (p: number, m: number) => Math.max(p, Math.floor(m / p) * p);

/** The order in which each device runs its forward and backward passes. */
export function stageOrders(p: number, m: number, sched: Schedule, v = 2): Planned[][] {
  const orders: Planned[][] = [];
  for (let i = 0; i < p; i++) {
    const o: Planned[] = [];
    const F = (mb: number, chunk = 0) => o.push({ stage: i, kind: "F", mb, chunk });
    const B = (mb: number, chunk = 0) => o.push({ stage: i, kind: "B", mb, chunk });
    if (sched === "gpipe") {
      // all forwards, then all backwards
      for (let j = 0; j < m; j++) F(j);
      for (let j = 0; j < m; j++) B(j);
    } else if (sched === "1f1b") {
      // warm-up forwards, then one forward / one backward, then the remaining backwards (PipeDream-Flush / Megatron)
      const warm = Math.min(p - i - 1, m);
      for (let j = 0; j < warm; j++) F(j);
      for (let j = 0; j < m - warm; j++) { F(warm + j); B(j); }
      for (let j = m - warm; j < m; j++) B(j);
    } else {
      // Megatron-LM's interleaved 1F1B: v chunks per device; micro-batches go through chunk 0 in groups of p, then chunk 1…
      if (m % p !== 0) throw new Error("interleaved schedule needs m to be a multiple of p");
      const total = m * v;
      const warm = Math.min((p - i - 1) * 2 + (v - 1) * p, total);
      const fwd = (k: number) => ({ mb: Math.floor(k / (p * v)) * p + (k % p), chunk: Math.floor((k % (p * v)) / p) });
      const bwd = (k: number) => ({ mb: Math.floor(k / (p * v)) * p + (k % p), chunk: v - 1 - Math.floor((k % (p * v)) / p) });
      for (let k = 0; k < warm; k++) { const f = fwd(k); F(f.mb, f.chunk); }
      for (let k = 0; k < total - warm; k++) { const f = fwd(warm + k); F(f.mb, f.chunk); const b = bwd(k); B(b.mb, b.chunk); }
      for (let k = total - warm; k < total; k++) { const b = bwd(k); B(b.mb, b.chunk); }
    }
    orders.push(o);
  }
  return orders;
}

/**
 * Run the per-device orders as early as dependencies allow. Communication is free. Forward of a micro-batch on one
 * (virtual) stage takes tf, backward tb (per chunk: tf/v and tb/v). Dependencies:
 * F on virtual stage k waits for F on k−1; B on k waits for B on k+1; B on the last virtual stage waits for its F.
 * Virtual stage of chunk c on device i = c·p + i.
 */
export function simulate(orders: Planned[][], p: number, v: number, tf = 1, tb = 2): PipeOp[] {
  const V = p * v;
  const done = new Map<string, number>(); // "F|B:virtualStage:mb" → end time
  const key = (kind: string, vs: number, mb: number) => `${kind}:${vs}:${mb}`;
  const next = orders.map(() => 0);
  const free = orders.map(() => 0);
  const out: PipeOp[] = [];
  let left = orders.reduce((s, o) => s + o.length, 0);
  while (left > 0) {
    let progressed = false;
    for (let i = 0; i < orders.length; i++) {
      // run as many ops of this device as are ready
      for (;;) {
        const op = orders[i][next[i]];
        if (!op) break;
        const vs = op.chunk * p + op.stage;
        const dep = op.kind === "F"
          ? (vs === 0 ? 0 : done.get(key("F", vs - 1, op.mb)))
          : (vs === V - 1 ? done.get(key("F", vs, op.mb)) : done.get(key("B", vs + 1, op.mb)));
        if (dep === undefined) break;
        const start = Math.max(free[i], dep);
        const end = start + (op.kind === "F" ? tf : tb) / v;
        out.push({ ...op, start, end });
        done.set(key(op.kind, vs, op.mb), end);
        free[i] = end;
        next[i]++;
        left--;
        progressed = true;
      }
    }
    if (!progressed) throw new Error("pipeline schedule deadlocked");
  }
  return out;
}

/** Closed-form bubble as a share of the total time: (p−1)/(m+p−1); interleaved with v chunks (p−1)/(v·m+p−1). */
export function bubbleClosedForm(p: number, m: number, sched: Schedule, v = 2): number {
  const vv = sched === "interleaved" ? v : 1;
  return (p - 1) / (vv * m + p - 1);
}

/** Same bubble relative to the ideal compute time: (p−1)/m, or (p−1)/(v·m) interleaved. */
export function bubbleOverIdeal(p: number, m: number, sched: Schedule, v = 2): number {
  return (p - 1) / ((sched === "interleaved" ? v : 1) * m);
}

/**
 * Activations held over time on one device: a micro-batch (chunk) holds its activations from the start of its forward
 * to the end of its backward. Counted in micro-batches of the whole stage (a chunk counts 1/v). Returns change points.
 */
export function inFlightSeries(ops: PipeOp[], stage: number, v: number): { t: number; n: number }[] {
  const ev: [number, number][] = [];
  for (const o of ops) if (o.stage === stage) ev.push(o.kind === "F" ? [o.start, 1 / v] : [o.end, -1 / v]);
  // frees before allocations at the same instant
  ev.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const out: { t: number; n: number }[] = [{ t: 0, n: 0 }];
  let n = 0;
  for (const [t, d] of ev) {
    n = Math.round((n + d) * 1e9) / 1e9;
    if (out[out.length - 1].t === t) out[out.length - 1].n = n;
    else out.push({ t, n });
  }
  return out;
}

export function pipelineSchedule(p: number, mIn: number, sched: Schedule, v = 2, tf = 1, tb = 2) {
  const vv = sched === "interleaved" ? v : 1;
  const m = sched === "interleaved" ? interleavedM(p, mIn) : mIn;
  const ops = simulate(stageOrders(p, m, sched, vv), p, vv, tf, tb);
  const makespan = Math.max(...ops.map((o) => o.end));
  const busyPerStage = m * (tf + tb);
  const busy = Array.from({ length: p }, (_, i) => ops.filter((o) => o.stage === i).reduce((s, o) => s + o.end - o.start, 0));
  const bubble = 1 - busy.reduce((a, b) => a + b, 0) / (p * makespan);
  const series = Array.from({ length: p }, (_, i) => inFlightSeries(ops, i, vv));
  const peak = series.map((s) => Math.max(...s.map((x) => x.n)));
  return {
    p, m, v: vv, sched, ops, makespan, ideal: busyPerStage, bubble,
    closedForm: bubbleClosedForm(p, m, sched, vv), overIdeal: bubbleOverIdeal(p, m, sched, vv),
    series, peak,
  };
}

// ---------------- formatting (numbers only; words come from the i18n table) ----------------

/** Up to 2 decimals, trailing zeros trimmed; whole numbers from 100 up. 26.25 → "26.25", 38.50 → "38.5". */
export function num(x: number): string {
  if (Math.abs(x) >= 100) return String(Math.round(x));
  return String(Math.round(x * 100) / 100);
}

/** Bytes as GB (or MB below 1 GB). */
export function fmtBytes(b: number): string {
  if (b >= 0.995 * GB) return `${num(b / GB)} GB`;
  if (b >= 1e6) return `${b >= 1e8 ? Math.round(b / 1e6) : Math.round(b / 1e5) / 10} MB`;
  return `${Math.round(b / 1e3)} KB`;
}
