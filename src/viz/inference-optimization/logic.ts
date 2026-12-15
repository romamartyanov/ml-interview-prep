// Pure maths for the inference-optimization visualisations. No React, no strings: unit-tested in logic.test.ts.

export const GiB = 1024 ** 3;

// ---------------- decode speed calculator (roofline) ----------------

/** Peak numbers from NVIDIA datasheets. flops = dense bf16 tensor-core FLOP/s (no sparsity). */
export interface Gpu { memGiB: number; bw: number; flops: number }
export const GPUS: Record<string, Gpu> = {
  a100: { memGiB: 80, bw: 2.039e12, flops: 312e12 }, // A100 80GB SXM
  h100: { memGiB: 80, bw: 3.35e12, flops: 989e12 }, // H100 SXM: 1,979 TFLOPS listed with sparsity → 989 dense
  l4: { memGiB: 24, bw: 0.3e12, flops: 121e12 }, // L4: 242 listed with sparsity → 121 dense
  rtx4090: { memGiB: 24, bw: 1.008e12, flops: 165e12 }, // RTX 4090: fp16/bf16 tensor with fp32 accumulate, dense
};

/** Decoder shape. qHeads matter for attention FLOPs, kvHeads for cache bytes. */
export interface Llm { params: number; layers: number; qHeads: number; kvHeads: number; headDim: number }
export const MODELS: Record<string, Llm> = {
  "3b": { params: 3.2e9, layers: 28, qHeads: 24, kvHeads: 8, headDim: 128 }, // Llama 3.2 3B shape
  "8b": { params: 8e9, layers: 32, qHeads: 32, kvHeads: 8, headDim: 128 }, // Llama 3 8B shape
  "70b": { params: 70e9, layers: 80, qHeads: 64, kvHeads: 8, headDim: 128 }, // Llama 3 70B shape
};

export const kvBytesPerToken = (m: Llm, kvBytes: number) => 2 * m.layers * m.kvHeads * m.headDim * kvBytes;

/** FLOPs to produce one token at context `ctx`: 2 per weight (multiply + add) + attention over the cache
 *  (q·K and p·V: 2 × 2 FLOPs per query head, per cached position, per head dimension, per layer). */
export const flopsPerToken = (m: Llm, ctx: number) => 2 * m.params + 4 * m.layers * m.qHeads * m.headDim * ctx;

export interface DecodeInput {
  gpu: Gpu;
  model: Llm;
  wBytes: number; // bytes per weight: 2 bf16, 1 fp8/int8, 0.5 int4 (scales ignored)
  kvBytes: number; // bytes per cached number
  batch: number; // sequences decoded together in one step
  ctx: number; // tokens already in each sequence's cache
  overheadShare?: number; // part of GPU memory kept for CUDA context, activations, buffers
}

/** One decode step for the whole batch, as a roofline estimate: the step takes at least the time to read
 *  every byte it needs (weights once + each sequence's cache) and at least the time to do its FLOPs. */
export function decodeStep(p: DecodeInput) {
  const { gpu, model, batch, ctx } = p;
  const weights = model.params * p.wBytes;
  const kvSeq = kvBytesPerToken(model, p.kvBytes) * ctx;
  const kv = kvSeq * batch;
  const budget = gpu.memGiB * GiB * (1 - (p.overheadShare ?? 0.1));
  const maxBatch = weights > budget ? 0 : Math.floor((budget - weights) / kvSeq);
  const bytes = weights + kv;
  const flops = batch * flopsPerToken(model, ctx);
  const tMem = bytes / gpu.bw;
  const tComp = flops / gpu.flops;
  const t = Math.max(tMem, tComp);
  return {
    weights, kvSeq, kv, budget, maxBatch, fits: weights + kv <= budget,
    bytes, flops, intensity: flops / bytes, ridge: gpu.flops / gpu.bw,
    tMem, tComp, t, bound: (tComp > tMem ? "compute" : "memory") as "compute" | "memory",
    perSeq: 1 / t, total: batch / t,
  };
}

/** Batch size where compute time catches up with memory time. Infinity if the cache grows faster than
 *  the maths, so the step stays memory-bound at any batch. */
export function crossoverBatch(p: Omit<DecodeInput, "batch">): number {
  const weights = p.model.params * p.wBytes;
  const kvSeq = kvBytesPerToken(p.model, p.kvBytes) * p.ctx;
  // B · f / F = (W + B · kvSeq) / BW  →  B = (W / BW) / (f / F − kvSeq / BW)
  const denom = flopsPerToken(p.model, p.ctx) / p.gpu.flops - kvSeq / p.gpu.bw;
  return denom <= 0 ? Infinity : weights / p.gpu.bw / denom;
}

// ---------------- KV memory allocation simulator ----------------

/** A request in the toy trace. Lengths in tokens. max = prompt + max_new_tokens, what a contiguous engine reserves. */
export interface Req { arrive: number; prompt: number; final: number; max: number }

export const TRACE: Req[] = [
  { arrive: 0, prompt: 8, final: 24, max: 160 },
  { arrive: 0, prompt: 32, final: 56, max: 160 },
  { arrive: 1, prompt: 56, final: 72, max: 96 },
  { arrive: 2, prompt: 16, final: 40, max: 128 },
  { arrive: 3, prompt: 32, final: 64, max: 96 },
  { arrive: 4, prompt: 24, final: 48, max: 128 },
  { arrive: 5, prompt: 32, final: 48, max: 128 },
  { arrive: 6, prompt: 64, final: 104, max: 128 },
];

export type AllocMode = "contig" | "paged";
export interface SimOptions { mode: AllocMode; slots: number; blockSize: number; growth: number; maxTicks?: number }

/** What one memory slot (one token's K and V) holds. */
export type SlotKind = "free" | "used" | "reserved" | "internal";
export interface Slot { owner: number; kind: SlotKind }

export type SimEvent =
  | { kind: "admit"; r: number; len: number }
  | { kind: "finish"; r: number }
  | { kind: "wait"; r: number; need: number; free: number; gap: number }
  | { kind: "preempt"; r: number };

export interface Frame {
  t: number;
  map: Slot[];
  lens: number[]; // current length per request (0 = not started)
  status: ("future" | "waiting" | "running" | "done")[];
  events: SimEvent[];
  used: number; reserved: number; internal: number; free: number;
  running: number; waiting: number; done: number; preemptions: number;
}

interface Seq { r: number; len: number; start: number; blocks: number[]; finished: boolean }

const ceilDiv = (a: number, b: number) => Math.ceil(a / b);

/** Largest run of free slots and its start (first fit = lowest start of a run long enough). */
function firstFit(owner: Int32Array, need: number) {
  let best = 0, runStart = -1, fit = -1;
  for (let i = 0; i <= owner.length; i++) {
    const isFree = i < owner.length && owner[i] < 0;
    if (isFree && runStart < 0) runStart = i;
    if (!isFree && runStart >= 0) {
      const len = i - runStart;
      if (len > best) best = len;
      if (fit < 0 && len >= need) fit = runStart;
      runStart = -1;
    }
  }
  return { fit, gap: best };
}

/**
 * Tick-by-tick simulation. Each tick: (1) free requests that finished last tick; (2) every running request
 * grows by `growth` tokens (one "decode chunk"), up to its final length; (3) requests that reached it are
 * marked finished (their memory is freed next tick); (4) new arrivals join the queue; (5) the queue is admitted
 * first-come first-served while memory allows (no skipping: head-of-line blocking).
 * contig: each request reserves `max` contiguous slots, first fit. paged: fixed blocks from a free list, taken
 * only when needed; if no block is free, the newest running request is preempted (recompute: its blocks are
 * freed and it goes back to the front of the queue, keeping its tokens to re-prefill later).
 */
export function simulate(reqs: Req[], o: SimOptions): Frame[] {
  const nBlocks = Math.floor(o.slots / o.blockSize);
  const owner = new Int32Array(o.slots).fill(-1); // contig only
  let freeBlocks = Array.from({ length: nBlocks }, (_, i) => i);
  const lens = reqs.map(() => 0);
  const status: Frame["status"] = reqs.map(() => "future");
  let running: Seq[] = [];
  const queue: number[] = [];
  const saved = new Map<number, number>(); // preempted request → tokens to re-prefill
  let preemptions = 0;
  const frames: Frame[] = [];
  const maxTicks = o.maxTicks ?? 60;

  const release = (s: Seq) => {
    if (o.mode === "contig") owner.fill(-1, s.start, s.start + reqs[s.r].max);
    else freeBlocks.push(...s.blocks);
    s.blocks = [];
  };

  for (let t = 0; t < maxTicks; t++) {
    const events: SimEvent[] = [];
    // 1. free last tick's finished requests
    for (const s of running) if (s.finished) { release(s); status[s.r] = "done"; }
    running = running.filter((s) => !s.finished);
    // 2. grow
    for (let i = 0; i < running.length; i++) {
      const s = running[i];
      const target = Math.min(reqs[s.r].final, s.len + o.growth);
      if (o.mode === "paged") {
        let need = ceilDiv(target, o.blockSize) - s.blocks.length;
        while (need > 0 && freeBlocks.length === 0) {
          const victim = running[running.length - 1]; // newest admitted
          release(victim);
          saved.set(victim.r, victim.len);
          status[victim.r] = "waiting";
          queue.unshift(victim.r);
          events.push({ kind: "preempt", r: victim.r });
          preemptions++;
          running.pop();
          if (victim === s) break;
        }
        if (!running.includes(s)) break; // s itself was preempted; later ones are gone too
        while (need > 0) { s.blocks.push(freeBlocks.shift()!); need--; }
      }
      s.len = target;
      lens[s.r] = s.len;
    }
    // 3. finished
    for (const s of running) if (s.len >= reqs[s.r].final && !s.finished) { s.finished = true; events.push({ kind: "finish", r: s.r }); }
    // 4. arrivals
    reqs.forEach((q, r) => { if (q.arrive === t) { queue.push(r); status[r] = "waiting"; } });
    // 5. admit FCFS
    while (queue.length) {
      const r = queue[0];
      const len = saved.get(r) ?? reqs[r].prompt;
      if (o.mode === "contig") {
        const { fit, gap } = firstFit(owner, reqs[r].max);
        if (fit < 0) {
          let free = 0; owner.forEach((x) => { if (x < 0) free++; });
          events.push({ kind: "wait", r, need: reqs[r].max, free, gap });
          break;
        }
        owner.fill(r, fit, fit + reqs[r].max);
        running.push({ r, len, start: fit, blocks: [], finished: false });
      } else {
        const need = ceilDiv(len, o.blockSize);
        if (need > freeBlocks.length) {
          events.push({ kind: "wait", r, need: need * o.blockSize, free: freeBlocks.length * o.blockSize, gap: freeBlocks.length * o.blockSize });
          break;
        }
        running.push({ r, len, start: -1, blocks: freeBlocks.splice(0, need), finished: false });
      }
      queue.shift();
      saved.delete(r);
      lens[r] = len;
      status[r] = "running";
      events.push({ kind: "admit", r, len });
    }

    // memory map
    const map: Slot[] = Array.from({ length: o.slots }, () => ({ owner: -1, kind: "free" as SlotKind }));
    for (const s of running) {
      const q = reqs[s.r];
      if (o.mode === "contig") {
        for (let j = 0; j < q.max; j++) map[s.start + j] = { owner: s.r, kind: j < s.len ? "used" : j < q.final ? "reserved" : "internal" };
      } else {
        s.blocks.forEach((b, bi) => {
          for (let j = 0; j < o.blockSize; j++) {
            const pos = bi * o.blockSize + j;
            map[b * o.blockSize + j] = { owner: s.r, kind: pos < s.len ? "used" : "internal" };
          }
        });
      }
    }
    const count = (k: SlotKind) => map.filter((x) => x.kind === k).length;
    frames.push({
      t, map, lens: [...lens], status: [...status], events,
      used: count("used"), reserved: count("reserved"), internal: count("internal"), free: count("free"),
      running: running.length, waiting: queue.length, done: status.filter((x) => x === "done").length, preemptions,
    });
    if (status.every((x) => x === "done")) break;
  }
  return frames;
}

/** Share of allocated slots that hold real tokens, averaged over the frames where something is allocated. */
export function avgEfficiency(frames: Frame[]): number {
  const xs = frames.filter((f) => f.used + f.reserved + f.internal > 0).map((f) => f.used / (f.used + f.reserved + f.internal));
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 1;
}
