// Pure maths for the CNN-architectures visualisations: a block calculator (params, MACs, activation memory and
// arithmetic intensity per layer), EfficientNet compound scaling, and a toy deep network that shows how gradients
// travel through plain and residual stacks. No React here. Everything is deterministic.

// ======================================================================================
// 1. Block calculator
// ======================================================================================

export type BlockType = "plain" | "basic" | "bottleneck" | "inverted" | "convnext";
export const BLOCKS: BlockType[] = ["plain", "basic", "bottleneck", "inverted", "convnext"];

export interface BlockCfg {
  type: BlockType;
  /** channels at the block input (and output: every block here keeps the width) */
  c: number;
  h: number;
  w: number;
  /** stride of the spatial conv (ConvNeXt blocks are always stride 1: the network downsamples between stages) */
  stride: 1 | 2;
  /** expansion ratio t of the inverted residual (MobileNetV2 uses 6) */
  t: number;
  se: boolean;
  /** SE reduction ratio: the squeeze FC has round(C_se / r) units */
  r: number;
  /** bytes per number: 4 for fp32, 2 for fp16 */
  bytes: number;
}

/** conv = dense k×k conv, dw = depthwise (groups = channels), pw = 1×1 conv, fc = SE fully connected layer,
 *  pool = global average pool, scale = SE channel scaling, add = residual addition. */
export type LayerKind = "conv" | "dw" | "pw" | "fc" | "pool" | "scale" | "add";

export interface LayerRow {
  /** stable key used for i18n names: "conv1", "expand", "dw", "proj", "short", "se_pool", "se_fc1", "se_fc2", "se_scale", "add" … */
  id: string;
  kind: LayerKind;
  /** branch the row belongs to: main path, shortcut (projection) or SE side branch */
  branch: "main" | "short" | "se" | "merge";
  k: number;
  groups: number;
  stride: number;
  cin: number;
  cout: number;
  hIn: number;
  wIn: number;
  hOut: number;
  wOut: number;
  /** weights without bias: k²·(C_in/g)·C_out (FC: C_in·C_out) */
  weights: number;
  /** bias terms (only where no norm follows: ConvNeXt's layers, SE FCs) */
  bias: number;
  /** weights + bias */
  params: number;
  /** multiply-adds = weights · H_out·W_out (0 for element-wise rows) */
  macs: number;
  /** floating-point operations: 2·MACs (+ bias adds ignored); element-wise rows count one op per element they touch */
  flops: number;
  inBytes: number;
  outBytes: number;
  weightBytes: number;
  /** weights + input(s) + output, each read or written once (no fusion, no cache reuse between layers) */
  bytesMoved: number;
  /** flops / bytesMoved */
  intensity: number;
  /** activation shape after the layer, for labels */
  actAfter: "relu" | "relu6" | "gelu" | "sigmoid" | "none";
  norm: "bn" | "ln" | "none";
}

export interface BlockResult {
  cfg: BlockCfg;
  rows: LayerRow[];
  hOut: number;
  wOut: number;
  /** does the block have a skip connection, and is it an identity or a 1×1 projection? */
  skip: "none" | "identity" | "projection";
  /** width inside the block: mid channels of the bottleneck, t·C of the inverted residual, 4C of ConvNeXt */
  inner: number;
  /** SE squeeze width (0 without SE) and the channel count it works on */
  seSqueeze: number;
  seOn: number;
  totals: {
    weights: number;
    bias: number;
    /** conv + FC params (weights + bias) */
    params: number;
    /** learnable norm params (BN or LN γ, β: 2·C each) plus ConvNeXt's layer scale (C) */
    normParams: number;
    /** BN running mean and variance (2·C per BN): stored, not learned */
    bnBuffers: number;
    macs: number;
    flops: number;
    bytesMoved: number;
    intensity: number;
    /** sum of every row's output: roughly what training keeps for the backward pass (norm and activation outputs not counted) */
    actTotal: number;
    /** largest set of tensors alive at the same time in an inference pass, running the rows in order */
    actPeak: number;
    /** the block input, for comparison */
    inputBytes: number;
  };
}

/** Output size of a k×k conv with "same" padding (k−1)/2 and the given stride: floor((n − 1) / s) + 1. */
export const outLen = (n: number, stride: number) => Math.floor((n - 1) / stride) + 1;

/** Squeeze width of an SE module on `ch` channels with reduction r. */
export const seWidth = (ch: number, r: number) => Math.max(1, Math.round(ch / r));

interface Spec {
  id: string; kind: LayerKind; branch: LayerRow["branch"]; k: number; groups: number; stride: number; cin: number; cout: number;
  bias: boolean; actAfter: LayerRow["actAfter"]; norm: LayerRow["norm"];
  /** tensors read (ids) and the tensor written (id) — used for the peak-memory walk */
  reads: string[]; writes: string;
}

/** One row from a spec, given the input spatial size. */
function makeRow(s: Spec, hIn: number, wIn: number, bytes: number, extraInBytes = 0): LayerRow {
  let hOut = hIn, wOut = wIn, weights = 0, bias = 0, macs = 0, flops = 0;
  const inElems = s.cin * hIn * wIn;
  if (s.kind === "conv" || s.kind === "dw" || s.kind === "pw") {
    hOut = outLen(hIn, s.stride); wOut = outLen(wIn, s.stride);
    weights = s.k * s.k * (s.cin / s.groups) * s.cout;
    bias = s.bias ? s.cout : 0;
    macs = weights * hOut * wOut;
    flops = 2 * macs;
  } else if (s.kind === "fc") {
    hOut = 1; wOut = 1;
    weights = s.cin * s.cout;
    bias = s.bias ? s.cout : 0;
    macs = weights;
    flops = 2 * macs;
  } else if (s.kind === "pool") {
    hOut = 1; wOut = 1;
    flops = inElems; // one add per input number (the divide is negligible)
  } else {
    flops = s.cout * hOut * wOut; // scale: one multiply per number; add: one add per number
  }
  const outBytes = s.cout * hOut * wOut * bytes;
  const inBytes = inElems * bytes + extraInBytes;
  const weightBytes = (weights + bias) * bytes;
  const bytesMoved = weightBytes + inBytes + outBytes;
  return {
    id: s.id, kind: s.kind, branch: s.branch, k: s.k, groups: s.groups, stride: s.stride, cin: s.cin, cout: s.cout,
    hIn, wIn, hOut, wOut, weights, bias, params: weights + bias, macs, flops, inBytes, outBytes, weightBytes, bytesMoved,
    intensity: bytesMoved > 0 ? flops / bytesMoved : 0, actAfter: s.actAfter, norm: s.norm,
  };
}

/**
 * Layers of one block. Conventions (torchvision-style):
 * - plain / basic: 3×3 (stride s) → BN → ReLU → 3×3 → BN (→ + skip) → ReLU. Convs have no bias (BN follows).
 * - bottleneck: 1×1 C→C/4, 3×3 C/4→C/4 (stride s, as in "ResNet v1.5"), 1×1 C/4→C, BN after each, identity skip.
 * - inverted residual: 1×1 C→tC + BN + ReLU6, 3×3 depthwise (stride s) + BN + ReLU6, 1×1 tC→C + BN, NO activation
 *   (linear bottleneck). Skip only when stride is 1 (C_in = C_out here). With t = 1 the expand layer is skipped.
 * - ConvNeXt: 7×7 depthwise (bias) → LayerNorm → 1×1 C→4C (bias) → GELU → 1×1 4C→C (bias) → layer scale → + x.
 * - basic / bottleneck with stride 2 use a 1×1 stride-2 projection + BN on the shortcut.
 * - SE (optional, not offered for ConvNeXt): pool → FC C→C/r → ReLU → FC C/r→C → sigmoid → scale. On the last conv's
 *   output for ResNet-style blocks (as in SE-ResNet), on the depthwise output (t·C channels) for the inverted residual
 *   (as in MobileNetV3 / EfficientNet).
 */
export function blockLayers(cfg: BlockCfg): BlockResult {
  const { type, c: C, h: H, w: W, bytes } = cfg;
  const stride: 1 | 2 = type === "convnext" ? 1 : cfg.stride;
  const t = Math.max(1, Math.round(cfg.t));
  const se = cfg.se && type !== "convnext";
  const specs: Spec[] = [];
  const conv = (id: string, k: number, cin: number, cout: number, o: Partial<Spec> & { reads: string[]; writes: string }): Spec => ({
    id, kind: k === 1 ? "pw" : "conv", branch: "main", k, groups: 1, stride: 1, cin, cout, bias: false, actAfter: "relu", norm: "bn", ...o,
  });

  let inner = C;
  let last = "x"; // id of the current main-path tensor
  let seOn = 0;
  const addSe = (ch: number) => {
    const sq = seWidth(ch, cfg.r);
    seOn = ch;
    specs.push({ id: "se_pool", kind: "pool", branch: "se", k: 0, groups: 1, stride: 1, cin: ch, cout: ch, bias: false, actAfter: "none", norm: "none", reads: [last], writes: "p" });
    specs.push({ id: "se_fc1", kind: "fc", branch: "se", k: 1, groups: 1, stride: 1, cin: ch, cout: sq, bias: true, actAfter: "relu", norm: "none", reads: ["p"], writes: "q" });
    specs.push({ id: "se_fc2", kind: "fc", branch: "se", k: 1, groups: 1, stride: 1, cin: sq, cout: ch, bias: true, actAfter: "sigmoid", norm: "none", reads: ["q"], writes: "g" });
    specs.push({ id: "se_scale", kind: "scale", branch: "se", k: 0, groups: 1, stride: 1, cin: ch, cout: ch, bias: false, actAfter: "none", norm: "none", reads: [last, "g"], writes: "m_se" });
    last = "m_se";
  };

  if (type === "plain" || type === "basic") {
    specs.push(conv("conv1", 3, C, C, { stride, reads: ["x"], writes: "a" }));
    specs.push(conv("conv2", 3, C, C, { actAfter: type === "plain" ? "relu" : "none", reads: ["a"], writes: "b" }));
    last = "b";
    if (se) addSe(C);
  } else if (type === "bottleneck") {
    inner = Math.max(1, Math.round(C / 4));
    specs.push(conv("reduce", 1, C, inner, { reads: ["x"], writes: "a" }));
    specs.push(conv("conv3", 3, inner, inner, { stride, reads: ["a"], writes: "b" }));
    specs.push(conv("expand4", 1, inner, C, { actAfter: "none", reads: ["b"], writes: "c" }));
    last = "c";
    if (se) addSe(C);
  } else if (type === "inverted") {
    inner = t * C;
    if (t > 1) { specs.push(conv("expand", 1, C, inner, { actAfter: "relu6", reads: ["x"], writes: "a" })); last = "a"; }
    specs.push({ ...conv("dw", 3, inner, inner, { stride, actAfter: "relu6", reads: [last], writes: "b" }), kind: "dw", groups: inner });
    last = "b";
    if (se) addSe(inner);
    specs.push(conv("proj", 1, inner, C, { actAfter: "none", reads: [last], writes: "c" }));
    last = "c";
  } else {
    inner = 4 * C;
    specs.push({ ...conv("dw7", 7, C, C, { bias: true, actAfter: "none", norm: "ln", reads: ["x"], writes: "a" }), kind: "dw", groups: C });
    specs.push(conv("pw1", 1, C, inner, { bias: true, actAfter: "gelu", norm: "none", reads: ["a"], writes: "b" }));
    specs.push(conv("pw2", 1, inner, C, { bias: true, actAfter: "none", norm: "none", reads: ["b"], writes: "c" }));
    last = "c";
  }

  let skip: BlockResult["skip"] = "none";
  if (type === "basic" || type === "bottleneck") skip = stride === 1 ? "identity" : "projection";
  if (type === "inverted") skip = stride === 1 ? "identity" : "none";
  if (type === "convnext") skip = "identity";

  if (skip === "projection") {
    specs.push({ ...conv("short", 1, C, C, { stride, actAfter: "none", reads: ["x"], writes: "s" }), branch: "short" });
  }
  if (skip !== "none") {
    const act: LayerRow["actAfter"] = type === "basic" || type === "bottleneck" ? "relu" : "none";
    specs.push({ id: "add", kind: "add", branch: "merge", k: 0, groups: 1, stride: 1, cin: C, cout: C, bias: false, actAfter: act, norm: "none",
      reads: [last, skip === "projection" ? "s" : "x"], writes: "y" });
    last = "y";
  }

  // ---- rows with spatial sizes ----
  const size: Record<string, { ch: number; h: number; w: number }> = { x: { ch: C, h: H, w: W } };
  const rows: LayerRow[] = [];
  for (const s of specs) {
    const src = size[s.reads[0]];
    // element-wise rows with two inputs read both (scale reads the map and the C gate values)
    const extra = s.reads.slice(1).reduce((a, id) => a + size[id].ch * size[id].h * size[id].w * bytes, 0);
    const row = makeRow(s, src.h, src.w, bytes, s.kind === "add" || s.kind === "scale" ? extra : 0);
    rows.push(row);
    size[s.writes] = { ch: s.cout, h: row.hOut, w: row.wOut };
  }

  // ---- peak live memory: walk the rows in order; a tensor is alive from when it is written until its last read ----
  const lastUse: Record<string, number> = {};
  specs.forEach((s, i) => s.reads.forEach((id) => { lastUse[id] = i; }));
  lastUse[last] = specs.length; // the block output stays alive (it feeds the next block)
  const bytesOf = (id: string) => size[id].ch * size[id].h * size[id].w * bytes;
  let peak = bytesOf("x");
  specs.forEach((s, i) => {
    let live = 0;
    for (const id of Object.keys(size)) {
      const born = id === "x" ? -1 : specs.findIndex((q) => q.writes === id);
      if (born <= i && (lastUse[id] ?? -1) >= i) live += bytesOf(id);
      else if (born === i) live += bytesOf(id); // written now, even if never read again
    }
    peak = Math.max(peak, live);
  });

  // ---- norm params ----
  let normParams = 0, bnBuffers = 0;
  for (const s of specs) {
    if (s.norm === "bn") { normParams += 2 * s.cout; bnBuffers += 2 * s.cout; }
    if (s.norm === "ln") normParams += 2 * s.cout;
  }
  if (type === "convnext") normParams += C; // layer scale γ, one per channel

  const sum = (f: (r: LayerRow) => number) => rows.reduce((a, r) => a + f(r), 0);
  const weights = sum((r) => r.weights), bias = sum((r) => r.bias);
  const flops = sum((r) => r.flops), bytesMoved = sum((r) => r.bytesMoved);
  const out = rows[rows.length - 1];
  return {
    cfg: { ...cfg, stride, t, se }, rows, hOut: out.hOut, wOut: out.wOut, skip, inner,
    seSqueeze: se ? seWidth(seOn, cfg.r) : 0, seOn,
    totals: {
      weights, bias, params: weights + bias, normParams, bnBuffers, macs: sum((r) => r.macs), flops, bytesMoved,
      intensity: flops / bytesMoved, actTotal: sum((r) => r.outBytes), actPeak: peak, inputBytes: C * H * W * bytes,
    },
  };
}

/** Same receptive field, fewer weights: a stack of n 3×3 convs sees (2n+1)×(2n+1) pixels, like one (2n+1)×(2n+1) conv.
 *  Weights per C_in = C_out = C, no bias: 9n·C² against (2n+1)²·C². */
export function rfCompare(c: number) {
  return [2, 3].map((n) => {
    const k = 2 * n + 1;
    return { n, k, stacked: 9 * n * c * c, single: k * k * c * c, ratio: (9 * n) / (k * k) };
  });
}

// ======================================================================================
// 2. Compound scaling (EfficientNet)
// ======================================================================================

export const EFF = { alpha: 1.2, beta: 1.1, gamma: 1.15 } as const;

/** FLOPs of a conv net grow ∝ depth · width² · resolution². */
export const flopsMult = (d: number, w: number, r: number) => d * w * w * r * r;

/**
 * d = α^φ, w = β^φ, r = γ^φ and the FLOPs multiplier d·w²·r² = (α·β²·γ²)^φ. For comparison: the single-dimension
 * multipliers that reach the same FLOPs (depth alone: ×F, width alone: ×√F, resolution alone: ×√F).
 */
export function compound(phi: number, alpha: number = EFF.alpha, beta: number = EFF.beta, gamma: number = EFF.gamma) {
  const d = alpha ** phi, w = beta ** phi, r = gamma ** phi;
  const F = flopsMult(d, w, r);
  const base = alpha * beta * beta * gamma * gamma;
  return { phi, d, w, r, flops: F, base, pow2: 2 ** phi, depthOnly: F, widthOnly: Math.sqrt(F), resOnly: Math.sqrt(F) };
}

// ======================================================================================
// 3. Toy deep network: plain vs residual gradient flow
// ======================================================================================

/** mulberry32: small seeded PRNG, uniform in [0, 1). */
export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal numbers (Box–Muller) from a uniform source. */
export function gaussian(u: () => number) {
  return () => {
    const a = Math.max(u(), 1e-12), b = u();
    return Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * b);
  };
}

export const TOY_WIDTH = 64;
export const TOY_MAX_DEPTH = 100;
export const TOY_SEED = 2016;

interface Bank { width: number; z: Float64Array; x0: Float64Array; gTop: Float64Array }
const banks = new Map<string, Bank>();
/** Fixed standard-normal weights for up to TOY_MAX_DEPTH layers, a fixed input and a fixed output gradient. Made once. */
function bank(width: number, seed: number): Bank {
  const key = `${width}:${seed}`;
  let b = banks.get(key);
  if (!b) {
    const g = gaussian(rng(seed));
    const z = new Float64Array(TOY_MAX_DEPTH * width * width);
    for (let i = 0; i < z.length; i++) z[i] = g();
    const x0 = new Float64Array(width), gTop = new Float64Array(width);
    for (let i = 0; i < width; i++) x0[i] = g();
    for (let i = 0; i < width; i++) gTop[i] = g();
    b = { width, z, x0, gTop };
    banks.set(key, b);
  }
  return b;
}

export type ToyAct = "relu" | "linear";

export interface ToyCfg {
  depth: number;
  /** init multiplier g: weights ~ N(0, g²·σ²), σ² = 2/width for ReLU (He), 1/width for linear (Xavier, square layer) */
  initScale: number;
  act: ToyAct;
  residual: boolean;
  /** residual branch scale s in h_l = h_{l−1} + s·F(h_{l−1}) (ignored for plain) */
  resScale: number;
  width?: number;
  seed?: number;
}

export interface ToyResult {
  /** RMS of h_0 … h_L (h_0 = input) */
  actRms: number[];
  /** RMS of ∂loss/∂h_0 … ∂loss/∂h_L (the last one is the fixed output gradient) */
  gradRms: number[];
  /** gradRms[0] / gradRms[L]: how much the gradient grew (> 1) or shrank (< 1) on its way to the input */
  ratio: number;
  /** activation RMS at the output ÷ at the input */
  actRatio: number;
  /** per-layer gain predicted by the variance argument: g for plain, √(1 + s²g²) for residual */
  predictedGain: number;
}

const rms = (v: Float64Array) => {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s / v.length);
};

/**
 * Layer l (1…L): F_l(h) = W_l · φ(h) ("pre-activation" order, so F has zero mean and the skip does not drift).
 * Plain: h_l = F_l(h_{l−1}). Residual: h_l = h_{l−1} + s·F_l(h_{l−1}).
 * Backward: ∂/∂h_{l−1} = D_l·W_lᵀ·g (plain) or g + s·D_l·W_lᵀ·g (residual), D_l = diag(φ'(h_{l−1})).
 */
export function toyRun(cfg: ToyCfg): ToyResult {
  const N = cfg.width ?? TOY_WIDTH, L = Math.max(1, Math.min(TOY_MAX_DEPTH, Math.round(cfg.depth)));
  const B = bank(N, cfg.seed ?? TOY_SEED);
  const sigma = cfg.initScale * Math.sqrt((cfg.act === "relu" ? 2 : 1) / N);
  const s = cfg.residual ? cfg.resScale : 1;
  const hs: Float64Array[] = [Float64Array.from(B.x0)];
  const a = new Float64Array(N);
  for (let l = 0; l < L; l++) {
    const h = hs[l], out = new Float64Array(N), off = l * N * N;
    for (let j = 0; j < N; j++) a[j] = cfg.act === "relu" ? Math.max(0, h[j]) : h[j];
    for (let i = 0; i < N; i++) {
      let acc = 0;
      const row = off + i * N;
      for (let j = 0; j < N; j++) acc += B.z[row + j] * a[j];
      out[i] = cfg.residual ? h[i] + s * sigma * acc : sigma * acc;
    }
    hs.push(out);
  }
  const grads: Float64Array[] = new Array(L + 1);
  grads[L] = Float64Array.from(B.gTop);
  for (let l = L - 1; l >= 0; l--) {
    const g = grads[l + 1], h = hs[l], out = new Float64Array(N), off = l * N * N;
    for (let j = 0; j < N; j++) out[j] = 0;
    for (let i = 0; i < N; i++) {
      const gi = g[i];
      const row = off + i * N;
      for (let j = 0; j < N; j++) out[j] += B.z[row + j] * gi;
    }
    for (let j = 0; j < N; j++) {
      const d = cfg.act === "relu" ? (h[j] > 0 ? 1 : 0) : 1;
      const branch = sigma * d * out[j];
      out[j] = cfg.residual ? g[j] + s * branch : branch;
    }
    grads[l] = out;
  }
  const actRms = hs.map(rms), gradRms = grads.map(rms);
  const gi = cfg.initScale;
  return {
    actRms, gradRms, ratio: gradRms[0] / gradRms[L], actRatio: actRms[L] / actRms[0],
    predictedGain: cfg.residual ? Math.sqrt(1 + s * s * gi * gi) : gi,
  };
}

const toyMemo = new Map<string, ToyResult>();
/** Memoised toyRun (the sliders revisit the same settings a lot). */
export function toyRunMemo(cfg: ToyCfg): ToyResult {
  const key = JSON.stringify([cfg.depth, cfg.initScale, cfg.act, cfg.residual, cfg.residual ? cfg.resScale : 0, cfg.width ?? TOY_WIDTH, cfg.seed ?? TOY_SEED]);
  let r = toyMemo.get(key);
  if (!r) {
    r = toyRun(cfg);
    if (toyMemo.size > 400) toyMemo.clear();
    toyMemo.set(key, r);
  }
  return r;
}

/**
 * Split the input gradient of the residual toy into paths. Each block's Jacobian is I + s·D_l·W_l (the skip or the
 * branch), so the product over L blocks expands exactly into 2^L paths; a path's length is the number of branches it
 * goes through. Returns ‖v_k‖ for k = 0…L, where v_k is the summed gradient of all paths of length k (Σ_k v_k equals
 * the real input gradient). Cost ≈ L²·width²/2 multiply-adds.
 */
export function pathGradNorms(cfg: ToyCfg): number[] {
  const N = cfg.width ?? TOY_WIDTH, L = Math.max(1, Math.min(TOY_MAX_DEPTH, Math.round(cfg.depth)));
  const B = bank(N, cfg.seed ?? TOY_SEED);
  const sigma = cfg.initScale * Math.sqrt((cfg.act === "relu" ? 2 : 1) / N);
  const s = cfg.resScale;
  // forward pass (residual) for the ReLU masks
  const hs: Float64Array[] = [Float64Array.from(B.x0)];
  const a = new Float64Array(N);
  for (let l = 0; l < L; l++) {
    const h = hs[l], out = new Float64Array(N), off = l * N * N;
    for (let j = 0; j < N; j++) a[j] = cfg.act === "relu" ? Math.max(0, h[j]) : h[j];
    for (let i = 0; i < N; i++) {
      let acc = 0;
      for (let j = 0; j < N; j++) acc += B.z[off + i * N + j] * a[j];
      out[i] = h[i] + s * sigma * acc;
    }
    hs.push(out);
  }
  // u[k] = summed gradient of the paths that went through k branches so far (walking from the loss down)
  let u: Float64Array[] = [Float64Array.from(B.gTop)];
  const tmp = new Float64Array(N);
  for (let l = L - 1; l >= 0; l--) {
    const h = hs[l], off = l * N * N;
    const next: Float64Array[] = u.map((v) => Float64Array.from(v));
    next.push(new Float64Array(N));
    for (let k = 0; k < u.length; k++) {
      const g = u[k];
      tmp.fill(0);
      for (let i = 0; i < N; i++) {
        const gi = g[i];
        if (gi === 0) continue;
        const row = off + i * N;
        for (let j = 0; j < N; j++) tmp[j] += B.z[row + j] * gi;
      }
      const dst = next[k + 1];
      for (let j = 0; j < N; j++) {
        const d = cfg.act === "relu" ? (h[j] > 0 ? 1 : 0) : 1;
        dst[j] += s * sigma * d * tmp[j];
      }
    }
    u = next;
  }
  return u.map((v) => Math.sqrt(v.reduce((acc, x) => acc + x * x, 0)));
}

const pathMemo = new Map<string, number[]>();
export function pathGradNormsMemo(cfg: ToyCfg): number[] {
  const key = JSON.stringify([cfg.depth, cfg.initScale, cfg.act, cfg.resScale, cfg.width ?? TOY_WIDTH, cfg.seed ?? TOY_SEED]);
  let r = pathMemo.get(key);
  if (!r) {
    r = pathGradNorms(cfg);
    if (pathMemo.size > 200) pathMemo.clear();
    pathMemo.set(key, r);
  }
  return r;
}

/** log Γ via Lanczos (g = 7, n = 9), accurate to ~1e-15 for x > 0. */
function lgamma(x: number): number {
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  x -= 1;
  let a = c[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += c[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

/** log C(n, k) */
export const logChoose = (n: number, k: number) => lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1);

/** Share of the 2^n paths with exactly k residual branches: C(n, k) / 2^n = Binomial(n, ½) pmf, k = 0…n. */
export function pathPmf(n: number): number[] {
  return Array.from({ length: n + 1 }, (_, k) => Math.exp(logChoose(n, k) - n * Math.LN2));
}

/** Running sum: cumulative share of lengths ≤ k. */
export function cumulative(p: number[]): number[] {
  let s = 0;
  return p.map((x) => (s += x));
}

/** Smallest k with cumulative share ≥ q. */
export function quantileK(p: number[], q: number): number {
  let s = 0;
  for (let k = 0; k < p.length; k++) {
    s += p[k];
    if (s >= q - 1e-12) return k;
  }
  return p.length - 1;
}

/** Normalise a non-negative list so it sums to 1. */
export function shares(v: number[]): number[] {
  const t = v.reduce((a, b) => a + b, 0);
  return v.map((x) => (t > 0 ? x / t : 0));
}

/** Path statistics for n residual blocks: count 2^n, mean n/2, std √n/2, share of paths in [lo, hi]. */
export function pathStats(n: number) {
  const pmf = pathPmf(n);
  const mean = n / 2, std = Math.sqrt(n) / 2;
  const lo = Math.max(0, Math.ceil(mean - std)), hi = Math.min(n, Math.floor(mean + std));
  let inBand = 0;
  for (let k = lo; k <= hi; k++) inBand += pmf[k];
  return { n, log10Count: n * Math.log10(2), mean, std, lo, hi, inBand, pmf };
}
