// Pure maths for the backprop visualisations. No DOM here, so it is unit-tested.

// ---------------------------------------------------------------------------
// 1. A tiny scalar autograd graph for the step-through.
//    L = (o − y)²,  o = h + x,  h = act(z),  z = p + b,  p = w·x
//    x is used twice (in p and in o, like a residual connection), so its gradient is a sum.
// ---------------------------------------------------------------------------

export type Act = "tanh" | "relu";
export type NodeId = "x" | "w" | "b" | "p" | "z" | "h" | "o" | "L";
export type Op = "input" | "mul" | "add" | "tanh" | "relu" | "sqerr";

export interface GNode { id: NodeId; op: Op; args: NodeId[] }
export interface Inputs { x: number; w: number; b: number; y: number; act: Act }

export const LEAVES: NodeId[] = ["x", "w", "b"];

/** Nodes in topological order (every node comes after its inputs). */
export function buildGraph(act: Act): GNode[] {
  return [
    { id: "x", op: "input", args: [] },
    { id: "w", op: "input", args: [] },
    { id: "b", op: "input", args: [] },
    { id: "p", op: "mul", args: ["w", "x"] },
    { id: "z", op: "add", args: ["p", "b"] },
    { id: "h", op: act, args: ["z"] },
    { id: "o", op: "add", args: ["h", "x"] },
    { id: "L", op: "sqerr", args: ["o"] }, // (o − y)², y is a constant target
  ];
}

export type Values = Record<NodeId, number>;

export function forward(g: GNode[], inp: Inputs): Values {
  const v = {} as Values;
  for (const n of g) {
    const a = n.args.map((id) => v[id]);
    switch (n.op) {
      case "input": v[n.id] = inp[n.id as "x" | "w" | "b"]; break;
      case "mul": v[n.id] = a[0] * a[1]; break;
      case "add": v[n.id] = a[0] + a[1]; break;
      case "tanh": v[n.id] = Math.tanh(a[0]); break;
      case "relu": v[n.id] = Math.max(0, a[0]); break;
      case "sqerr": v[n.id] = (a[0] - inp.y) ** 2; break;
    }
  }
  return v;
}

/** ∂node/∂(its k-th input), evaluated at the forward values. */
export function localGrad(n: GNode, k: number, v: Values, y: number): number {
  switch (n.op) {
    case "mul": return v[n.args[1 - k]]; // ∂(a·b)/∂a = b
    case "add": return 1;
    case "tanh": return 1 - v[n.id] ** 2; // uses the stored output h
    case "relu": return v[n.args[0]] > 0 ? 1 : 0;
    case "sqerr": return 2 * (v[n.args[0]] - y);
    default: return 0;
  }
}

export interface Edge { to: NodeId; local: number; add: number; before: number; after: number }
export interface BackStep { node: NodeId; upstream: number; edges: Edge[] }

/**
 * Reverse-mode backward pass. Visits non-leaf nodes in reverse topological order, so a node's
 * gradient is complete (all its uses have reported) before it is pushed further back.
 * Returns the steps (for the animation) and the final gradients.
 */
export function backward(g: GNode[], v: Values, y: number): { steps: BackStep[]; grad: Values } {
  const grad = Object.fromEntries(g.map((n) => [n.id, 0])) as Values;
  const last = g[g.length - 1];
  grad[last.id] = 1; // ∂L/∂L
  const steps: BackStep[] = [];
  for (let i = g.length - 1; i >= 0; i--) {
    const n = g[i];
    if (n.op === "input") continue;
    const upstream = grad[n.id];
    const edges = n.args.map((to, k) => {
      const local = localGrad(n, k, v, y);
      const add = upstream * local; // chain rule: ∂L/∂to += ∂L/∂n · ∂n/∂to
      const before = grad[to];
      grad[to] += add; // += : a value used twice collects both contributions
      return { to, local, add, before, after: grad[to] };
    });
    steps.push({ node: n.id, upstream, edges });
  }
  return { steps, grad };
}

export function lossOf(inp: Inputs): number {
  const g = buildGraph(inp.act);
  return forward(g, inp).L;
}

/** One SGD step on the weights w and b (x is data, y is the target). */
export function sgdStep(inp: Inputs, grad: Values, lr: number) {
  const next: Inputs = { ...inp, w: inp.w - lr * grad.w, b: inp.b - lr * grad.b };
  return { next, lossBefore: lossOf(inp), lossAfter: lossOf(next) };
}

/** Central finite difference ∂L/∂leaf, for checking the backward pass. */
export function numericGrad(inp: Inputs, leaf: "x" | "w" | "b", eps = 1e-6): number {
  const up = { ...inp, [leaf]: inp[leaf] + eps };
  const dn = { ...inp, [leaf]: inp[leaf] - eps };
  return (lossOf(up) - lossOf(dn)) / (2 * eps);
}

// ---------------------------------------------------------------------------
// 2. Gradient size through depth: a deep MLP with random weights.
//    h_l = act(h_{l-1} W_l)   (plain)   or   h_l = h_{l-1} + act(h_{l-1} W_l)   (residual)
//    Loss = Σ r·h_L with a fixed random direction r of norm 1, so ∂L/∂h_L has norm 1.
// ---------------------------------------------------------------------------

export type DeepAct = "tanh" | "relu" | "sigmoid";
export type Init = "small" | "standard" | "large";

export function rng(seed: number) {
  // mulberry32
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randn(r: () => number): number {
  const u = Math.max(r(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
}

const sig = (x: number) => 1 / (1 + Math.exp(-x));
const ACT: Record<DeepAct, { f: (x: number) => number; df: (x: number) => number; gain: number }> = {
  // gain: the "standard" init std is gain/√fan_in. Xavier-style (gain 1) for tanh and sigmoid, He (√2) for ReLU.
  tanh: { f: Math.tanh, df: (x) => 1 - Math.tanh(x) ** 2, gain: 1 },
  relu: { f: (x) => (x > 0 ? x : 0), df: (x) => (x > 0 ? 1 : 0), gain: Math.SQRT2 },
  sigmoid: { f: sig, df: (x) => sig(x) * (1 - sig(x)), gain: 1 },
};
export const INIT_SCALE: Record<Init, number> = { small: 0.5, standard: 1, large: 2 };

export interface DeepCfg { act: DeepAct; init: Init; residual: boolean; depth?: number; width?: number; batch?: number; seed?: number }

function setup(cfg: DeepCfg) {
  const depth = cfg.depth ?? 30, width = cfg.width ?? 64, batch = cfg.batch ?? 8;
  const r = rng(cfg.seed ?? 11);
  const std = (INIT_SCALE[cfg.init] * ACT[cfg.act].gain) / Math.sqrt(width);
  const Ws = Array.from({ length: depth }, () => Array.from({ length: width }, () => Array.from({ length: width }, () => randn(r) * std)));
  const x0 = Array.from({ length: batch }, () => Array.from({ length: width }, () => randn(r)));
  const dir = Array.from({ length: batch }, () => {
    const v = Array.from({ length: width }, () => randn(r));
    const n = Math.hypot(...v);
    return v.map((e) => e / n);
  });
  return { depth, width, batch, Ws, x0, dir };
}

const vecMat = (h: number[], W: number[][]) => {
  const out = new Array(W[0].length).fill(0);
  for (let i = 0; i < h.length; i++) { const hi = h[i]; const row = W[i]; for (let j = 0; j < row.length; j++) out[j] += hi * row[j]; }
  return out;
};
const vecMatT = (g: number[], W: number[][]) => W.map((row) => row.reduce((s, w, j) => s + w * g[j], 0)); // g · Wᵀ

/**
 * Forward and backward through the deep MLP.
 * Returns the loss, ∂L/∂x0 (input gradient, for a finite-difference test), and gradNorm[l] =
 * mean over the batch of ‖∂L/∂h_{l+1}‖ for layers 1..depth (index 0 = first layer, nearest the input).
 */
export function deepMlp(cfg: DeepCfg, x0Override?: number[][]) {
  const s = setup(cfg);
  const a = ACT[cfg.act];
  const x0 = x0Override ?? s.x0;
  const pre: number[][][] = [];
  const hs: number[][][] = [x0];
  for (let l = 0; l < s.depth; l++) {
    const z = hs[l].map((h) => vecMat(h, s.Ws[l]));
    pre.push(z);
    hs.push(z.map((row, bi) => row.map((v, j) => (cfg.residual ? hs[l][bi][j] : 0) + a.f(v))));
  }
  const top = hs[s.depth];
  const loss = top.reduce((acc, row, bi) => acc + row.reduce((t, v, j) => t + v * s.dir[bi][j], 0), 0);
  let g = s.dir.map((row) => row.slice());
  const gradNorm = new Array(s.depth).fill(0);
  for (let l = s.depth - 1; l >= 0; l--) {
    gradNorm[l] = g.reduce((acc, row) => acc + Math.hypot(...row), 0) / g.length;
    g = g.map((row, bi) => {
      const dz = row.map((gv, j) => gv * a.df(pre[l][bi][j]));
      const back = vecMatT(dz, s.Ws[l]);
      return cfg.residual ? back.map((v, j) => v + row[j]) : back;
    });
  }
  return { loss, gradInput: g, gradNorm, x0 };
}

export const gradientProfile = (cfg: DeepCfg) => deepMlp(cfg).gradNorm;

export type Verdict = "vanish" | "explode" | "ok";
/** Gradient at the first layer compared with the last one. */
export function verdict(norms: number[]): { ratio: number; kind: Verdict } {
  const ratio = norms[0] / norms[norms.length - 1];
  return { ratio, kind: ratio < 1e-2 ? "vanish" : ratio > 1e2 ? "explode" : "ok" };
}

/** Superscript exponent for 10^k tick labels. */
export function sup(k: number): string {
  const m: Record<string, string> = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  return String(k).split("").map((c) => m[c] ?? c).join("");
}
