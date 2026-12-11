// Pure maths for the convolution visualisations: output size, a sliding-window trace,
// and receptive fields (formula and brute-force tracing). No React here.

export interface ConvCfg { n: number; k: number; s: number; p: number; d: number }

/** Output size along one axis: floor((n + 2p − d·(k − 1) − 1) / s) + 1, and 0 if the kernel does not fit. */
export function outSize(n: number, k: number, s: number, p: number, d: number): number {
  const num = n + 2 * p - d * (k - 1) - 1;
  return num < 0 ? 0 : Math.floor(num / s) + 1;
}

/** Number of window positions along one axis, counted one by one (reference for outSize). */
export function countPositions(n: number, k: number, s: number, p: number, d: number): number {
  const span = d * (k - 1) + 1;
  let c = 0;
  for (let start = 0; start + span <= n + 2 * p; start += s) c++;
  return c;
}

/** Cells of the padded input that the last window never reaches (bottom / right). The floor in the formula drops them. */
export function unusedCells(c: ConvCfg): number {
  const o = outSize(c.n, c.k, c.s, c.p, c.d);
  if (o === 0) return c.n + 2 * c.p;
  return c.n + 2 * c.p - ((o - 1) * c.s + c.d * (c.k - 1) + 1);
}

/** A small "image": a bright blob in the middle, integers 0…3, so products stay easy to read. */
export function blob(n: number): number[][] {
  const c = (n - 1) / 2;
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => Math.max(0, 3 - Math.floor(Math.hypot(i - c, j - c) * 0.95))),
  );
}

export const KERNELS = {
  edge: [[1, 0, -1], [1, 0, -1], [1, 0, -1]],
  blur: [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
  sharpen: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
} as const satisfies Record<string, number[][]>;
export type KernelName = keyof typeof KERNELS;

/** Zero padding on all four sides. */
export function pad(x: number[][], p: number): number[][] {
  const n = x.length, m = n + 2 * p;
  return Array.from({ length: m }, (_, i) =>
    Array.from({ length: m }, (_, j) => (i >= p && i < p + n && j >= p && j < p + n ? x[i - p][j - p] : 0)),
  );
}

export interface Tap { i: number; j: number; ki: number; kj: number }

/** Padded-input cells read for output cell (r, c), with the kernel index that multiplies each. */
export function taps(r: number, c: number, k: number, s: number, d: number): Tap[] {
  const out: Tap[] = [];
  for (let ki = 0; ki < k; ki++) for (let kj = 0; kj < k; kj++) out.push({ i: r * s + ki * d, j: c * s + kj * d, ki, kj });
  return out;
}

/** 2D cross-correlation (what deep-learning libraries call convolution), one channel. */
export function conv(x: number[][], w: readonly (readonly number[])[], s: number, p: number, d: number): number[][] {
  const k = w.length, xp = pad(x, p);
  const o = outSize(x.length, k, s, p, d);
  return Array.from({ length: o }, (_, r) =>
    Array.from({ length: o }, (_, c) => taps(r, c, k, s, d).reduce((acc, t) => acc + xp[t.i][t.j] * w[t.ki][t.kj], 0)),
  );
}

// ---------------- receptive field ----------------

export interface Layer { k: number; s: number; d: number }

/** "Same"-style padding used in the explorer: floor(d·(k − 1) / 2). */
export const samePad = (l: Layer) => Math.floor((l.d * (l.k - 1)) / 2);

/**
 * Receptive field r and jump j after each layer. Index 0 is the input (r = 1, j = 1).
 * r_l = r_{l−1} + (k_l − 1)·d_l·j_{l−1};  j_l = j_{l−1}·s_l.
 */
export function rfTable(layers: Layer[]): { r: number; j: number }[] {
  const out = [{ r: 1, j: 1 }];
  for (const l of layers) {
    const prev = out[out.length - 1];
    out.push({ r: prev.r + (l.k - 1) * l.d * prev.j, j: prev.j * l.s });
  }
  return out;
}

/** Length of every level (input first) with same-style padding. */
export function lengths(n0: number, layers: Layer[]): number[] {
  const out = [n0];
  for (const l of layers) out.push(outSize(out[out.length - 1], l.k, l.s, samePad(l), l.d));
  return out;
}

/**
 * Brute force: which positions at each level does position `pos` at level `level` depend on?
 * Returns sets for levels 0…level. Padding positions are not real inputs, so they are skipped.
 */
export function trace(n0: number, layers: Layer[], level: number, pos: number): Set<number>[] {
  const len = lengths(n0, layers);
  const sets: Set<number>[] = Array.from({ length: level + 1 }, () => new Set<number>());
  sets[level].add(pos);
  for (let l = level; l >= 1; l--) {
    const L = layers[l - 1], p = samePad(L);
    for (const o of sets[l])
      for (let t = 0; t < L.k; t++) {
        const i = o * L.s - p + t * L.d;
        if (i >= 0 && i < len[l - 1]) sets[l - 1].add(i);
      }
  }
  return sets;
}

/** First input index of the theoretical field of `pos` at `level` (can be negative: it reaches into padding). */
export function rfStart(layers: Layer[], level: number, pos: number): number {
  const tab = rfTable(layers);
  let off = 0;
  for (let l = 0; l < level; l++) off += samePad(layers[l]) * tab[l].j;
  return pos * tab[level].j - off;
}

/** Parameters of a k×k conv layer: k·k·C_in·C_out weights + C_out biases. */
export const convParams = (k: number, cin: number, cout: number, bias = true) => k * k * cin * cout + (bias ? cout : 0);

/** Multiply-adds of a k×k conv layer: H_out·W_out·k·k·C_in·C_out. */
export const convMacs = (hOut: number, wOut: number, k: number, cin: number, cout: number) => hOut * wOut * k * k * cin * cout;
