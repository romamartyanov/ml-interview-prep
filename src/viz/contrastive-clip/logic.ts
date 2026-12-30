// Pure maths for the CLIP contrastive (symmetric InfoNCE) visualisation.

export type Mat = number[][];

export function l2normalize(v: number[]): number[] {
  const n = Math.hypot(...v);
  return n === 0 ? v.map(() => 0) : v.map((x) => x / n);
}

/** Cosine similarity matrix: rows = images, columns = texts. */
export function cosineMatrix(img: Mat, txt: Mat): Mat {
  const I = img.map(l2normalize), T = txt.map(l2normalize);
  return I.map((a) => T.map((b) => a.reduce((s, x, k) => s + x * b[k], 0)));
}

function softmax(v: number[]): number[] {
  const m = Math.max(...v);
  const e = v.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

export function transpose(m: Mat): Mat {
  return m[0].map((_, j) => m.map((r) => r[j]));
}

/** Softmax of sim/τ over each row (image→text). */
export function softmaxRows(sim: Mat, tau: number): Mat {
  return sim.map((r) => softmax(r.map((x) => x / tau)));
}

/** Softmax of sim/τ over each column (text→image); returned in the same images×texts layout. */
export function softmaxCols(sim: Mat, tau: number): Mat {
  return transpose(softmaxRows(transpose(sim), tau));
}

/** Mean cross-entropy with diagonal targets, each row a distribution over columns (log-sum-exp stable). */
function meanDiagCE(logits: Mat): number {
  return logits.reduce((s, r, i) => {
    const m = Math.max(...r);
    const lse = m + Math.log(r.reduce((a, x) => a + Math.exp(x - m), 0));
    return s + (lse - r[i]);
  }, 0) / logits.length;
}

export interface ClipLoss { i2t: number; t2i: number; sym: number; accI2t: number; accT2i: number }

export function clipLoss(sim: Mat, tau: number): ClipLoss {
  const logits = sim.map((r) => r.map((x) => x / tau));
  const i2t = meanDiagCE(logits);
  const t2i = meanDiagCE(transpose(logits));
  return { i2t, t2i, sym: (i2t + t2i) / 2, accI2t: top1(sim), accT2i: top1(transpose(sim)) };
}

/** Fraction of rows whose argmax is the diagonal. */
export function top1(m: Mat): number {
  return m.filter((r, i) => r.indexOf(Math.max(...r)) === i).length / m.length;
}

// Toy batch: 4 image and 4 text embeddings (4-dim). Diagonal is highest, but dog/puppy are close.
export const TOY = {
  img: [
    [1, 0.1, 0, 0], // dog photo
    [0.8, 0.6, 0, 0], // puppy photo
    [0, 0.1, 1, 0.1], // car photo
    [0, 0, 0.2, 1], // beach photo
  ],
  txt: [
    [0.95, 0.25, 0, 0.05], // "a photo of a dog"
    [0.7, 0.7, 0.05, 0], // "a photo of a puppy"
    [0.05, 0, 0.95, 0.2], // "a red car"
    [0.1, 0.05, 0.1, 0.98], // "a sunny beach"
  ],
};

/**
 * Hardest negative for one anchor, given its softmax probabilities and the target index.
 * The gradient of the CE term w.r.t. a negative's similarity is p_j/τ, so `share` = p_j / Σ_{k≠target} p_k
 * is the fraction of the total "push away" that goes to this negative.
 */
export function hardestNegative(p: number[], target: number): { index: number; p: number; share: number } {
  let index = -1, best = -Infinity, rest = 0;
  p.forEach((x, j) => {
    if (j === target) return;
    rest += x;
    if (x > best) { best = x; index = j; }
  });
  return { index, p: best, share: rest > 0 ? best / rest : 0 };
}
