// Maths for the quantization visualisations: number formats (bit layouts, rounding to the nearest representable value)
// and integer quantization of a weight row (symmetric / asymmetric, per-tensor / per-group).
// Float rules follow IEEE 754 (FP32, FP16, BF16), the OCP 8-bit float spec (E4M3, E5M2) and the OCP MX spec (E2M1).

// ---------------------------------------------------------------- number formats

/** How the largest exponent field is used.
 *  ieee: all-ones exponent is reserved for inf / NaN (FP32, BF16, FP16, FP8 E5M2).
 *  fn:   no inf; only S.1111.111 is NaN, so the all-ones exponent still holds numbers (FP8 E4M3, OCP / NVIDIA).
 *  finite: no inf, no NaN; every code is a number (FP6, FP4 in the OCP MX spec). */
export type FloatKind = "ieee" | "fn" | "finite";
export interface FloatFormat { type: "float"; id: string; e: number; m: number; bias: number; kind: FloatKind }
export interface IntFormat { type: "int"; id: string; bits: number }
export type NumFormat = FloatFormat | IntFormat;

const fl = (id: string, e: number, m: number, kind: FloatKind): FloatFormat => ({ type: "float", id, e, m, bias: 2 ** (e - 1) - 1, kind });
export const FORMATS: Record<string, NumFormat> = {
  fp32: fl("fp32", 8, 23, "ieee"),
  bf16: fl("bf16", 8, 7, "ieee"),
  fp16: fl("fp16", 5, 10, "ieee"),
  e4m3: fl("e4m3", 4, 3, "fn"),
  e5m2: fl("e5m2", 5, 2, "ieee"),
  e2m1: fl("e2m1", 2, 1, "finite"),
  int8: { type: "int", id: "int8", bits: 8 },
  int4: { type: "int", id: "int4", bits: 4 },
};
export const FORMAT_IDS = Object.keys(FORMATS);

export const totalBits = (f: NumFormat) => (f.type === "int" ? f.bits : 1 + f.e + f.m);

/** Largest finite value. */
export function maxValue(f: NumFormat): number {
  if (f.type === "int") return 2 ** (f.bits - 1) - 1;
  const top = 2 ** f.e - 1; // all-ones exponent field
  if (f.kind === "ieee") return (2 - 2 ** -f.m) * 2 ** (top - 1 - f.bias);
  if (f.kind === "fn") return (2 - 2 * 2 ** -f.m) * 2 ** (top - f.bias); // mantissa all-ones is NaN, so the top mantissa is 1…10
  return (2 - 2 ** -f.m) * 2 ** (top - f.bias);
}
/** Most negative value (ints are two's complement: −128 for INT8). */
export const minValue = (f: NumFormat) => (f.type === "int" ? -(2 ** (f.bits - 1)) : -maxValue(f));
/** Gap between 1 and the next representable number above it (machine epsilon for floats, 1 for ints). */
export const stepNearOne = (f: NumFormat) => (f.type === "int" ? 1 : 2 ** -f.m);
/** Smallest positive normal number. */
export const minNormal = (f: FloatFormat) => 2 ** (1 - f.bias);
/** Smallest positive number (the smallest subnormal). */
export const minSubnormal = (f: FloatFormat) => 2 ** (1 - f.bias - f.m);

/** Round half to even (the default rounding of IEEE and numpy). */
export function roundHalfEven(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export interface Encoded {
  value: number; // nearest representable value (after saturation)
  bits: string; // "0" / "1" characters, most significant first
  sign: number; // 0 or 1
  expField: number; // raw exponent field (floats)
  mantField: number; // raw mantissa field (floats)
  subnormal: boolean;
  overflow: boolean; // |x| was beyond the largest value; result clamped to ±max
  underflow: boolean; // x ≠ 0 but rounded to 0
}

const bin = (v: number, n: number) => (n === 0 ? "" : v.toString(2).padStart(n, "0"));

/** Encode x in the format: round to nearest (ties to even), clamp to ±max on overflow. */
export function encode(x: number, f: NumFormat): Encoded {
  if (!Number.isFinite(x)) throw new Error("finite numbers only");
  if (f.type === "int") {
    const lo = minValue(f), hi = maxValue(f);
    const r = roundHalfEven(x);
    const q = Math.min(hi, Math.max(lo, r));
    const code = q < 0 ? q + 2 ** f.bits : q; // two's complement
    return { value: q, bits: bin(code, f.bits), sign: q < 0 ? 1 : 0, expField: 0, mantField: 0, subnormal: false, overflow: r !== q, underflow: x !== 0 && q === 0 };
  }
  const sign = x < 0 || Object.is(x, -0) ? 1 : 0;
  const a = Math.abs(x);
  const max = maxValue(f);
  const eMin = 1 - f.bias;
  let q = 0;
  if (a > 0) {
    const E = Math.max(eMin, Math.floor(Math.log2(a)));
    const quantum = 2 ** (E - f.m);
    q = roundHalfEven(a / quantum) * quantum;
  }
  const overflow = q > max;
  if (overflow) q = max;
  let expField = 0, mantField = 0, subnormal = false;
  if (q > 0) {
    const E = Math.floor(Math.log2(q));
    if (E < eMin) {
      subnormal = true;
      mantField = Math.round(q / 2 ** (eMin - f.m));
    } else {
      expField = E + f.bias;
      mantField = Math.round((q / 2 ** E - 1) * 2 ** f.m);
    }
  }
  return {
    value: sign ? -q : q,
    bits: bin(sign, 1) + bin(expField, f.e) + bin(mantField, f.m),
    sign, expField, mantField, subnormal, overflow, underflow: a > 0 && q === 0,
  };
}

/** Decode a bit string back to a number (used to check the encoder). NaN / inf codes return NaN / ±Infinity. */
export function decode(bits: string, f: NumFormat): number {
  if (bits.length !== totalBits(f)) throw new Error("wrong length");
  const v = parseInt(bits, 2);
  if (f.type === "int") return v >= 2 ** (f.bits - 1) ? v - 2 ** f.bits : v;
  const s = bits[0] === "1" ? -1 : 1;
  const E = parseInt(bits.slice(1, 1 + f.e), 2);
  const M = f.m ? parseInt(bits.slice(1 + f.e), 2) : 0;
  const top = 2 ** f.e - 1;
  if (f.kind === "ieee" && E === top) return M === 0 ? s * Infinity : NaN;
  if (f.kind === "fn" && E === top && M === 2 ** f.m - 1) return NaN;
  if (E === 0) return s * 2 ** (1 - f.bias) * (M / 2 ** f.m);
  return s * 2 ** (E - f.bias) * (1 + M / 2 ** f.m);
}

/** All non-negative finite values of a small format (for FP4 / FP8 grids). */
export function positiveValues(f: FloatFormat): number[] {
  const out: number[] = [];
  for (let code = 0; code < 2 ** (f.e + f.m); code++) {
    const v = decode("0" + bin(code, f.e + f.m), f);
    if (Number.isFinite(v)) out.push(v);
  }
  return out;
}

// ---------------------------------------------------------------- weight-row quantization

export type Scheme = "sym" | "asym";
export interface QuantResult {
  q: number[]; // integer codes
  deq: number[]; // dequantized values s·(q − z)
  scales: number[]; // one per group
  zeros: number[]; // one per group (0 for symmetric)
  mse: number;
  maxErr: number;
  zeroed: number; // non-zero weights that became exactly 0
}

/** Integer code range. Symmetric uses −(2^(b−1)−1) … 2^(b−1)−1 (e.g. −7…7 for 4 bits, so 0 sits in the middle);
 *  asymmetric uses 0 … 2^b − 1 (0…15 for 4 bits). */
export function codeRange(bits: number, scheme: Scheme): [number, number] {
  return scheme === "sym" ? [-(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1] : [0, 2 ** bits - 1];
}

/** Scale and zero point for one group. Asymmetric widens the range to include 0, so 0 stays exact. */
export function groupParams(x: number[], bits: number, scheme: Scheme): { s: number; z: number } {
  const [qmin, qmax] = codeRange(bits, scheme);
  if (scheme === "sym") {
    const amax = Math.max(0, ...x.map(Math.abs));
    return { s: amax > 0 ? amax / qmax : 1, z: 0 };
  }
  const lo = Math.min(0, ...x), hi = Math.max(0, ...x);
  if (hi === lo) return { s: 1, z: 0 };
  const s = (hi - lo) / (qmax - qmin);
  return { s, z: Math.min(qmax, Math.max(qmin, roundHalfEven(-lo / s) + qmin)) };
}

/** Quantize a vector in groups of `group` values (group ≥ length means one scale for the whole row). */
export function quantizeRow(x: number[], bits: number, scheme: Scheme, group: number): QuantResult {
  const [qmin, qmax] = codeRange(bits, scheme);
  const q: number[] = [], deq: number[] = [], scales: number[] = [], zeros: number[] = [];
  for (let i = 0; i < x.length; i += group) {
    const g = x.slice(i, i + group);
    const { s, z } = groupParams(g, bits, scheme);
    scales.push(s);
    zeros.push(z);
    for (const v of g) {
      const c = Math.min(qmax, Math.max(qmin, roundHalfEven(v / s) + z));
      q.push(c);
      deq.push(s * (c - z));
    }
  }
  let se = 0, maxErr = 0, zeroed = 0;
  x.forEach((v, i) => {
    const e = Math.abs(v - deq[i]);
    se += e * e;
    maxErr = Math.max(maxErr, e);
    if (v !== 0 && deq[i] === 0) zeroed++;
  });
  return { q, deq, scales, zeros, mse: se / x.length, maxErr, zeroed };
}

/** Bits per weight including the stored scales (and zero points): bits + (scaleBits + zeroBits) / group. */
export const effectiveBits = (bits: number, group: number, scaleBits = 16, zeroBits = 0) => bits + (scaleBits + zeroBits) / group;

/** The dequantized grid of one group: every value s·(q − z) the codes can produce. */
export function gridLevels(s: number, z: number, bits: number, scheme: Scheme): number[] {
  const [qmin, qmax] = codeRange(bits, scheme);
  const out: number[] = [];
  for (let c = qmin; c <= qmax; c++) out.push(s * (c - z));
  return out;
}

// ---------------------------------------------------------------- the demo weight row

/** Small seeded PRNG (mulberry32), so the row is the same on every load. */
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

export const ROW_LEN = 64;
export const OUTLIERS: [number, number][] = [[11, 4.0], [45, -3.0]];

/** 64 weights ~ N(0, 0.4²), clipped to ±1.2, rounded to 3 decimals; optionally with two large outliers. */
export function demoRow(withOutliers: boolean): number[] {
  const r = rng(7);
  const out: number[] = [];
  for (let i = 0; i < ROW_LEN; i++) {
    const u = Math.max(r(), 1e-12), v = r();
    const g = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    out.push(Math.round(Math.max(-1.2, Math.min(1.2, 0.4 * g)) * 1000) / 1000);
  }
  if (withOutliers) for (const [i, v] of OUTLIERS) out[i] = v;
  return out;
}
