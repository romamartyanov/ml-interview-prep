// Number formatting shared by the two CNN-architecture visualisations.

/** 1234567 → "1 234 567" (narrow no-break spaces, readable in both languages). */
export const n0 = (v: number) => Math.round(v).toLocaleString("en-US").replace(/,/g, " ");

/** 36864 → "36.9K", 115605504 → "115.6M", 3.7e9 → "3.70G". */
export function cmp(v: number): string {
  const a = Math.abs(v);
  if (a < 1e3) return String(Math.round(v));
  if (a < 1e6) return `${(v / 1e3).toFixed(a < 1e4 ? 2 : 1)}K`;
  if (a < 1e9) return `${(v / 1e6).toFixed(a < 1e7 ? 2 : 1)}M`;
  return `${(v / 1e9).toFixed(a < 1e10 ? 2 : 1)}G`;
}

/** bytes → "784 KB", "3.21 MB" (decimal units); unit names come from the strings table. */
export function bytes(v: number, u: { b: string; kb: string; mb: string; gb: string }): string {
  if (v < 1e3) return `${Math.round(v)} ${u.b}`;
  if (v < 1e6) return `${(v / 1e3).toFixed(v < 1e4 ? 1 : 0)} ${u.kb}`;
  if (v < 1e9) return `${(v / 1e6).toFixed(v < 1e7 ? 2 : 1)} ${u.mb}`;
  return `${(v / 1e9).toFixed(2)} ${u.gb}`;
}

/** Fixed decimals that shrink as the number grows: 0.0812 → "0.081", 2.25 → "2.25", 131.9 → "132". */
export function sig(v: number): string {
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a < 0.1) return v.toFixed(3);
  if (a < 10) return v.toFixed(2);
  if (a < 100) return v.toFixed(1);
  return String(Math.round(v));
}

/** Percent with one decimal below 10: 0.0849 → "8.5", 0.169 → "17". Tiny shares keep two significant digits. */
export function pct(x: number): string {
  const p = x * 100;
  if (p !== 0 && Math.abs(p) < 0.1) return p.toPrecision(2);
  return Math.abs(p) < 9.95 ? p.toFixed(1) : String(Math.round(p));
}

const SUP: Record<string, string> = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
export const sup = (k: number) => String(k).split("").map((c) => SUP[c] ?? c).join("");

/** 4.47e-5 → "4.5 × 10⁻⁵"; numbers between 0.01 and 1000 stay plain. */
export function sci(x: number): string {
  if (!Number.isFinite(x)) return "∞";
  if (x === 0) return "0";
  const a = Math.abs(x);
  if (a >= 0.01 && a < 1000) return sig(x);
  const k = Math.floor(Math.log10(a));
  let m = x / 10 ** k;
  let kk = k;
  if (Math.abs(+m.toFixed(1)) >= 10) { m /= 10; kk += 1; }
  return `${m.toFixed(1)} × 10${sup(kk)}`;
}

/** A power of ten given by its exponent: 15.05 → "1.1 × 10¹⁵". */
export function sciLog10(l10: number): string {
  const k = Math.floor(l10);
  return `${(10 ** (l10 - k)).toFixed(1)} × 10${sup(k)}`;
}
