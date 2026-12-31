/** Locale-aware number text from the viz strings: t.sep = thousands separator, t.dec = decimal mark. */
export function numFmt(t: Record<string, string>) {
  const sep = t["sep"] ?? ",", dec = t["dec"] ?? ".";
  const group = (s: string) => s.replace(/\B(?=(\d{3})+(?!\d))/g, sep);
  const int = (v: number) => (v < 0 ? "−" : "") + group(String(Math.round(Math.abs(v))));
  const fixed = (v: number, digits = 2) => {
    const [a, b] = Math.abs(v).toFixed(digits).split(".");
    return (v < 0 ? "−" : "") + group(a) + (b !== undefined ? dec + b : "");
  };
  return { int, fixed };
}
