// Shared helpers for the distillation visualisations: locale-aware numbers and the three class colours.

/** Number text from the viz strings: t.dec = decimal mark ("." or ","). Negative numbers use a real minus sign. */
export function numFmt(t: Record<string, string>) {
  const dec = t["dec"] ?? ".";
  const fixed = (v: number, digits = 2) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(digits).replace(".", dec);
  const pct = (v: number, digits = 1) => fixed(100 * v, digits);
  return { fixed, pct };
}

// Three categorical hues (from the site's validated categorical set), separate light and dark steps.
const LIGHT = ["#257de0", "#f47230", "#00b894"];
const DARK = ["#338ced", "#e76624", "#00a888"];
const vars = (c: string[]) => c.map((h, i) => `--kd-c${i}: ${h};`).join(" ");

/** Scoped CSS: light by default, dark under the OS setting unless the site is forced light, and under data-theme=dark. */
export const CLASS_STYLE =
  `.kd-viz { ${vars(LIGHT)} }\n` +
  `@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .kd-viz { ${vars(DARK)} } }\n` +
  `:root[data-theme="dark"] .kd-viz { ${vars(DARK)} }`;

export const classFill = (c: number) => `var(--kd-c${c})`;
