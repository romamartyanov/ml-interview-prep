// Shared helpers for the self-supervised vision visualisations: locale-aware numbers and four cluster colours.
import type { CSSProperties } from "react";

/** Number text from the viz strings: t.dec = decimal mark ("." or ","). Negative numbers use a real minus sign. */
export function numFmt(t: Record<string, string>) {
  const dec = t["dec"] ?? ".";
  const fixed = (v: number, digits = 2) => (v < 0 && Math.abs(v) >= 0.5 * 10 ** -digits ? "−" : "") + Math.abs(v).toFixed(digits).replace(".", dec);
  const pct = (v: number, digits = 0) => fixed(100 * v, digits);
  return { fixed, pct };
}

// Four categorical hues (the site's validated categorical set), separate light and dark steps.
const LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600"];
const DARK = ["#338ced", "#e76624", "#00a888", "#d28e05"];
const vars = (c: string[]) => c.map((h, i) => `--ssl-c${i}: ${h};`).join(" ");

/** Scoped CSS: light by default, dark under the OS setting unless the site is forced light, and under data-theme=dark. */
export const CLUSTER_STYLE =
  `.ssl-viz { ${vars(LIGHT)} }\n` +
  `@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .ssl-viz { ${vars(DARK)} } }\n` +
  `:root[data-theme="dark"] .ssl-viz { ${vars(DARK)} }`;

export const clusterFill = (c: number) => `var(--ssl-c${c})`;

/** A small badge that marks a widget as a toy illustration. */
export const TOY_BADGE: CSSProperties = {
  display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)",
  border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8,
};
