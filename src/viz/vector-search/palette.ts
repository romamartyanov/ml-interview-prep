// Series colours for the recall-vs-cost chart: the first four slots of the site's validated categorical order
// (same hues as the MoE expert palette; light and dark steps chosen separately, adjacent pairs checked for
// colour-vision deficiency). Every series also has its own marker shape and a direct label, so colour is never the only cue.

const LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600"];
const DARK = ["#338ced", "#e76624", "#00a888", "#d28e05"];

const vars = (c: string[]) => c.map((h, i) => `--vs-c${i + 1}: ${h};`).join(" ");

/** Scoped CSS: light by default, dark under the OS setting unless the site is forced light, and under data-theme=dark. */
export const SERIES_STYLE =
  `.vs-viz { ${vars(LIGHT)} }\n` +
  `@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .vs-viz { ${vars(DARK)} } }\n` +
  `:root[data-theme="dark"] .vs-viz { ${vars(DARK)} }`;

export const seriesColor = (i: number) => `var(--vs-c${i + 1})`;
