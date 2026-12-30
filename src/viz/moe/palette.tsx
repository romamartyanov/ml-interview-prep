// Expert colours. Eight categorical hues in a fixed order (validated for colour-vision deficiency on adjacent pairs,
// light and dark steps chosen separately). Experts 9–16 reuse the hues with a hatch on top, and every cell also shows
// the expert number, so colour is never the only cue.

const LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
const DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];

const vars = (c: string[]) => c.map((h, i) => `--moe-c${i + 1}: ${h};`).join(" ");

/** Scoped CSS: light by default, dark under the OS setting unless the site is forced light, and under data-theme=dark. */
export const EXPERT_STYLE =
  `.moe-viz { ${vars(LIGHT)} }\n` +
  `@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .moe-viz { ${vars(DARK)} } }\n` +
  `:root[data-theme="dark"] .moe-viz { ${vars(DARK)} }`;

export const expertFill = (e: number) => `var(--moe-c${(e % 8) + 1})`;

/** SVG patterns: a light hatch for experts 9–16 and a red hatch for dropped assignments. */
export function ExpertDefs() {
  return (
    <defs>
      <pattern id="moe-hatch-light" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <line x1="0" y1="0" x2="0" y2="5" stroke="var(--surface)" strokeWidth="1.6" opacity="0.75" />
      </pattern>
      <pattern id="moe-drop" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
        <rect width="5" height="5" fill="var(--surface)" />
        <line x1="0" y1="0" x2="0" y2="5" stroke="var(--bad)" strokeWidth="1.4" opacity="0.7" />
      </pattern>
    </defs>
  );
}
