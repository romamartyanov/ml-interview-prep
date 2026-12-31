// Canvas helpers for the segmentation visualisations: theme colours read from CSS variables at runtime.
import { useEffect, useState } from "react";

export type RGB = [number, number, number];

/** A counter that changes whenever the theme may have changed (site toggle via data-theme, or the OS setting). */
export function useThemeTick(): number {
  const [n, setN] = useState(0);
  useEffect(() => {
    const bump = () => setN((x) => x + 1);
    const mo = new MutationObserver(bump);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class", "style"] });
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener("change", bump);
    bump(); // first read after mount, when the stylesheet is surely applied
    return () => { mo.disconnect(); mq.removeEventListener("change", bump); };
  }, []);
  return n;
}

let probe: CanvasRenderingContext2D | null = null;
/** Any CSS colour string → RGB, using the browser's own parser (a 1 × 1 canvas). */
function parse(css: string): RGB {
  probe ??= document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  if (!probe) return [128, 128, 128];
  probe.clearRect(0, 0, 1, 1);
  probe.fillStyle = "#808080";
  probe.fillStyle = css;
  probe.fillRect(0, 0, 1, 1);
  const d = probe.getImageData(0, 0, 1, 1).data;
  return [d[0], d[1], d[2]];
}

/** Read CSS variables (names without "--") from an element as RGB triples. */
export function readVars<K extends string>(el: Element, names: readonly K[]): Record<K, RGB> {
  const cs = getComputedStyle(el);
  const out = {} as Record<K, RGB>;
  for (const n of names) out[n] = parse(cs.getPropertyValue(`--${n}`).trim() || "#808080");
  return out;
}

/** Linear mix in sRGB: t = share of a (like color-mix(a t%, b)). */
export const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] * t + b[0] * (1 - t), a[1] * t + b[1] * (1 - t), a[2] * t + b[2] * (1 - t)];
export const css = (c: RGB) => `rgb(${Math.round(c[0])} ${Math.round(c[1])} ${Math.round(c[2])})`;
