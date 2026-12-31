import { useLayoutEffect, useRef, useState } from "react";

/**
 * Width of a container in CSS pixels, so an SVG can use a 1:1 viewBox: text keeps its size and the drawing shrinks
 * to fit. Measured right after mount (before paint), then kept up to date by a ResizeObserver and window resizes.
 */
export function useWidth<T extends HTMLElement>(initial = 640, min = 260) {
  const ref = useRef<T>(null);
  const [w, setW] = useState(initial);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => {
      const cw = Math.round(el.getBoundingClientRect().width);
      if (cw > 0) setW(Math.max(min, cw));
    };
    measure();
    const ro = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(measure);
    ro?.observe(el);
    window.addEventListener("resize", measure);
    return () => { ro?.disconnect(); window.removeEventListener("resize", measure); };
  }, [min]);
  return [ref, w] as const;
}
