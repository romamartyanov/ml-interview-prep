import { motion, useReducedMotion } from "motion/react";
import type { CSSProperties } from "react";

export type Scheme = "diverging" | "weights";

/** Theme-aware cell colour via color-mix against the surface colour. */
export function cellStyle(v: number, maxAbs: number, scheme: Scheme, dim = false): CSSProperties {
  if (v === -Infinity) return { background: "repeating-linear-gradient(45deg, var(--surface-2) 0 4px, var(--border) 4px 6px)", color: "var(--muted)" };
  const p = Math.min(1, Math.abs(v) / (maxAbs || 1));
  const pct = Math.round((scheme === "weights" ? p : p * 0.9) * (dim ? 0.4 : 1) * 100);
  const hue = scheme === "weights" ? "var(--accent)" : v >= 0 ? "var(--pos)" : "var(--neg)";
  return { background: `color-mix(in oklab, ${hue} ${pct}%, var(--surface))`, color: dim ? "var(--muted)" : pct > 55 ? "var(--bg)" : "var(--text)" };
}

interface Props {
  m: number[][];
  rowLabels?: string[];
  colLabels?: string[];
  scheme?: Scheme;
  cell?: number;
  digits?: number;
  highlightRow?: number;
  highlightCol?: number;
  title?: string;
  onCell?: (i: number, j: number) => void;
  animKey?: string;
  /** Tooltip for −∞ cells (localized by the caller). */
  maskedTitle?: string;
}

export function Heatmap({ m, rowLabels, colLabels, scheme = "diverging", cell = 30, digits = 1, highlightRow, highlightCol, title, onCell, animKey, maskedTitle = "−∞" }: Props) {
  const reduce = useReducedMotion();
  const finite = m.flat().filter(Number.isFinite);
  const maxAbs = scheme === "weights" ? 1 : Math.max(...finite.map(Math.abs), 1e-9);
  const cols = m[0]?.length ?? 0;
  const labelW = rowLabels ? 38 : 0;
  return (
    <figure style={{ margin: 0 }}>
      {title && <figcaption style={{ fontSize: 13, color: "var(--muted)", marginBottom: 4, fontFamily: "var(--mono)" }}>{title}</figcaption>}
      <div style={{ display: "grid", gridTemplateColumns: `${labelW}px repeat(${cols}, ${cell}px)`, gap: 2, fontSize: cell < 28 ? 9.5 : 10.5, letterSpacing: "-0.02em", fontVariantNumeric: "tabular-nums" }}>
        {colLabels && (
          <>
            <span />
            {colLabels.map((c, j) => (
              <span key={j} style={{ textAlign: "center", color: j === highlightCol ? "var(--accent)" : "var(--muted)", fontWeight: j === highlightCol ? 700 : 400, overflow: "hidden", whiteSpace: "nowrap" }}>{c}</span>
            ))}
          </>
        )}
        {m.map((row, i) => (
          <Row key={i}>
            {rowLabels ? (
              <span style={{ textAlign: "right", paddingRight: 6, alignSelf: "center", color: i === highlightRow ? "var(--accent)" : "var(--muted)", fontWeight: i === highlightRow ? 700 : 400, whiteSpace: "nowrap" }}>{rowLabels[i]}</span>
            ) : <span />}
            {row.map((v, j) => {
              const hl = i === highlightRow || j === highlightCol;
              return (
                <motion.div
                  key={`${animKey}-${i}-${j}`}
                  initial={reduce ? false : { opacity: 0, scale: 0.6 }}
                  animate={{ opacity: 1, scale: 1 }}
                  transition={{ duration: 0.25, delay: reduce ? 0 : (i * cols + j) * 0.006 }}
                  onClick={onCell ? () => onCell(i, j) : undefined}
                  title={Number.isFinite(v) ? v.toFixed(4) : maskedTitle}
                  style={{
                    ...cellStyle(v, maxAbs, scheme, highlightRow !== undefined && !hl),
                    height: cell, borderRadius: 4, display: "grid", placeItems: "center",
                    cursor: onCell ? "pointer" : "default",
                  }}
                >
                  {Number.isFinite(v) ? v.toFixed(digits).replace(/^-?0\.0+$/, "0") : "−∞"}
                </motion.div>
              );
            })}
          </Row>
        ))}
      </div>
    </figure>
  );
}

const Row = ({ children }: { children: React.ReactNode }) => <>{children}</>;
