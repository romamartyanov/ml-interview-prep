import { useEffect, useState } from "react";
import { fmt, href, type Locale } from "../i18n/locales";
import { LEVELS, TRACKS, type Level, type Track } from "../lib/levels";
import type { Labels } from "./Review";
import { loadAll } from "../lib/progress";
import { isKnown, isNew, type CardRec } from "../lib/srs";

export interface MapRow { id: string; title: string; track: Track; byLevel: Record<Level, string[]> }

/** t = ui.yaml strings under "skills."; legendHtml = rendered legend. */
export default function SkillMap({ rows, weak, t, labels, legendHtml, lang }: { rows: MapRow[]; weak: string[]; t: Record<string, string>; labels: Labels; legendHtml: string; lang: string }) {
  const [recs, setRecs] = useState<Record<string, CardRec> | null>(null);
  useEffect(() => { loadAll().then(setRecs); }, []);
  const weakSet = new Set(weak);

  const cell = (ids: string[], l: Level) => {
    if (ids.length === 0) return <td key={l} style={{ color: "var(--muted)" }}>—</td>;
    const seen = recs ? ids.filter((id) => !isNew(recs[id])).length : 0;
    const known = recs ? ids.filter((id) => isKnown(recs[id])).length : 0;
    const w = ids.filter((id) => weakSet.has(id)).length;
    const pct = Math.round((known / ids.length) * 100);
    return (
      <td key={l}>
        <div style={{ position: "relative", height: 26, borderRadius: 6, background: "var(--surface-2)", overflow: "hidden" }}
          title={fmt(t["cell"], { known, seen, total: ids.length }) + (w ? fmt(t["cell_weak"], { w }) : "")}>
          <div style={{ position: "absolute", inset: 0, width: `${(seen / ids.length) * 100}%`, background: `color-mix(in oklab, var(--${l}) 22%, var(--surface-2))` }} />
          <div style={{ position: "absolute", inset: 0, width: `${pct}%`, background: `var(--${l})`, opacity: 0.85 }} />
          <span style={{ position: "relative", padding: "0 8px", lineHeight: "26px", fontSize: 12.5, fontWeight: 600, color: pct > 50 ? "var(--bg)" : "var(--text)", fontVariantNumeric: "tabular-nums" }}>
            {known}/{ids.length}{w > 0 && <span title={t["weak_title"]} style={{ color: "var(--bad)" }}> ●{w}</span>}
          </span>
        </div>
      </td>
    );
  };

  return (
    <div>
      <div className="table-wrap card" style={{ padding: "6px 10px" }}>
        <table>
          <thead>
            <tr><th>{t["concept"]}</th>{LEVELS.map((l) => <th key={l} style={{ width: "22%" }}><span className={`badge ${l}`}>{labels.level[l]}</span></th>)}</tr>
          </thead>
          <tbody>
            {TRACKS.flatMap((tr) => {
              const rs = rows.filter((r) => r.track === tr);
              if (!rs.length) return [];
              return [
                <tr key={tr}><td colSpan={4} style={{ fontSize: 12, textTransform: "uppercase", letterSpacing: "0.06em", color: "var(--muted)", paddingTop: 14 }}>{labels.track[tr]}</td></tr>,
                ...rs.map((r) => (
                  <tr key={r.id}>
                    <td><a href={href(lang as Locale, `/c/${r.id}/`)}>{r.title}</a></td>
                    {LEVELS.map((l) => cell(r.byLevel[l], l))}
                  </tr>
                )),
              ];
            })}
          </tbody>
        </table>
      </div>
      <p className="qa-count" style={{ marginTop: 10 }} dangerouslySetInnerHTML={{ __html: legendHtml }} />
    </div>
  );
}
