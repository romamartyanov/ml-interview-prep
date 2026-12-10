import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ReviewCard } from "../lib/cards";
import { fmt } from "../i18n/locales";
import { LEVELS, TRACKS, type Level, type Track } from "../lib/levels";
import { exportJSON, importJSON, loadAll, persistent, save } from "../lib/progress";
import { GRADES, isDue, isNew, preview, review, type CardRec } from "../lib/srs";
import type { Grade } from "ts-fsrs";

type Mode = "due" | "all" | "weak";
const NEW_PER_SESSION = 15;

function useDepth(): Level {
  const [d, setD] = useState<Level>("senior");
  useEffect(() => {
    setD((document.documentElement.dataset.depth as Level) ?? "senior");
    const h = (e: Event) => setD((e as CustomEvent<Level>).detail);
    window.addEventListener("depthchange", h);
    return () => window.removeEventListener("depthchange", h);
  }, []);
  return d;
}

export interface Labels { level: Record<Level, string>; track: Record<Track, string>; qtype: Record<string, string> }

/** t = ui.yaml strings under "review."; labels = level / track / question-type names. */
export default function Review({ cards, weak, t, labels }: { cards: ReviewCard[]; weak: string[]; t: Record<string, string>; labels: Labels }) {
  const depth = useDepth();
  const [recs, setRecs] = useState<Record<string, CardRec> | null>(null);
  const [track, setTrack] = useState<Track | "all">("all");
  const [mode, setMode] = useState<Mode>("due");
  const [queue, setQueue] = useState<string[]>([]);
  const [revealed, setRevealed] = useState(false);
  const [draft, setDraft] = useState("");
  const [done, setDone] = useState(0);
  const [msg, setMsg] = useState("");
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => { loadAll().then(setRecs); }, []);

  const pool = useMemo(() => {
    const max = LEVELS.indexOf(depth);
    const weakSet = new Set(weak);
    return cards.filter((c) => LEVELS.indexOf(c.level) <= max && (track === "all" || c.track === track) && (mode !== "weak" || weakSet.has(c.id)));
  }, [cards, depth, track, mode, weak]);

  const counts = useMemo(() => {
    if (!recs) return { due: 0, fresh: 0 };
    const now = new Date();
    return {
      due: pool.filter((c) => recs[c.id] && !isNew(recs[c.id]) && isDue(recs[c.id], now)).length,
      fresh: pool.filter((c) => isNew(recs[c.id])).length,
    };
  }, [pool, recs]);

  // Build the queue whenever the filters change (not after every grade).
  useEffect(() => {
    if (!recs) return;
    const now = new Date();
    let ids: string[];
    if (mode === "due") {
      const due = pool.filter((c) => recs[c.id] && !isNew(recs[c.id]) && isDue(recs[c.id], now))
        .sort((a, b) => recs[a.id].card.due.localeCompare(recs[b.id].card.due));
      const fresh = pool.filter((c) => isNew(recs[c.id])).slice(0, NEW_PER_SESSION);
      ids = [...due, ...fresh].map((c) => c.id);
    } else {
      ids = pool.map((c) => c.id).sort(() => Math.random() - 0.5);
    }
    setQueue(ids);
    setRevealed(false);
    setDraft("");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pool, mode, recs === null]);

  const current = cards.find((c) => c.id === queue[0]);
  const intervals = useMemo(() => (current && recs ? preview(recs[current.id]) : {}), [current, recs]);

  const grade = useCallback(async (g: Grade) => {
    if (!current || !recs) return;
    const rec = review(recs[current.id], current.id, g);
    await save([rec]);
    setRecs({ ...recs, [current.id]: rec });
    // "Again" puts the card back a few positions in this session
    setQueue((q) => (g === 1 ? [...q.slice(1, 4), q[0], ...q.slice(4)] : q.slice(1)));
    setRevealed(false);
    setDraft("");
    setDone((d) => d + 1);
  }, [current, recs]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "TEXTAREA") return;
      if (e.key === " " && !revealed) { e.preventDefault(); setRevealed(true); }
      const g = GRADES.find((x) => x.key === e.key);
      if (g && revealed) grade(g.grade);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [revealed, grade]);

  async function doExport() {
    const blob = new Blob([await exportJSON()], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `ml-prep-progress-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  }
  async function doImport(f: File) {
    try {
      const n = await importJSON(await f.text());
      setRecs(await loadAll());
      setMsg(fmt(t["imported"], { n }));
    } catch (e) { setMsg(String(e)); }
  }

  if (!recs) return <p className="qa-count">{t["loading"]}</p>;

  return (
    <div>
      <div className="controls">
        <span className="seg" role="group" aria-label={t["mode.aria"]}>
          <button aria-pressed={mode === "due"} onClick={() => setMode("due")}>{t["mode.due"]}</button>
          <button aria-pressed={mode === "all"} onClick={() => setMode("all")}>{t["mode.all"]}</button>
          <button aria-pressed={mode === "weak"} onClick={() => setMode("weak")} disabled={weak.length === 0} title={weak.length ? "" : t["mode.weak_none"]}>{fmt(t["mode.weak"], { n: weak.length })}</button>
        </span>
        <span className="seg" role="group" aria-label={t["track.aria"]}>
          <button aria-pressed={track === "all"} onClick={() => setTrack("all")}>{t["track.all"]}</button>
          {TRACKS.map((tr) => (
            <button key={tr} aria-pressed={track === tr} onClick={() => setTrack(tr)}>{labels.track[tr]}</button>
          ))}
        </span>
      </div>
      <p className="qa-count">
        {fmt(t["stats"], { level: labels.level[depth], pool: pool.length, due: counts.due, fresh: counts.fresh, done })}
      </p>

      {!current ? (
        <div className="card" style={{ padding: 24, textAlign: "center" }}>
          <p style={{ fontSize: 18, margin: "0 0 6px" }}>{t["empty.title"]}</p>
          <p className="qa-count">{mode === "due" ? t["empty.due"] : t["empty.other"]}</p>
        </div>
      ) : (
        <div className="card" style={{ padding: "18px 20px" }}>
          <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap", marginBottom: 8 }}>
            <span className={`badge ${current.level}`}>{labels.level[current.level]}</span>
            <span className="badge type">{labels.qtype[current.type] ?? current.type}</span>
            <a href={`../c/${current.concept}/#${current.id}`} style={{ fontSize: 13.5 }}>{current.conceptTitle}</a>
            <span className="spacer" style={{ flex: 1 }} />
            <span className="qa-count">{fmt(t["left"], { n: queue.length })}</span>
          </div>
          <div style={{ fontSize: 18.5, fontWeight: 600, lineHeight: 1.45 }} dangerouslySetInnerHTML={{ __html: current.qHtml }} />
          {!revealed ? (
            <>
              <textarea value={draft} onChange={(e) => setDraft(e.target.value)} rows={4} placeholder={t["placeholder"]}
                style={{ width: "100%", marginTop: 14, padding: 10, borderRadius: 8, border: "1px solid var(--border)", background: "var(--bg)", color: "var(--text)", font: "inherit", fontSize: 15 }} />
              <div className="controls"><button className="btn primary" onClick={() => setRevealed(true)}>{t["reveal"]} <kbd style={{ opacity: 0.7 }}>{t["space"]}</kbd></button></div>
            </>
          ) : (
            <div className="qa" style={{ margin: 0 }}>
              <h5>{t["keypoints"]}</h5>
              <ul className="kp">{current.kpHtml.map((k, i) => <li key={i} dangerouslySetInnerHTML={{ __html: k }} />)}</ul>
              <details>
                <summary style={{ cursor: "pointer", color: "var(--muted)", fontSize: 14 }}>{t["answer"]}</summary>
                <div dangerouslySetInnerHTML={{ __html: current.answerHtml }} />
              </details>
              {current.followHtml.length > 0 && (
                <>
                  <h5>{t["followups"]}</h5>
                  <ul>{current.followHtml.map((k, i) => <li key={i} dangerouslySetInnerHTML={{ __html: k }} />)}</ul>
                </>
              )}
              <p className="qa-count" style={{ marginTop: 14 }}>{t["grade_prompt"]}</p>
              <div className="controls">
                {GRADES.map(({ grade: g, key }) => (
                  <button key={g} className="btn" onClick={() => grade(g)} style={{ minWidth: 92 }}>
                    {t[`grade.${g}`]} <span style={{ color: "var(--muted)", fontSize: 12 }}>· {intervals[g]} · {key}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      <div className="controls" style={{ marginTop: 28, color: "var(--muted)" }}>
        {persistent ? <span>{t["stored"]}</span> : <span style={{ color: "var(--warn)" }}>{t["not_stored"]}</span>}
        <button className="btn" onClick={doExport}>{t["export"]}</button>
        <button className="btn" onClick={() => fileRef.current?.click()}>{t["import"]}</button>
        <input ref={fileRef} type="file" accept="application/json" hidden onChange={(e) => e.target.files?.[0] && doImport(e.target.files[0])} />
        {msg && <span>{msg}</span>}
      </div>
    </div>
  );
}
