import { useEffect, useRef, useState } from "react";
import { fmt } from "../i18n/locales";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/";
type Result = { id: string; name: string; ok: boolean; error?: string; code?: string };
type PyodideAPI = {
  loadPackage: (p: string | string[]) => Promise<void>;
  runPython: (code: string, opts?: { globals?: unknown }) => unknown;
  globals: { get: (k: string) => () => unknown };
  setStdout: (o: { batched: (s: string) => void }) => void;
};

let pyPromise: Promise<PyodideAPI> | null = null;
function getPyodide(cdnError: string): Promise<PyodideAPI> {
  pyPromise ??= new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = `${PYODIDE}pyodide.js`;
    s.onload = async () => {
      try {
        const py = await (window as unknown as { loadPyodide: (o: object) => Promise<PyodideAPI> }).loadPyodide({ indexURL: PYODIDE });
        await py.loadPackage("numpy");
        res(py);
      } catch (e) { rej(e); }
    };
    s.onerror = () => { pyPromise = null; rej(new Error(cdnError)); };
    document.head.appendChild(s);
  });
  return pyPromise;
}

/** t = ui.yaml strings under "drill."; testNames = localized label per test function. */
export default function DrillRunner({ slug, starter, tests, solution, t, testNames }: { slug: string; starter: string; tests: string; solution: string; t: Record<string, string>; testNames: Record<string, string> }) {
  const key = `drill:${slug}`;
  const [code, setCode] = useState(starter);
  const [status, setStatus] = useState<"idle" | "loading" | "running">("idle");
  const [results, setResults] = useState<Result[] | null>(null);
  const [out, setOut] = useState("");
  const [showSol, setShowSol] = useState(false);
  const ta = useRef<HTMLTextAreaElement>(null);

  useEffect(() => { try { const d = localStorage.getItem(key); if (d) setCode(d); } catch {} }, [key]);
  useEffect(() => { try { localStorage.setItem(key, code); } catch {} }, [key, code]);

  async function run() {
    setStatus("loading");
    setOut("");
    try {
      const py = await getPyodide(t["cdn_error"]);
      setStatus("running");
      let stdout = "";
      py.setStdout({ batched: (s) => (stdout += s + "\n") });
      const ns = py.globals.get("dict")();
      try {
        py.runPython(code, { globals: ns });
      } catch (e) {
        setResults(null);
        setOut(String(e).split("\n").slice(-8).join("\n"));
        return;
      }
      const json = py.runPython(tests, { globals: ns }) as string;
      setResults(JSON.parse(json));
      setOut(stdout.trim());
    } catch (e) {
      setOut(String(e));
    } finally {
      setStatus("idle");
    }
  }

  function onKey(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Tab") {
      e.preventDefault();
      const t = e.currentTarget, s = t.selectionStart, en = t.selectionEnd;
      const next = code.slice(0, s) + "    " + code.slice(en);
      setCode(next);
      requestAnimationFrame(() => { t.selectionStart = t.selectionEnd = s + 4; });
    } else if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      run();
    }
  }

  const passed = results?.filter((r) => r.ok).length ?? 0;
  return (
    <div>
      <textarea ref={ta} value={code} onChange={(e) => setCode(e.target.value)} onKeyDown={onKey} spellCheck={false} aria-label={t["editor_aria"]}
        style={{ width: "100%", minHeight: 380, fontFamily: "var(--mono)", fontSize: 13.5, lineHeight: 1.55, padding: 14, borderRadius: 10, border: "1px solid var(--border)", background: "var(--surface)", color: "var(--text)", tabSize: 4, resize: "vertical" }} />
      <div className="controls">
        <button className="btn primary" onClick={run} disabled={status !== "idle"}>
          {status === "loading" ? t["loading"] : status === "running" ? t["running"] : t["run"]}
        </button>
        <button className="btn" onClick={() => { if (confirm(t["reset_confirm"])) { setCode(starter); setResults(null); } }}>{t["reset"]}</button>
        <button className="btn" onClick={() => setShowSol(!showSol)}>{showSol ? t["sol_hide"] : t["sol_show"]}</button>
        {results && <strong style={{ color: passed === results.length ? "var(--ok)" : "var(--text)" }}>{fmt(t["passed"], { p: passed, n: results.length })}</strong>}
      </div>
      {results && (
        <ul className="res" style={{ marginTop: 4 }}>
          {results.map((r, i) => (
            <li key={i} style={{ padding: "6px 0" }}>
              <span style={{ color: r.ok ? "var(--ok)" : "var(--bad)", fontWeight: 700, marginRight: 8 }}>{r.ok ? "✓" : "✗"}</span>
              {testNames[r.id] ?? r.name}
              {r.error && <div style={{ fontFamily: "var(--mono)", fontSize: 12.5, color: "var(--muted)", marginLeft: 22, whiteSpace: "pre-wrap" }}>{r.code === "not_implemented" ? t["not_implemented"] : r.error}</div>}
            </li>
          ))}
        </ul>
      )}
      {out && <pre style={{ background: "var(--surface-2)", padding: 12, borderRadius: 8, fontSize: 12.5, whiteSpace: "pre-wrap", overflowX: "auto" }}>{out}</pre>}
      {showSol && <pre style={{ background: "var(--surface-2)", padding: 12, borderRadius: 8, fontSize: 13, overflowX: "auto" }}><code>{solution}</code></pre>}
    </div>
  );
}
