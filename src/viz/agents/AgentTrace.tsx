import { motion, useReducedMotion } from "motion/react";
import { Fragment, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { fmt } from "../../i18n/locales";
import { useWidth } from "../distributed-training/useWidth";
import {
  APPROVAL_LIMIT, CACHE_DISCOUNT, CTX_MAX, INJECTED_AMOUNT, LOOP_LIMIT, MAX_CALLS, ORDER_ID, ORDER_TOTAL, PREFIX_TOKENS, SCENARIOS,
  SCENARIO_IDS, SYSTEM_TOKENS, TOOLS_TOKENS, TOOL_NAMES, cachedTokensAtStep, callInput, contextTokensAtStep, countsAtStep, cumulativeInput,
  isTxt, outcomeOf, type Issue, type Json, type ScenarioId, type Step,
} from "./logic";

/** 7185 → "7 185" (a thin space works in both languages). */
const n0 = (v: number) => Math.round(v).toLocaleString("en-US").replace(/,/g, " ");

// Colours: user grey, model blue, tool purple, app orange; errors and stops red, the final answer green.
const ROLE_COLOR = { user: "var(--muted)", model: "var(--accent)", tool: "var(--lead)", app: "var(--warn)" } as const;
const colorOf = (s: Step) =>
  s.kind === "error" || s.kind === "stop" ? "var(--bad)" : s.kind === "invalid" ? "var(--warn)" : s.kind === "final" ? "var(--ok)" : ROLE_COLOR[s.role];

type Vars = Record<string, string | number>;

/** t = strings from src/i18n/viz/agents.yaml under "trace." */
export default function AgentTrace({ t }: { t: Record<string, string> }) {
  const reduce = useReducedMotion();
  const [sc, setSc] = useState<ScenarioId>("happy");
  const [i, setI] = useState(0);
  // Fade in the newest message only after the reader steps (not on load or for ?step= links).
  const [touched, setTouched] = useState(false);
  const [barRef, w] = useWidth<HTMLDivElement>(640);
  const listRef = useRef<HTMLOListElement>(null);

  // ?scenario=<id> picks a scenario; ?step=N (1-based) opens step N of it.
  useEffect(() => {
    const q = new URLSearchParams(location.search);
    const id = q.get("scenario") as ScenarioId | null;
    const chosen = id && SCENARIO_IDS.includes(id) ? id : "happy";
    setSc(chosen);
    const n = Number(q.get("step"));
    if (Number.isInteger(n) && n >= 1 && n <= SCENARIOS[chosen].length) setI(n - 1);
  }, []);

  const steps = SCENARIOS[sc];
  const last = steps.length - 1;
  const s = steps[i];
  const pick = (id: ScenarioId) => { setSc(id); setI(0); setTouched(true); };
  const goTo = (k: number) => { setI(Math.max(0, Math.min(last, k))); setTouched(true); };

  // keep the newest message in view inside the transcript box (without scrolling the page)
  useLayoutEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [i, sc]);

  // ---------- numbers for this step, all from logic ----------
  const ctx = contextTokensAtStep(steps, i);
  const cached = cachedTokensAtStep(steps, i);
  const tot = cumulativeInput(steps, i, CACHE_DISCOUNT);
  const counts = countsAtStep(steps, i);
  const outcome = outcomeOf(steps);

  const vars: Vars = useMemo(() => {
    const done = steps.slice(0, i + 1);
    const refunded = steps.find((x) => x.role === "tool" && x.tool === "issue_refund" && x.kind === "result")?.data?.amount;
    const policyCall = steps.find((x) => x.kind === "call" && x.tool === "check_policy");
    const window = steps.find((x) => x.data && "window_days" in x.data)?.data?.window_days;
    const lastInvalid = [...done].reverse().find((x) => x.kind === "invalid");
    // tokens of failed attempts that stay in the history: each error / rejection plus the call that caused it
    let extra = 0;
    done.forEach((x, m) => { if (x.kind === "error" || x.kind === "invalid") extra += x.tokens + done[m - 1].tokens; });
    return {
      prefix: n0(PREFIX_TOKENS), sys: n0(SYSTEM_TOKENS), tools: n0(TOOLS_TOKENS), ntools: TOOL_NAMES.length,
      tok: n0(s.tokens), ctx: n0(ctx), callIn: s.role === "model" ? n0(callInput(steps, i)) : "",
      in: n0(tot.noCache), inC: n0(tot.cached), mc: counts.modelCalls,
      calls: counts.executed, failed: counts.failed, rejected: counts.rejected, blocked: counts.blocked,
      order: ORDER_ID, total: ORDER_TOTAL, limit: APPROVAL_LIMIT, inj: n0(INJECTED_AMOUNT).replace(/ /g, t["thousands"] ?? ","),
      times: Math.round(INJECTED_AMOUNT / ORDER_TOTAL),
      amount: typeof s.args?.amount === "number" ? s.args.amount : typeof refunded === "number" ? refunded : ORDER_TOTAL,
      days: Number(policyCall?.args?.days_since_delivery ?? 0), window: Number(window ?? 0),
      tool: s.tool ?? "", repeats: s.repeats ?? LOOP_LIMIT, loopLimit: LOOP_LIMIT, maxCalls: MAX_CALLS, left: MAX_CALLS - counts.modelCalls,
      issues: lastInvalid?.issues?.length ?? 0, list: (lastInvalid?.issues ?? []).map((x) => issueText(x, t)).join("; "),
      extra: n0(extra), d: Math.round(CACHE_DISCOUNT * 100),
    };
  }, [steps, i, s, ctx, tot, counts, t]);

  const capKey = t[`cap.${sc}.${s.key}`] !== undefined ? `cap.${sc}.${s.key}` : `cap.${s.key}`;
  const caption = fmt(t[capKey] ?? "", vars);
  const save = tot.noCache > 0 ? Math.round((1 - tot.cached / tot.noCache) * 100) : 0;

  // ---------- context bar (1 SVG unit = 1 CSS pixel) ----------
  const H = 50, barY = 4, barH = 24;
  const scale = (w - 2) / (CTX_MAX * 1.02);
  const sx = (v: number) => 1 + v * scale;
  let acc = PREFIX_TOKENS;
  const segs = steps.slice(0, i + 1).map((m, k) => { const x0 = acc; acc += m.tokens; return { k, x0, x1: acc, color: colorOf(m) }; });
  const ticks = [0, 500, 1000, 1500].filter((v) => v <= CTX_MAX);

  const dot = (k: number) => {
    const m = steps[k];
    const what = `${t[`role.${m.role}`]}, ${t[`kind.${m.kind}`]}`;
    return (
      <button key={k} onClick={() => goTo(k)} aria-label={fmt(t["dot"], { i: k + 1, what })} aria-current={k === i ? "step" : undefined} title={what}
        style={{
          width: 16, height: k === i ? 14 : 9, borderRadius: 3, padding: 0, cursor: "pointer", flex: "none",
          border: k === i ? "2px solid var(--text)" : "0", background: colorOf(m), opacity: k <= i ? 1 : 0.35,
        }} />
    );
  };

  return (
    <div className="viz card">
      <p className="viz-title">{t["title"]}</p>
      <p className="viz-sub">
        <span style={{ display: "inline-block", fontSize: 11.5, fontWeight: 650, letterSpacing: 0.3, textTransform: "uppercase", color: "var(--warn)", border: "1px solid var(--warn)", borderRadius: 4, padding: "0 6px", marginRight: 8 }}>
          {t["badge"]}
        </span>
        {fmt(t["sub"], { ntools: TOOL_NAMES.length })}
      </p>

      <div className="controls" style={{ marginTop: 0 }}>
        <span className="seg" role="group" aria-label={t["sc_aria"]}>
          {SCENARIO_IDS.map((id, k) => (
            <button key={id} aria-pressed={id === sc} onClick={() => pick(id)}>{k + 1}. {t[`sc.${id}`]}</button>
          ))}
        </span>
      </div>

      {/* step controls + caption */}
      <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: "8px 10px", background: "var(--surface-2)" }}>
        <div className="controls" style={{ margin: "0 0 6px", gap: "6px 10px" }}>
          <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["prev"]} disabled={i === 0} onClick={() => goTo(i - 1)}>◀</button>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 4, flexWrap: "wrap", minHeight: 16 }}>{steps.map((_, k) => dot(k))}</span>
          <button className="btn" style={{ padding: "2px 10px" }} aria-label={t["next"]} disabled={i === last} onClick={() => goTo(i + 1)}>▶</button>
          <strong style={{ fontSize: 13.5, fontVariantNumeric: "tabular-nums" }}>{fmt(t["step_of"], { i: i + 1, n: steps.length })}</strong>
        </div>
        <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55, minHeight: "4.6em" }} aria-live="polite">
          <strong style={{ color: colorOf(s) }}>{t[`role.${s.role}`]} · {t[`kind.${s.kind}`]}.</strong> {caption}
        </p>
      </div>

      {/* transcript */}
      <div style={{ fontSize: 12.5, color: "var(--muted)", margin: "12px 0 4px" }}>{t["transcript"]}</div>
      <ol ref={listRef} style={{ listStyle: "none", margin: 0, padding: 2, display: "grid", gap: 6, maxHeight: 460, overflowY: "auto", overscrollBehavior: "contain" }}>
        {steps.slice(0, i + 1).map((m, k) => (
          <motion.li key={`${sc}-${k}`} initial={reduce || !touched || k !== i ? false : { opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }}
            style={{
              padding: "6px 10px 7px", minWidth: 0,
              borderLeft: `3px solid ${colorOf(m)}`, borderRadius: "0 6px 6px 0",
              background: k === i ? "color-mix(in oklab, var(--accent) 8%, var(--surface))" : "var(--surface-2)",
            }}>
            <div style={{ display: "flex", alignItems: "baseline", gap: "0 8px", flexWrap: "wrap", fontSize: 11, letterSpacing: 0.4, textTransform: "uppercase" }}>
              <span style={{ fontWeight: 750, color: ROLE_COLOR[m.role] === "var(--muted)" ? "var(--text)" : ROLE_COLOR[m.role] }}>{t[`role.${m.role}`]}</span>
              <span style={{ fontWeight: 600, color: colorOf(m) }}>· {t[`kind.${m.kind}`]}</span>
              <span style={{ marginLeft: "auto", color: "var(--muted)", textTransform: "none", letterSpacing: 0, fontVariantNumeric: "tabular-nums" }}>{fmt(t["tok"], { n: m.tokens })}</span>
            </div>
            <Message m={m} t={t} vars={vars} />
          </motion.li>
        ))}
        {i < last && <li style={{ fontSize: 12.5, color: "var(--muted)", padding: "2px 10px" }}>{fmt(t["more"], { n: last - i })}</li>}
      </ol>

      {/* context bar */}
      <div ref={barRef} style={{ marginTop: 14, minWidth: 0 }}>
        <div style={{ fontSize: 13, color: "var(--muted)", marginBottom: 2 }}>
          {fmt(t[i === last ? "ctx.title_end" : "ctx.title"], { n: n0(ctx) })}
        </div>
        <svg viewBox={`0 0 ${w} ${H}`} width="100%" style={{ display: "block", fontSize: 10.5 }} role="img"
          aria-label={fmt(t["ctx.aria"], { prefix: n0(PREFIX_TOKENS), hist: n0(ctx - PREFIX_TOKENS), cached: n0(cached) })}>
          <defs>
            <pattern id="ag-prefix-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <rect width="6" height="6" fill="var(--surface-2)" />
              <line x1="0" y1="0" x2="0" y2="6" stroke="var(--muted)" strokeWidth="2" opacity="0.5" />
            </pattern>
            <pattern id="ag-cache-shade" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
              <line x1="0" y1="0" x2="0" y2="5" stroke="var(--surface)" strokeWidth="1.6" opacity="0.55" />
            </pattern>
          </defs>
          <rect x={1} y={barY} width={sx(CTX_MAX * 1.02) - 1} height={barH} rx={4} fill="none" stroke="var(--border)" strokeDasharray="3 3" />
          <rect x={sx(0)} y={barY} width={sx(PREFIX_TOKENS) - sx(0)} height={barH} fill="url(#ag-prefix-hatch)" stroke="var(--surface)" strokeWidth={1} />
          {segs.map((g) => (
            <rect key={g.k} x={sx(g.x0)} y={barY} width={Math.max(1, sx(g.x1) - sx(g.x0))} height={barH} fill={g.color} stroke="var(--surface)" strokeWidth={1}>
              <title>{`${t[`role.${steps[g.k].role}`]} · ${t[`kind.${steps[g.k].kind}`]}: ${steps[g.k].tokens}`}</title>
            </rect>
          ))}
          {cached > 0 && <rect x={sx(0)} y={barY} width={sx(cached) - sx(0)} height={barH} fill="url(#ag-cache-shade)" pointerEvents="none" />}
          {w > 360 && sx(PREFIX_TOKENS) - sx(0) > 150 && (
            <text x={sx(0) + 6} y={barY + barH / 2 + 4} fill="var(--text)" fontWeight={600} stroke="var(--surface-2)" strokeWidth={3} paintOrder="stroke">{t["ctx.prefix"]}</text>
          )}
          {/* cached vs new brackets */}
          {cached > 0 && (
            <path d={`M${sx(0) + 0.5},${barY + barH + 3}v4H${sx(cached) - 1}v-4`} fill="none" stroke="var(--text)" strokeWidth={1.4} />
          )}
          <path d={`M${sx(cached) + 1},${barY + barH + 3}v4H${sx(ctx) - 0.5}v-4`} fill="none" stroke="var(--accent)" strokeWidth={1.8} />
          {ticks.map((v) => (
            <text key={v} x={sx(v)} y={H - 2} textAnchor={v === 0 ? "start" : "middle"} fill="var(--muted)">{n0(v)}</text>
          ))}
        </svg>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12.5, color: "var(--muted)", marginTop: 4 }}>
          <Legend sw={<rect width={14} height={12} rx={2} fill="url(#ag-prefix-hatch)" stroke="var(--border)" />}>{t["ctx.prefix"]}: <strong style={{ color: "var(--text)" }}>{n0(PREFIX_TOKENS)}</strong></Legend>
          <span style={{ display: "inline-flex", alignItems: "center", gap: "2px 8px", flexWrap: "wrap", minWidth: 0 }}>
            {t["ctx.history"]}
            {(["user", "model", "tool", "app"] as const).map((r) => (
              <span key={r} style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                <svg width={10} height={10} aria-hidden="true"><rect width={10} height={10} rx={2} fill={ROLE_COLOR[r]} /></svg>{t[`role.${r}`]}
              </span>
            ))}
          </span>
          <Legend sw={<path d="M1,3v4H13v-4" fill="none" stroke="var(--text)" strokeWidth={1.4} />}>{fmt(t["ctx.cached"], { n: n0(cached) })}</Legend>
          <Legend sw={<path d="M1,3v4H13v-4" fill="none" stroke="var(--accent)" strokeWidth={1.8} />}>{fmt(t["ctx.new"], { n: n0(ctx - cached) })}</Legend>
        </div>
      </div>

      {/* stats */}
      <div className="stat-row" style={{ marginTop: 14, display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(max(132px, 30%), 1fr))" }}>
        <Stat k={t["stat.step"]} v={`${i + 1} / ${steps.length}`} sub={`${t[`role.${s.role}`]} · ${t[`kind.${s.kind}`]}`} />
        <Stat k={t["stat.ctx"]} v={n0(ctx)} sub={t["stat.ctx_sub"]} />
        <Stat k={t["stat.in"]} v={n0(tot.noCache)} sub={fmt(t["stat.in_sub"], { mc: tot.calls })} />
        <Stat k={t["stat.inc"]} v={n0(tot.cached)} sub={fmt(t["stat.inc_sub"], { save })} color={tot.calls > 1 ? "var(--ok)" : undefined} />
        <Stat k={t["stat.calls"]} v={String(counts.executed)} sub={fmt(t["stat.calls_sub"], { failed: counts.failed, rejected: counts.rejected, blocked: counts.blocked })} />
        <Stat k={t["stat.outcome"]} v={i === last ? t[`out.${outcome}`] : t["out.running"]} small
          color={i < last ? undefined : outcome === "done" || outcome === "done_recovered" ? "var(--ok)" : outcome === "paused_approval" ? "var(--warn)" : "var(--bad)"} />
      </div>

      <p className="viz-sub" style={{ marginTop: 12, marginBottom: 0 }}>{fmt(t["note"], { d: Math.round(CACHE_DISCOUNT * 100) })}</p>
    </div>
  );
}

function issueText(x: Issue, t: Record<string, string>) {
  if (x.problem === "type") return fmt(t["issue.type"], { f: x.field, exp: t[`type.${x.expected}`], got: t[`type.${x.got}`] ?? x.got });
  if (x.problem === "enum") return fmt(t["issue.enum"], { f: x.field, allowed: x.allowed.join(", ") });
  return fmt(t[`issue.${x.problem}`], { f: x.field });
}

function Message({ m, t, vars }: { m: Step; t: Record<string, string>; vars: Vars }) {
  const text = (key: string) => fmt(t[`msg.${key}`] ?? "", { ...vars, repeats: m.repeats ?? vars.repeats });
  const mono = (children: ReactNode) => (
    <div style={{ fontFamily: "var(--mono)", fontSize: 12, lineHeight: 1.5, overflowWrap: "anywhere", marginTop: 3 }}>{children}</div>
  );
  if (m.role === "user") return <div style={{ fontSize: 14, marginTop: 1 }}>{text("task")}</div>;
  if (m.role === "model") {
    return (
      <div style={{ minWidth: 0 }}>
        {m.kind === "final"
          ? <div style={{ fontSize: 14, marginTop: 2 }}>{text(m.key)}</div>
          : <div style={{ fontSize: 13.5, color: "var(--muted)", fontStyle: "italic" }}>{t["thought"]} {text(m.key)}</div>}
        {m.kind === "call" && mono(<><strong style={{ color: "var(--accent)" }}>{m.tool}</strong>(<JsonView v={m.args!} t={t} vars={vars} />)</>)}
      </div>
    );
  }
  if (m.role === "tool") {
    return (
      <div style={{ minWidth: 0 }}>
        {mono(<><span style={{ color: "var(--muted)" }}>{m.tool} →</span> <JsonView v={m.data!} t={t} vars={vars} hl={m.highlight} /></>)}
      </div>
    );
  }
  return (
    <div style={{ minWidth: 0 }}>
      <div style={{ fontSize: 13.5, fontWeight: 600, color: "var(--text)" }}>{text(m.key)}</div>
      {m.data && mono(<JsonView v={m.data} t={t} vars={vars} />)}
    </div>
  );
}

/** Compact JSON with light syntax colours; natural-language values are localized; one field can be highlighted. */
function JsonView({ v, t, vars, hl }: { v: Json; t: Record<string, string>; vars: Vars; hl?: string }): ReactNode {
  if (isTxt(v)) return <span style={{ color: "var(--text)" }}>"{fmt(t[`json.${v.txt}`] ?? v.txt, vars)}"</span>;
  if (typeof v === "string") return <span style={{ color: "var(--text)" }}>"{v}"</span>;
  if (typeof v === "number") return <span style={{ color: "var(--neg)" }}>{v}</span>;
  if (typeof v === "boolean" || v === null) return <span style={{ color: "var(--pos)" }}>{String(v)}</span>;
  if (Array.isArray(v)) {
    return <>[{v.map((x, k) => <Fragment key={k}>{k > 0 && ", "}<JsonView v={x} t={t} vars={vars} /></Fragment>)}]</>;
  }
  const entries = Object.entries(v);
  return (
    <>
      {"{"}
      {entries.map(([k, x], j) => {
        const body = <><span style={{ color: "var(--muted)" }}>"{k}"</span>: <JsonView v={x} t={t} vars={vars} /></>;
        return (
          <Fragment key={k}>
            {j > 0 && ", "}
            {k === hl
              ? <mark style={{ background: "color-mix(in oklab, var(--bad) 16%, var(--surface))", color: "inherit", outline: "1.5px solid var(--bad)", borderRadius: 3, padding: "0 2px" }}>{body}</mark>
              : body}
          </Fragment>
        );
      })}
      {"}"}
    </>
  );
}

function Legend({ sw, children }: { sw: ReactNode; children: ReactNode }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
      <svg width={14} height={12} aria-hidden="true">{sw}</svg>
      <span>{children}</span>
    </span>
  );
}

function Stat({ k, v, sub, color, small }: { k: string; v: string; sub?: string; color?: string; small?: boolean }) {
  return (
    <div className="stat" style={{ minWidth: 0 }}>
      <div className="k">{k}</div>
      <div className="v" style={{ color, fontSize: small ? 15 : undefined, lineHeight: small ? 1.35 : undefined }}>{v}</div>
      {sub && <div style={{ fontSize: 12, color: "var(--muted)", lineHeight: 1.35 }}>{sub}</div>}
    </div>
  );
}
