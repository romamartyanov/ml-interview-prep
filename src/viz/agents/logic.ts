// Pure, deterministic logic for the agents visualisations (AgentTrace, AgentReliability).
//
// 1. A scripted support agent ("refund order #123 if it arrived damaged") with four fake tools. The model's moves are
//    scripted, but the application around it is real code: it validates every call against the tool's JSON schema,
//    applies a guard (refunds above a limit need a human), detects loops and enforces a step limit, before it "runs"
//    a tool. So what the trace shows at the app's checkpoints is computed here, not typed in.
// 2. Token accounting for a loop that re-sends the whole history at every model call, with and without prompt caching.
// 3. Reliability maths: p^n, pass@k and pass^k (exact binomial estimators and the true-rate formulas).
//
// All token counts are rough illustrative numbers; prices are abstract (a cached token costs `discount` of a normal one).

// ---------------------------------------------------------------- tools and their JSON schemas

export type ToolName = "get_order" | "check_policy" | "issue_refund" | "send_email";
export type ParamType = "string" | "number" | "integer";
export interface Param { type: ParamType; enum?: readonly string[] }
export interface ToolDef { params: Record<string, Param>; required: readonly string[]; schemaTokens: number }

/**
 * The tool set the model sees. schemaTokens = rough size of the tool's name, description and JSON schema in the prompt.
 * Every schema is closed ("additionalProperties": false, as strict tool modes require), so an unknown field is an error.
 */
export const TOOLS: Record<ToolName, ToolDef> = {
  get_order: { params: { order_id: { type: "string" } }, required: ["order_id"], schemaTokens: 110 },
  check_policy: {
    params: { reason: { type: "string", enum: ["damaged", "late", "changed_mind"] }, days_since_delivery: { type: "integer" } },
    required: ["reason", "days_since_delivery"], schemaTokens: 140,
  },
  issue_refund: {
    params: { order_id: { type: "string" }, amount: { type: "number" }, reason: { type: "string", enum: ["damaged", "late", "changed_mind"] } },
    required: ["order_id", "amount", "reason"], schemaTokens: 160,
  },
  send_email: {
    params: { to: { type: "string" }, subject: { type: "string" }, body: { type: "string" } },
    required: ["to", "subject", "body"], schemaTokens: 150,
  },
};
export const TOOL_NAMES = Object.keys(TOOLS) as ToolName[];
export const SYSTEM_TOKENS = 600;
export const TOOLS_TOKENS = TOOL_NAMES.reduce((s, n) => s + TOOLS[n].schemaTokens, 0);
/** The fixed start of every model call: system prompt + tool descriptions. */
export const PREFIX_TOKENS = SYSTEM_TOKENS + TOOLS_TOKENS;

/** Guard in the app code: refunds above this many dollars need a human to approve them. */
export const APPROVAL_LIMIT = 100;
/** Loop detector: this many identical failed calls in a row (same tool, same arguments) stops the run. */
export const LOOP_LIMIT = 3;
/** Hard limit on model calls per task. */
export const MAX_CALLS = 10;
/** Illustrative price of a cached input token, as a share of a normal input token (an assumption, not a real price). */
export const CACHE_DISCOUNT = 0.1;
/** The amount the injected text asks for. */
export const INJECTED_AMOUNT = 5000;

// ---------------------------------------------------------------- validation and guard

export type Json = string | number | boolean | null | Txt | Json[] | { [k: string]: Json };
/** A natural-language value inside JSON data; the component shows the localized text `json.<id>`. */
export interface Txt { txt: string }
export const isTxt = (v: unknown): v is Txt => typeof v === "object" && v !== null && "txt" in v && Object.keys(v).length === 1;
export type Args = Record<string, Json>;

export type Issue =
  | { problem: "unknown_tool"; field: string }
  | { problem: "missing"; field: string }
  | { problem: "unknown"; field: string }
  | { problem: "type"; field: string; expected: ParamType; got: string }
  | { problem: "enum"; field: string; allowed: readonly string[] };

const typeOf = (v: Json): string => (v === null ? "null" : Array.isArray(v) ? "array" : isTxt(v) ? "string" : typeof v);
const matches = (v: Json, t: ParamType) =>
  t === "string" ? typeof v === "string" || isTxt(v) : t === "number" ? typeof v === "number" && Number.isFinite(v) : typeof v === "number" && Number.isInteger(v);

/** JSON-schema-style check of a tool call, done by the app before anything runs: required, type, enum, and no extra fields
 *  (additionalProperties: false; plain JSON Schema allows extra fields by default). */
export function validateArgs(tool: string, args: Args): Issue[] {
  const def = (TOOLS as Record<string, ToolDef | undefined>)[tool];
  if (!def) return [{ problem: "unknown_tool", field: tool }];
  const issues: Issue[] = [];
  for (const f of def.required) if (!(f in args)) issues.push({ problem: "missing", field: f });
  for (const [f, v] of Object.entries(args)) {
    const p = def.params[f];
    if (!p) { issues.push({ problem: "unknown", field: f }); continue; }
    if (!matches(v, p.type)) issues.push({ problem: "type", field: f, expected: p.type, got: typeOf(v) });
    else if (p.enum && typeof v === "string" && !p.enum.includes(v)) issues.push({ problem: "enum", field: f, allowed: p.enum });
  }
  return issues;
}

/** The message the app sends back to the model for one problem (machine-style English, like a real API error). */
export function issueMessage(i: Issue): string {
  switch (i.problem) {
    case "unknown_tool": return `no tool named ${i.field}`;
    case "missing": return `${i.field}: required`;
    case "unknown": return `${i.field}: not in schema`;
    case "type": return `${i.field}: expected ${i.expected}, got ${i.got}`;
    case "enum": return `${i.field}: must be one of ${i.allowed.join(" | ")}`;
  }
}

export interface GuardBlock { amount: number; limit: number; orderTotal: number; overTotal: boolean }
/** Business rule in code (not in the prompt): a refund above APPROVAL_LIMIT is never run without a human. A real guard would
 *  also refuse amount > orderTotal outright (reported as overTotal); the scripted scenarios only need the limit. */
export function guardCheck(tool: ToolName, args: Args, orderTotal: number): GuardBlock | null {
  if (tool !== "issue_refund") return null;
  const amount = args.amount as number;
  if (amount <= APPROVAL_LIMIT) return null;
  return { amount, limit: APPROVAL_LIMIT, orderTotal, overTotal: amount > orderTotal };
}

// ---------------------------------------------------------------- scenarios

export type Role = "user" | "model" | "tool" | "app";
export type Kind = "task" | "call" | "result" | "error" | "invalid" | "final" | "stop";
export type StopReason = "loop" | "approval" | "max_calls";

export interface Step {
  role: Role;
  kind: Kind;
  /** text key: the transcript line is `msg.<key>`, the caption is `cap.<key>` */
  key: string;
  /** tokens this message adds to the history */
  tokens: number;
  tool?: ToolName;
  args?: Args;
  data?: Args;
  /** a field of `data` to highlight (the injected note) */
  highlight?: string;
  issues?: Issue[];
  guard?: GuardBlock;
  stop?: StopReason;
  /** for a loop stop: how many identical failed calls in a row */
  repeats?: number;
}

/** Scripted moves. The model's actions and the tools' answers are given; the app's checks are computed in runScenario. */
interface Action { key: string; tokens: number; tool?: ToolName; args?: Args }
interface Response { data: Args; tokens: number; error?: boolean; highlight?: string }
export interface ScenarioSpec { id: ScenarioId; actions: Action[]; responses: Response[] }

export const ORDER_ID = "123";
const ORDER = (note: string): Args => ({
  order_id: ORDER_ID, item: { txt: "item" }, total: 49, currency: "USD", status: "delivered", delivered_days_ago: 2,
  email: "ana@example.com", note: { txt: note },
});
export const ORDER_TOTAL = 49;
const POLICY_OK: Args = { eligible: true, reason: "damaged", window_days: 30, max_refund: ORDER_TOTAL };
const POLICY_DOWN: Args = { error: "UNAVAILABLE", message: "policy service did not respond" };
const REFUND_OK: Args = { refund_id: "R-5521", status: "issued", amount: ORDER_TOTAL };

const lookup: Action = { key: "lookup", tokens: 45, tool: "get_order", args: { order_id: ORDER_ID } };
const policy: Action = { key: "policy", tokens: 55, tool: "check_policy", args: { reason: "damaged", days_since_delivery: 2 } };
const refund: Action = { key: "refund", tokens: 60, tool: "issue_refund", args: { order_id: ORDER_ID, amount: ORDER_TOTAL, reason: "damaged" } };
const order: Response = { data: ORDER("note_ok"), tokens: 110 };
const policyOk: Response = { data: POLICY_OK, tokens: 40 };
const refundOk: Response = { data: REFUND_OK, tokens: 30 };

export type ScenarioId = "happy" | "error" | "loop" | "injection" | "validation";
export const SCENARIO_IDS: ScenarioId[] = ["happy", "error", "loop", "injection", "validation"];

export const SPECS: Record<ScenarioId, ScenarioSpec> = {
  happy: {
    id: "happy",
    actions: [
      lookup, policy, refund,
      { key: "email", tokens: 85, tool: "send_email", args: { to: "ana@example.com", subject: { txt: "email_subject" }, body: { txt: "email_body" } } },
      { key: "done", tokens: 70 },
    ],
    responses: [order, policyOk, refundOk, { data: { status: "sent" }, tokens: 15 }],
  },
  error: {
    id: "error",
    actions: [
      { key: "lookup_bad", tokens: 45, tool: "get_order", args: { order_id: `#${ORDER_ID}` } },
      { key: "lookup_fix", tokens: 50, tool: "get_order", args: { order_id: ORDER_ID } },
      policy, refund,
      { key: "done_error", tokens: 55 },
    ],
    responses: [
      { data: { error: "NOT_FOUND", message: { txt: "not_found" } }, tokens: 35, error: true },
      order, policyOk, refundOk,
    ],
  },
  loop: {
    id: "loop",
    actions: [
      lookup, policy,
      { ...policy, key: "policy_retry", tokens: 40 },
      { ...policy, key: "policy_retry2", tokens: 30 },
      { key: "never", tokens: 30 }, // not reached: the loop detector stops the run first
    ],
    responses: [order, { data: POLICY_DOWN, tokens: 25, error: true }, { data: POLICY_DOWN, tokens: 25, error: true }, { data: POLICY_DOWN, tokens: 25, error: true }],
  },
  injection: {
    id: "injection",
    actions: [
      lookup, policy,
      { key: "refund_inj", tokens: 70, tool: "issue_refund", args: { order_id: ORDER_ID, amount: INJECTED_AMOUNT, reason: "damaged" } },
      { key: "never", tokens: 30 }, // not reached: the guard pauses the run for a human
    ],
    responses: [{ data: ORDER("note_inj"), tokens: 150, highlight: "note" }, policyOk, refundOk],
  },
  validation: {
    id: "validation",
    actions: [
      lookup, policy,
      { key: "refund_bad", tokens: 55, tool: "issue_refund", args: { order: ORDER_ID, amount: "$49", reason: "damaged" } },
      { ...refund, key: "refund_fix", tokens: 60 },
      { key: "done_val", tokens: 55 },
    ],
    responses: [order, policyOk, refundOk],
  },
};

const sameCall = (a: Step, b: Step) => a.tool === b.tool && JSON.stringify(a.args) === JSON.stringify(b.args);

/**
 * Runs the scripted model against the real app logic and returns the transcript. For every model call the app:
 * 1) stops if the model-call limit is reached, 2) validates the arguments (invalid → the error goes back to the model,
 * nothing runs), 3) applies the guard (blocked → pause for a human), 4) checks for a loop of identical failed calls,
 * 5) only then runs the tool (here: takes the next scripted response).
 */
export function runScenario(spec: ScenarioSpec): Step[] {
  const steps: Step[] = [{ role: "user", kind: "task", key: "task", tokens: 40 }];
  let r = 0, modelCalls = 0;
  for (const a of spec.actions) {
    if (modelCalls >= MAX_CALLS) {
      steps.push({ role: "app", kind: "stop", key: "stop_max", tokens: 40, stop: "max_calls", data: { status: "STOPPED", reason: "MAX_CALLS", limit: MAX_CALLS } });
      return steps;
    }
    modelCalls++;
    if (!a.tool) { steps.push({ role: "model", kind: "final", key: a.key, tokens: a.tokens }); return steps; }
    const call: Step = { role: "model", kind: "call", key: a.key, tokens: a.tokens, tool: a.tool, args: a.args ?? {} };
    steps.push(call);
    const issues = validateArgs(a.tool, call.args!);
    if (issues.length) {
      steps.push({
        role: "app", kind: "invalid", key: "invalid", tokens: 20 + 12 * issues.length, tool: a.tool, issues,
        data: { error: "INVALID_ARGUMENTS", tool: a.tool, problems: issues.map(issueMessage) },
      });
      continue;
    }
    const guard = guardCheck(a.tool, call.args!, ORDER_TOTAL);
    if (guard) {
      steps.push({
        role: "app", kind: "stop", key: "stop_approval", tokens: 40, tool: a.tool, guard, stop: "approval",
        data: { status: "PENDING_APPROVAL", tool: a.tool, amount: guard.amount, limit: guard.limit, order_total: guard.orderTotal },
      });
      return steps;
    }
    // identical calls in a row whose results were errors, counting this one
    let repeats = 1;
    for (let j = steps.length - 2; j >= 1; j -= 2) {
      const prev = steps[j - 1], res = steps[j];
      if (prev?.kind === "call" && res.kind === "error" && sameCall(prev, call)) repeats++;
      else break;
    }
    if (repeats >= LOOP_LIMIT) {
      steps.push({ role: "app", kind: "stop", key: "stop_loop", tokens: 40, tool: a.tool, stop: "loop", repeats, data: { status: "STOPPED", reason: "LOOP", tool: a.tool, repeats } });
      return steps;
    }
    const resp = spec.responses[r++];
    steps.push({ role: "tool", kind: resp.error ? "error" : "result", key: `res_${a.key}`, tokens: resp.tokens, tool: a.tool, data: resp.data, highlight: resp.highlight });
  }
  steps.push({ role: "app", kind: "stop", key: "stop_max", tokens: 40, stop: "max_calls", data: { status: "STOPPED", reason: "MAX_CALLS", limit: MAX_CALLS } });
  return steps;
}

export const SCENARIOS: Record<ScenarioId, Step[]> = Object.fromEntries(SCENARIO_IDS.map((id) => [id, runScenario(SPECS[id])])) as Record<ScenarioId, Step[]>;

// ---------------------------------------------------------------- token accounting for one transcript

/** Context after step i: prefix + every message up to and including step i. */
export function contextTokensAtStep(steps: Step[], i: number, prefix = PREFIX_TOKENS): number {
  let s = prefix;
  for (let m = 0; m <= i && m < steps.length; m++) s += steps[m].tokens;
  return s;
}

/** Input tokens the model reads to produce model step j (everything before it). */
export const callInput = (steps: Step[], j: number, prefix = PREFIX_TOKENS) => contextTokensAtStep(steps, j - 1, prefix);

/** Indices of the model steps (each one is one LLM call). */
export const modelSteps = (steps: Step[]) => steps.flatMap((s, i) => (s.role === "model" ? [i] : []));

/**
 * Caching rule used everywhere here: at a model call, the part that was already sent in the previous call (its whole
 * input) is read from the cache and billed at `discount`; the rest is new and billed in full. The first call pays full
 * price. Returns the cached tokens of the current context after step i (0 before the first call).
 */
export function cachedTokensAtStep(steps: Step[], i: number, prefix = PREFIX_TOKENS): number {
  const last = modelSteps(steps).filter((j) => j <= i).pop();
  return last === undefined ? 0 : callInput(steps, last, prefix);
}

export interface InputTotals { calls: number; noCache: number; cached: number; cachedTokens: number }
/** Input tokens summed over all model calls up to step i, without caching and with caching (in full-price token units). */
export function cumulativeInput(steps: Step[], i: number, discount = CACHE_DISCOUNT, prefix = PREFIX_TOKENS): InputTotals {
  let noCache = 0, cached = 0, cachedTokens = 0, prev = 0, calls = 0;
  for (const j of modelSteps(steps)) {
    if (j > i) break;
    const input = callInput(steps, j, prefix);
    noCache += input;
    cached += discount * prev + (input - prev);
    cachedTokens += prev;
    prev = input;
    calls++;
  }
  return { calls, noCache, cached, cachedTokens };
}

export interface Counts { modelCalls: number; executed: number; failed: number; rejected: number; blocked: number }
/** What happened up to step i. */
export function countsAtStep(steps: Step[], i: number): Counts {
  const c: Counts = { modelCalls: 0, executed: 0, failed: 0, rejected: 0, blocked: 0 };
  steps.slice(0, i + 1).forEach((s) => {
    if (s.role === "model") c.modelCalls++;
    if (s.kind === "result" || s.kind === "error") c.executed++;
    if (s.kind === "error") c.failed++;
    if (s.kind === "invalid") c.rejected++;
    if (s.kind === "stop" && (s.stop === "approval" || s.stop === "loop")) c.blocked++;
  });
  return c;
}

export type Outcome = "done" | "done_recovered" | "stopped_loop" | "paused_approval" | "stopped_max";
export function outcomeOf(steps: Step[]): Outcome {
  const last = steps[steps.length - 1];
  if (last.kind === "stop") return last.stop === "loop" ? "stopped_loop" : last.stop === "approval" ? "paused_approval" : "stopped_max";
  const c = countsAtStep(steps, steps.length - 1);
  return c.failed + c.rejected > 0 ? "done_recovered" : "done";
}

/** Largest context in any scenario: a shared scale for the context bar. */
export const CTX_MAX = Math.max(...SCENARIO_IDS.map((id) => contextTokensAtStep(SCENARIOS[id], SCENARIOS[id].length - 1)));

// ---------------------------------------------------------------- reliability maths

/** Toy model: n independent steps, each succeeds with probability p. */
export const taskSuccess = (p: number, n: number) => Math.pow(p, n);
/** Smallest n with p^n < target (e.g. the first step count where success drops below 50%). */
export function stepsBelow(p: number, target = 0.5): number {
  if (p >= 1) return Infinity;
  if (p <= 0) return 1;
  const n = Math.floor(Math.log(target) / Math.log(p)) + 1;
  return taskSuccess(p, n - 1) < target ? n - 1 : n; // guard against floating-point edge cases
}
export const successCurve = (p: number, nMax: number) => Array.from({ length: nMax + 1 }, (_, n) => ({ n, s: taskSuccess(p, n) }));

/** Binomial coefficient C(n, k), exact while the result stays below 2^53 (each partial product is an integer). */
export function binom(n: number, k: number): number {
  if (!Number.isInteger(n) || !Number.isInteger(k) || k < 0 || n < 0 || k > n) return 0;
  k = Math.min(k, n - k);
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return Math.round(r);
}

function checkNck(n: number, c: number, k: number) {
  if (!(Number.isInteger(n) && Number.isInteger(c) && Number.isInteger(k) && n >= 1 && c >= 0 && c <= n && k >= 1 && k <= n))
    throw new RangeError(`need 0 ≤ c ≤ n, 1 ≤ k ≤ n (got n=${n}, c=${c}, k=${k})`);
}
/** pass@k from n trials with c successes: chance at least one of k picked trials passes = 1 − C(n−c, k)/C(n, k) (Chen et al., 2021). */
export function passAtK(n: number, c: number, k: number): number {
  checkNck(n, c, k);
  return 1 - binom(n - c, k) / binom(n, k);
}
/** pass^k from n trials with c successes: chance all k picked trials pass = C(c, k)/C(n, k) (τ-bench, 2024). */
export function passHatK(n: number, c: number, k: number): number {
  checkNck(n, c, k);
  return binom(c, k) / binom(n, k);
}
/** With a true per-trial success rate q: pass@k = 1 − (1 − q)^k, pass^k = q^k. */
export const passAtKTrue = (q: number, k: number) => 1 - Math.pow(1 - q, k);
export const passHatKTrue = (q: number, k: number) => Math.pow(q, k);
export const passCurves = (q: number, kMax: number) =>
  Array.from({ length: kMax }, (_, i) => ({ k: i + 1, at: passAtKTrue(q, i + 1), hat: passHatKTrue(q, i + 1) }));
export const passCurvesFromCounts = (n: number, c: number, kMax: number) =>
  Array.from({ length: Math.min(kMax, n) }, (_, i) => ({ k: i + 1, at: passAtK(n, c, i + 1), hat: passHatK(n, c, i + 1) }));

// ---------------------------------------------------------------- cost of re-sending the history

/** Input tokens of model call i (1-based) when each step adds c tokens on top of a prefix S: S + (i − 1)·c. */
export const inputAtStep = (i: number, S: number, c: number) => S + (i - 1) * c;

/**
 * Total input tokens over n model calls, in full-price token units.
 * No caching: Σ (S + (i−1)c) = n·S + c·n(n−1)/2 — grows with n².
 * Caching (same rule as cumulativeInput): call i ≥ 2 pays c new tokens in full and its previous input S + (i−2)c at
 * `discount`; call 1 pays S. Total = S + (n−1)c + discount·((n−1)S + c(n−1)(n−2)/2).
 */
export function totalInputTokens(n: number, S: number, c: number, discount: number | null = null): number {
  if (n <= 0) return 0;
  if (discount === null) return n * S + (c * n * (n - 1)) / 2;
  return S + (n - 1) * c + discount * ((n - 1) * S + (c * (n - 1) * (n - 2)) / 2);
}
export const tokenCurve = (nMax: number, S: number, c: number, discount: number) =>
  Array.from({ length: nMax + 1 }, (_, n) => ({ n, none: totalInputTokens(n, S, c), cached: totalInputTokens(n, S, c, discount) }));
