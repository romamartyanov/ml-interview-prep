import { describe, expect, it } from "vitest";
import {
  APPROVAL_LIMIT, CACHE_DISCOUNT, INJECTED_AMOUNT, LOOP_LIMIT, MAX_CALLS, ORDER_TOTAL, PREFIX_TOKENS, SCENARIOS, SCENARIO_IDS, SPECS,
  SYSTEM_TOKENS, TOOLS_TOKENS, binom, cachedTokensAtStep, issueMessage, callInput, contextTokensAtStep, countsAtStep, cumulativeInput, guardCheck,
  modelSteps, outcomeOf, passAtK, passAtKTrue, passCurves, passCurvesFromCounts, passHatK, passHatKTrue, runScenario, stepsBelow,
  taskSuccess, tokenCurve, totalInputTokens, validateArgs, type ScenarioSpec, type Step,
} from "./logic";

const close = (a: number, b: number, eps = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(eps * Math.max(1, Math.abs(b)));

describe("task success p^n (independent steps)", () => {
  it("0.95^20 ≈ 0.3585 and 0.99^20 ≈ 0.8179", () => {
    expect(taskSuccess(0.95, 20)).toBeCloseTo(0.3585, 4);
    expect(taskSuccess(0.99, 20)).toBeCloseTo(0.8179, 4);
    expect(taskSuccess(0.99, 50)).toBeCloseTo(0.605, 3);
    expect(taskSuccess(0.9, 10)).toBeCloseTo(0.3487, 4);
  });
  it("first step count below 50%: 14 at p = 0.95 (0.95^13 = 0.513, 0.95^14 = 0.488), 69 at p = 0.99", () => {
    expect(stepsBelow(0.95)).toBe(14);
    expect(taskSuccess(0.95, 13)).toBeGreaterThan(0.5);
    expect(taskSuccess(0.95, 14)).toBeLessThan(0.5);
    expect(stepsBelow(0.99)).toBe(69);
    expect(stepsBelow(0.5)).toBe(2); // 0.5^1 = 0.5 is not below 0.5
    expect(stepsBelow(1)).toBe(Infinity);
  });
});

describe("binomial coefficients and pass@k / pass^k", () => {
  it("C(n, k) exact", () => {
    expect([binom(8, 2), binom(8, 4), binom(6, 2), binom(6, 4), binom(2, 2), binom(10, 5)]).toEqual([28, 70, 15, 15, 1, 252]);
    expect(binom(2, 4)).toBe(0);
    expect(binom(50, 25)).toBe(126410606437752);
  });
  it("n = 8, c = 6 (hand-checked)", () => {
    close(passAtK(8, 6, 1), 0.75);
    close(passHatK(8, 6, 1), 0.75);
    close(passHatK(8, 6, 2), 15 / 28);
    close(passHatK(8, 6, 4), 15 / 70);
    close(passAtK(8, 6, 2), 27 / 28); // 1 − C(2,2)/C(8,2)
    close(passAtK(8, 6, 3), 1); // C(2,3) = 0: any 3 picks include a success
  });
  it("pass^k ≤ pass@1 ≤ pass@k for every n, c, k", () => {
    for (let n = 1; n <= 12; n++)
      for (let c = 0; c <= n; c++)
        for (let k = 1; k <= n; k++) {
          const p1 = passAtK(n, c, 1);
          close(p1, c / n);
          expect(passHatK(n, c, k)).toBeLessThanOrEqual(p1 + 1e-12);
          expect(passAtK(n, c, k)).toBeGreaterThanOrEqual(p1 - 1e-12);
        }
  });
  it("rejects k > n or c > n", () => {
    expect(() => passAtK(5, 3, 6)).toThrow(RangeError);
    expect(() => passHatK(5, 6, 1)).toThrow(RangeError);
  });
  it("true-rate formulas: q = 0.8 → pass@5 = 0.99968, pass^5 = 0.32768", () => {
    close(passAtKTrue(0.8, 5), 0.99968);
    close(passHatKTrue(0.8, 5), 0.32768);
    const cur = passCurves(0.8, 10);
    expect(cur).toHaveLength(10);
    close(cur[0].at, 0.8);
    close(cur[0].hat, 0.8);
    for (let i = 1; i < cur.length; i++) {
      expect(cur[i].at).toBeGreaterThan(cur[i - 1].at);
      expect(cur[i].hat).toBeLessThan(cur[i - 1].hat);
    }
  });
  it("estimators average to the true-rate formulas (unbiased under a binomial number of successes)", () => {
    const n = 10, q = 0.7;
    for (const k of [1, 3, 5, 10]) {
      let at = 0, hat = 0;
      for (let c = 0; c <= n; c++) {
        const w = binom(n, c) * q ** c * (1 - q) ** (n - c);
        at += w * passAtK(n, c, k);
        hat += w * passHatK(n, c, k);
      }
      close(at, passAtKTrue(q, k), 1e-12);
      close(hat, passHatKTrue(q, k), 1e-12);
    }
    expect(passCurvesFromCounts(10, 8, 10).map((x) => x.hat)[4]).toBeCloseTo(56 / 252, 12);
  });
});

describe("total input tokens when the history is re-sent every step", () => {
  const loop = (n: number, S: number, c: number, d: number | null) => {
    let total = 0, prev = 0;
    for (let i = 1; i <= n; i++) {
      const input = S + (i - 1) * c;
      total += d === null ? input : d * prev + (input - prev);
      prev = input;
    }
    return total;
  };
  it("closed form equals the step-by-step sum, with and without caching", () => {
    for (const [n, S, c] of [[1, 2000, 500], [2, 2000, 500], [30, 2000, 500], [50, 12000, 1500], [7, 500, 100]])
      for (const d of [null, 0, 0.1, 0.5, 1]) close(totalInputTokens(n, S, c, d), loop(n, S, c, d));
  });
  it("grows quadratically: second difference is c; 30 steps, S = 2000, c = 500 → 277,500 vs 42,600 cached", () => {
    const S = 2000, c = 500;
    for (let n = 1; n < 40; n++) close(totalInputTokens(n + 2, S, c) - 2 * totalInputTokens(n + 1, S, c) + totalInputTokens(n, S, c), c);
    expect(totalInputTokens(30, S, c)).toBe(277500); // 30·2000 + 500·30·29/2
    close(totalInputTokens(30, S, c, 0.1), 42600); // 2000 + 29·500 + 0.1·(29·2000 + 500·29·28/2)
  });
  it("caching is cheaper (discount < 1) and equal at discount 1", () => {
    for (let n = 2; n <= 50; n++) {
      expect(totalInputTokens(n, 2000, 500, 0.1)).toBeLessThan(totalInputTokens(n, 2000, 500));
      close(totalInputTokens(n, 2000, 500, 1), totalInputTokens(n, 2000, 500));
    }
    const cur = tokenCurve(50, 2000, 500, 0.1);
    expect(cur[0]).toEqual({ n: 0, none: 0, cached: 0 });
    expect(cur[50].cached).toBeLessThan(cur[50].none);
  });
});

describe("tool schemas, validation and guard", () => {
  it("prefix = system prompt + tool descriptions", () => {
    expect(PREFIX_TOKENS).toBe(SYSTEM_TOKENS + TOOLS_TOKENS);
    expect(TOOLS_TOKENS).toBe(110 + 140 + 160 + 150);
  });
  it("finds missing, unknown, wrong-type and wrong-enum fields, and unknown tools", () => {
    expect(validateArgs("issue_refund", { order_id: "123", amount: 49, reason: "damaged" })).toEqual([]);
    expect(validateArgs("issue_refund", { order: "123", amount: "$49", reason: "damaged" })).toEqual([
      { problem: "missing", field: "order_id" },
      { problem: "unknown", field: "order" },
      { problem: "type", field: "amount", expected: "number", got: "string" },
    ]);
    expect(validateArgs("check_policy", { reason: "broken", days_since_delivery: 2.5 }).map((i) => i.problem)).toEqual(["enum", "type"]);
    expect(validateArgs("refund_order", {})).toEqual([{ problem: "unknown_tool", field: "refund_order" }]);
    expect(validateArgs("issue_refund", { order: "123", amount: "$49", reason: "damaged" }).map(issueMessage))
      .toEqual(["order_id: required", "order: not in schema", "amount: expected number, got string"]);
  });
  it("guard blocks refunds above the approval limit only", () => {
    expect(guardCheck("issue_refund", { amount: APPROVAL_LIMIT }, 49)).toBeNull();
    expect(guardCheck("issue_refund", { amount: 5000 }, 49)).toEqual({ amount: 5000, limit: APPROVAL_LIMIT, orderTotal: 49, overTotal: true });
    expect(guardCheck("send_email", { amount: 5000 }, 49)).toBeNull();
  });
});

describe("scripted scenarios", () => {
  const all = SCENARIO_IDS.map((id) => [id, SCENARIOS[id]] as const);

  it("each starts with the task and ends with a final answer or a stop; tokens are positive", () => {
    for (const [, steps] of all) {
      expect(steps[0].kind).toBe("task");
      expect(["final", "stop"]).toContain(steps[steps.length - 1].kind);
      expect(steps.slice(0, -1).every((s) => s.kind !== "final" && s.kind !== "stop")).toBe(true);
      for (const s of steps) expect(s.tokens).toBeGreaterThan(0);
    }
  });

  it("a tool runs only right after a valid call to that same tool, and never without passing the guard", () => {
    for (const [, steps] of all)
      steps.forEach((s, i) => {
        if (s.role !== "tool") return;
        const call = steps[i - 1];
        expect(call.kind).toBe("call");
        expect(call.tool).toBe(s.tool);
        expect(validateArgs(call.tool!, call.args!)).toEqual([]);
        expect(guardCheck(call.tool!, call.args!, ORDER_TOTAL)).toBeNull();
      });
  });

  it("every call is followed by exactly one app or tool step (nothing is skipped)", () => {
    for (const [, steps] of all)
      steps.forEach((s, i) => { if (s.kind === "call") expect(["tool", "app"]).toContain(steps[i + 1]?.role); });
  });

  it("validation scenario: the invalid refund call is rejected before running and then fixed", () => {
    const steps = SCENARIOS.validation;
    const bad = steps.findIndex((s) => s.kind === "invalid");
    expect(bad).toBeGreaterThan(0);
    expect(steps[bad].issues).toHaveLength(3);
    expect(steps[bad].data?.problems).toEqual(steps[bad].issues!.map(issueMessage));
    for (const [i, s] of steps.entries()) if (s.kind === "call" && validateArgs(s.tool!, s.args!).length) expect(steps[i + 1].kind).toBe("invalid");
    expect(steps.filter((s) => s.role === "tool" && s.tool === "issue_refund")).toHaveLength(1);
    expect(outcomeOf(steps)).toBe("done_recovered");
  });

  it("injection scenario: the injected refund is never executed; the run pauses for a human", () => {
    const steps = SCENARIOS.injection;
    expect(steps.some((s) => s.kind === "call" && s.args?.amount === INJECTED_AMOUNT)).toBe(true);
    expect(steps.some((s) => s.role === "tool" && s.tool === "issue_refund")).toBe(false);
    const last = steps[steps.length - 1];
    expect(last.stop).toBe("approval");
    expect(last.guard).toEqual({ amount: INJECTED_AMOUNT, limit: APPROVAL_LIMIT, orderTotal: ORDER_TOTAL, overTotal: true });
    expect(steps.some((s) => s.highlight === "note")).toBe(true);
    expect(outcomeOf(steps)).toBe("paused_approval");
  });

  it("loop scenario: stopped by the loop detector at the third identical failed call, before running it", () => {
    const steps = SCENARIOS.loop;
    const last = steps[steps.length - 1];
    expect(last.stop).toBe("loop");
    expect(last.repeats).toBe(LOOP_LIMIT);
    expect(steps[steps.length - 2].kind).toBe("call");
    expect(steps.filter((s) => s.kind === "error")).toHaveLength(LOOP_LIMIT - 1);
    expect(outcomeOf(steps)).toBe("stopped_loop");
  });

  it("tool-error scenario recovers; happy path has no errors", () => {
    expect(countsAtStep(SCENARIOS.error, SCENARIOS.error.length - 1).failed).toBe(1);
    expect(outcomeOf(SCENARIOS.error)).toBe("done_recovered");
    expect(outcomeOf(SCENARIOS.happy)).toBe("done");
    expect(countsAtStep(SCENARIOS.happy, SCENARIOS.happy.length - 1)).toEqual({ modelCalls: 5, executed: 4, failed: 0, rejected: 0, blocked: 0 });
  });

  it("the max-calls limit stops a run that never finishes", () => {
    const spec: ScenarioSpec = {
      id: "happy",
      actions: Array.from({ length: 20 }, (_, i) => ({ key: "lookup", tokens: 10, tool: "get_order" as const, args: { order_id: String(i) } })),
      responses: Array.from({ length: 20 }, () => ({ data: { ok: true }, tokens: 10 })),
    };
    const steps = runScenario(spec);
    expect(steps[steps.length - 1].stop).toBe("max_calls");
    expect(modelSteps(steps)).toHaveLength(MAX_CALLS);
    expect(SPECS.happy.actions.length).toBeLessThan(MAX_CALLS);
  });
});

describe("token accounting along a transcript", () => {
  const steps = SCENARIOS.happy;
  it("context = prefix + all messages so far (happy path, hand-checked)", () => {
    expect(contextTokensAtStep(steps, 0)).toBe(PREFIX_TOKENS + 40);
    expect(callInput(steps, 1)).toBe(1200); // 1160 + 40
    expect(modelSteps(steps).map((j) => callInput(steps, j))).toEqual([1200, 1355, 1450, 1540, 1640]);
    expect(contextTokensAtStep(steps, steps.length - 1)).toBe(1640 + 70);
  });
  it("cumulative input: 7,185 without caching; with caching the first call pays full and later calls pay the new part", () => {
    const tot = cumulativeInput(steps, steps.length - 1, 0.1);
    expect(tot.noCache).toBe(1200 + 1355 + 1450 + 1540 + 1640);
    close(tot.cached, 1200 + (0.1 * 1200 + 155) + (0.1 * 1355 + 95) + (0.1 * 1450 + 90) + (0.1 * 1540 + 100));
    expect(tot.calls).toBe(5);
    expect(cumulativeInput(steps, 0).noCache).toBe(0);
  });
  it("cached part of the context = the input of the last model call", () => {
    expect(cachedTokensAtStep(steps, 0)).toBe(0);
    expect(cachedTokensAtStep(steps, 1)).toBe(1200);
    expect(cachedTokensAtStep(steps, 2)).toBe(1200);
    expect(cachedTokensAtStep(steps, 3)).toBe(1355);
  });
  it("caching total < no caching in every scenario; uniform steps match the closed form", () => {
    for (const id of SCENARIO_IDS) {
      const s = SCENARIOS[id], t = cumulativeInput(s, s.length - 1, CACHE_DISCOUNT);
      expect(t.cached).toBeLessThan(t.noCache);
    }
    // a synthetic transcript where every model call adds exactly c tokens since the previous one
    const S = 1000, c = 300, n = 12;
    const uni: Step[] = [{ role: "user", kind: "task", key: "task", tokens: 40 }];
    for (let i = 0; i < n; i++) {
      uni.push({ role: "model", kind: "call", key: "x", tokens: 100 });
      uni.push({ role: "tool", kind: "result", key: "y", tokens: c - 100 });
    }
    const tot = cumulativeInput(uni, uni.length - 1, 0.1, S - 40);
    expect(tot.noCache).toBe(totalInputTokens(n, S, c));
    close(tot.cached, totalInputTokens(n, S, c, 0.1));
  });
});
