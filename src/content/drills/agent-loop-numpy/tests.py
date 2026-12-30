# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import copy as _copy
import json as _json
import math as _math
from fractions import Fraction as _Fraction
import numpy as _np


def _close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


# ---------- validate_args ----------

_S = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "units": {"type": "string", "enum": ["metric", "imperial"]},
        "days": {"type": "integer", "minimum": 1, "maximum": 7},
        "temp": {"type": "number", "minimum": -50.5, "maximum": 60},
        "alerts": {"type": "boolean"},
    },
    "required": ["city"],
    "additionalProperties": False,
}


def _errs(args, schema=_S):
    got = validate_args(schema, args)
    assert isinstance(got, list), f"validate_args should return a list of error strings, got {type(got).__name__}"
    assert all(isinstance(e, str) for e in got), f"every error should be a string, got {got}"
    return got


def _one_error(args, name, why, schema=_S):
    got = _errs(args, schema)
    assert len(got) == 1, f"{args}: expected exactly 1 error ({why}), got {got}"
    assert name in got[0], f"{args}: the error should name the argument '{name}', got {got[0]!r}"


def test_validate_valid():
    "validate_args: valid arguments give []; optional ones may be left out; minimum/maximum are inclusive; a number accepts an int"
    assert _errs({"city": "Paris"}) == [], "only the required argument given: should be valid"
    full = {"city": "Paris", "units": "imperial", "days": 7, "temp": -50.5, "alerts": False}
    assert _errs(full) == [], f"{full}: boundary values are allowed (minimum and maximum are inclusive), got {_errs(full)}"
    for args in ({"city": "Oslo", "days": 1, "temp": 60}, {"city": "Oslo", "temp": 3}, {"city": "Oslo", "temp": 12.25}):
        assert _errs(args) == [], f"{args} should be valid (an int is a valid number), got {_errs(args)}"


def test_validate_required():
    "validate_args: each missing required argument gives one error that names it"
    _one_error({}, "city", "the required 'city' is missing")
    _one_error({"units": "metric", "days": 2}, "city", "the required 'city' is missing")
    s = {"type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"}}, "required": ["city", "country"]}
    got = _errs({}, s)
    assert len(got) == 2, f"two required arguments missing: expected 2 errors, got {got}"
    assert any("city" in e for e in got) and any("country" in e for e in got), f"errors should name 'city' and 'country', got {got}"


def test_validate_types():
    "validate_args: wrong types are caught: 42 for a string, '3' or 3.5 for an integer, '1.5' for a number, 'true' or 1 for a boolean"
    cases = [
        ({"city": 42}, "city"), ({"city": None}, "city"),
        ({"city": "P", "days": "3"}, "days"), ({"city": "P", "days": 3.5}, "days"),
        ({"city": "P", "temp": "1.5"}, "temp"), ({"city": "P", "temp": None}, "temp"),
        ({"city": "P", "alerts": "true"}, "alerts"), ({"city": "P", "alerts": 1}, "alerts"),
    ]
    for args, name in cases:
        _one_error(args, name, f"wrong type for '{name}'")


def test_validate_bool_trap():
    "validate_args: True / False are NOT integers or numbers (bool is a subclass of int in Python); they are booleans"
    _one_error({"city": "P", "days": True}, "days", "True is a bool, not an integer, although isinstance(True, int) is True")
    _one_error({"city": "P", "temp": False}, "temp", "False is a bool, not a number")
    assert _errs({"city": "P", "alerts": True}) == [], "True is a valid boolean"
    s = {"type": "object", "properties": {"level": {"type": "integer", "enum": [0, 1]}}}
    _one_error({"level": True}, "level", "True == 1 in Python, so the enum check alone would let it through", s)


def test_validate_enum_range():
    "validate_args: enum, minimum and maximum; a wrong type gives one error and no crash (no '5' < 1 comparison)"
    _one_error({"city": "P", "units": "kelvin"}, "units", "'kelvin' is not in the enum")
    _one_error({"city": "P", "days": 0}, "days", "0 is below the minimum 1")
    _one_error({"city": "P", "days": 8}, "days", "8 is above the maximum 7")
    _one_error({"city": "P", "temp": 60.01}, "temp", "60.01 is above the maximum 60")
    _one_error({"city": "P", "temp": -51}, "temp", "-51 is below the minimum -50.5")
    _one_error({"city": "P", "days": "5"}, "days", "a string for an integer with a minimum: report the type only")
    _one_error({"city": "P", "units": 3}, "units", "an int for a string with an enum: report the type only")


def test_validate_additional():
    "validate_args: unknown keys are rejected only when additionalProperties is False; all errors are collected, not just the first"
    _one_error({"city": "P", "zipcode": "75001"}, "zipcode", "'zipcode' is not in the schema and additionalProperties is False")
    open_s = {k: v for k, v in _S.items() if k != "additionalProperties"}
    assert _errs({"city": "P", "zipcode": "75001"}, open_s) == [], "without additionalProperties: False, extra keys are allowed"
    assert _errs({"city": "P", "zipcode": "75001"}, dict(_S, additionalProperties=True)) == [], "additionalProperties: True allows extra keys"
    got = _errs({"days": 0, "units": "kelvin", "zipcode": 1})
    assert len(got) == 4, f"expected 4 errors (missing city, days below minimum, units not in enum, unknown zipcode), got {got}"
    for name in ("city", "days", "units", "zipcode"):
        assert any(name in e for e in got), f"no error names '{name}': {got}"


# ---------- run_agent ----------

_W = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "units": {"type": "string", "enum": ["metric", "imperial"]},
        "days": {"type": "integer", "minimum": 1, "maximum": 7},
    },
    "required": ["city"],
    "additionalProperties": False,
}


def _weather():
    calls = []

    def get_weather(city, units="metric", days=1):
        calls.append(city)
        if city not in ("Paris", "Oslo"):
            raise ValueError(f"unknown city '{city}'")
        return f"{city}: 18C"

    return {"get_weather": get_weather}, {"get_weather": _copy.deepcopy(_W)}, calls


def _script(*outs):
    "A scripted model: returns the outputs in order and remembers what it saw."
    seen = []

    def model(messages):
        seen.append(_copy.deepcopy(messages))
        assert len(seen) <= len(outs), f"the model was called {len(seen)} times, but the script has only {len(outs)} replies"
        return outs[len(seen) - 1]

    model.seen = seen
    return model


def _counting(fn):
    seen = []

    def model(messages):
        seen.append(_copy.deepcopy(messages))
        return fn(messages, len(seen))

    model.seen = seen
    return model


def _run(model, tools, schemas, task="What is the weather in Paris?", **kw):
    res = run_agent(model, tools, schemas, task, **kw)
    assert isinstance(res, dict), f"run_agent should return a dict, got {type(res).__name__}"
    for key in ("status", "answer", "messages", "tool_calls"):
        assert key in res, f"the result has no '{key}' key: {sorted(res)}"
    return res


def _call(city, **extra):
    return {"tool": "get_weather", "args": dict(city=city, **extra)}


def test_agent_happy_path():
    "run_agent happy path: user → tool call → tool result → final answer; exact message format; the model sees the growing history"
    tools, schemas, calls = _weather()

    def fn(m, i):
        return _call("Paris") if i == 1 else {"final": f"Answer: {m[-1]['content']}"}

    model = _counting(fn)
    res = _run(model, tools, schemas)
    want = [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": {"tool": "get_weather", "args": {"city": "Paris"}}},
        {"role": "tool", "content": "Paris: 18C", "is_error": False},
        {"role": "assistant", "content": "Answer: Paris: 18C"},
    ]
    assert res["status"] == "done", f"status {res['status']!r}, expected 'done'"
    assert res["answer"] == "Answer: Paris: 18C", f"answer {res['answer']!r}"
    assert res["tool_calls"] == 1 and calls == ["Paris"], f"tool_calls {res['tool_calls']}, tool calls seen {calls}"
    assert res["messages"] == want, f"messages:\n{res['messages']}\nexpected:\n{want}"
    assert [len(s) for s in model.seen] == [1, 3], f"the model should see 1 then 3 messages (the whole history), saw {[len(s) for s in model.seen]}"


def test_agent_tool_exception():
    "run_agent: a tool exception becomes an error observation (is_error True, the exception text); the agent retries and finishes"
    tools, schemas, calls = _weather()

    def fn(m, i):
        last = m[-1]
        if last["role"] == "user":
            return _call("Pariss")
        if last.get("is_error"):
            assert "unknown city 'Pariss'" in str(last["content"]), f"the error observation should carry the exception text, got {last['content']!r}"
            return _call("Paris")
        return {"final": last["content"]}

    res = _run(_counting(fn), tools, schemas)
    assert res["status"] == "done" and res["answer"] == "Paris: 18C", f"status {res['status']!r}, answer {res['answer']!r}"
    assert calls == ["Pariss", "Paris"], f"tool calls {calls}: both calls reach the tool"
    assert res["tool_calls"] == 2, f"tool_calls {res['tool_calls']}: a call that raised was still executed, count it"
    err = res["messages"][2]
    assert err["role"] == "tool" and err["is_error"] is True and isinstance(err["content"], str), f"messages[2] = {err}"


def test_agent_invalid_args():
    "run_agent: invalid arguments never reach the tool (wrong type, True for an integer, out of range, unknown key, missing); each gets an error observation"
    tools, schemas, calls = _weather()
    bad = [({"city": 42}, "city"), ({"city": "Paris", "days": True}, "days"), ({"city": "Paris", "days": 9}, "days"),
           ({"city": "Paris", "lang": "en"}, "lang"), ({"units": "metric"}, "city")]
    outs = [{"tool": "get_weather", "args": a} for a, _ in bad] + [_call("Paris", days=3), {"final": "ok"}]
    res = _run(_script(*outs), tools, schemas)
    assert calls == ["Paris"], f"the tool was called with {calls}: only the last, valid call may reach it"
    assert res["tool_calls"] == 1, f"tool_calls {res['tool_calls']}: rejected calls are not executed calls"
    assert res["status"] == "done", f"status {res['status']!r}"
    obs = [m for m in res["messages"] if m["role"] == "tool"]
    assert len(obs) == 6, f"expected 6 tool messages (5 errors + 1 result), got {len(obs)}"
    for (args, name), o in zip(bad, obs):
        assert o["is_error"] is True and isinstance(o["content"], str), f"{args}: expected an error observation, got {o}"
        assert name in o["content"], f"{args}: the error observation should name '{name}', got {o['content']!r}"
    assert obs[5] == {"role": "tool", "content": "Paris: 18C", "is_error": False}, f"last observation {obs[5]}"


def test_agent_unknown_tool():
    "run_agent: an unknown tool gives an error observation that names it; nothing is called and the agent continues"
    tools, schemas, calls = _weather()
    res = _run(_script({"tool": "search_web", "args": {"q": "paris weather"}}, {"final": "sorry"}), tools, schemas)
    assert res["status"] == "done" and res["answer"] == "sorry", f"status {res['status']!r}, answer {res['answer']!r}"
    assert res["tool_calls"] == 0 and calls == [], f"tool_calls {res['tool_calls']}, calls {calls}"
    o = res["messages"][2]
    assert o["role"] == "tool" and o["is_error"] is True, f"messages[2] = {o}"
    assert "search_web" in str(o["content"]), f"the error should name the unknown tool, got {o['content']!r}"


def test_agent_sees_errors():
    "run_agent: the model reads the validation errors and fixes the named argument; one observation lists every problem"
    tools, schemas, calls = _weather()

    def fn(m, i):
        last = m[-1]
        if last["role"] == "user":
            return _call("Paris", units="kelvin")
        if last.get("is_error"):
            if "units" in str(last["content"]):
                return _call("Paris", units="metric")
            return {"final": "gave up"}
        return {"final": last["content"]}

    res = _run(_counting(fn), tools, schemas)
    assert res["answer"] == "Paris: 18C", f"answer {res['answer']!r}: the model should have seen 'units' in the error and fixed it"
    assert calls == ["Paris"], f"tool calls {calls}"
    res = _run(_script({"tool": "get_weather", "args": {"city": 7, "units": "kelvin"}}, {"final": "x"}), tools, schemas)
    o = res["messages"][2]["content"]
    assert "city" in str(o) and "units" in str(o), f"one observation should report both problems (city and units), got {o!r}"


def test_agent_loop():
    "run_agent loop detection: the 3rd identical call in a row (key order ignored) stops with 'loop' and is not executed; repeated bad calls too"
    tools, schemas, calls = _weather()

    def same(m, i):
        return {"tool": "get_weather", "args": {"city": "Paris", "units": "metric"} if i % 2 else {"units": "metric", "city": "Paris"}}

    model = _counting(same)
    res = _run(model, tools, schemas)
    assert res["status"] == "loop", f"status {res['status']!r}, expected 'loop' (same args with a different key order are the same call)"
    assert res["answer"] is None, f"answer {res['answer']!r}"
    assert len(model.seen) == 3, f"the model was called {len(model.seen)} times: stop exactly at the 3rd identical call"
    assert calls == ["Paris", "Paris"] and res["tool_calls"] == 2, f"tool calls {calls}, tool_calls {res['tool_calls']}: the 3rd call must not run"
    assert len(res["messages"]) == 6 and res["messages"][-1]["role"] == "assistant", \
        f"expected user, (call, result) × 2, then the 3rd call: 6 messages, got {[m['role'] for m in res['messages']]}"
    for args in ({"city": 42}, None):
        tools, schemas, calls = _weather()
        out = {"tool": "get_weather", "args": args} if args else {"tool": "no_such_tool", "args": {}}
        model = _counting(lambda m, i: out)
        res = _run(model, tools, schemas)
        assert res["status"] == "loop" and len(model.seen) == 3, f"{out} repeated: status {res['status']!r} after {len(model.seen)} model calls"
        assert calls == [] and res["tool_calls"] == 0, f"{out}: nothing should run, got {calls}"


def test_agent_loop_resets():
    "run_agent: only calls in a row count: A A B A A is not a loop; two identical calls are fine"
    tools, schemas, calls = _weather()
    a, b = _call("Paris"), _call("Oslo")
    res = _run(_script(a, a, b, a, a, {"final": "done"}), tools, schemas)
    assert res["status"] == "done", f"A A B A A: status {res['status']!r}, expected 'done' (a different call resets the count)"
    assert res["tool_calls"] == 5, f"tool_calls {res['tool_calls']}, expected 5"
    tools, schemas, calls = _weather()
    res = _run(_script(a, _call("Paris", days=2), _call("Paris", days=3), {"final": "done"}), tools, schemas)
    assert res["status"] == "done" and res["tool_calls"] == 3, f"same tool, different args is not a loop: {res['status']!r}"


def test_agent_max_steps():
    "run_agent: stops after max_steps model calls (default 10) with 'max_steps'; a final answer on the last allowed step still counts"
    tools, schemas, calls = _weather()
    model = _counting(lambda m, i: _call("Paris" if i % 2 else "Oslo"))
    res = _run(model, tools, schemas, max_steps=4)
    assert res["status"] == "max_steps" and res["answer"] is None, f"status {res['status']!r}, answer {res['answer']!r}"
    assert len(model.seen) == 4 and res["tool_calls"] == 4, f"model called {len(model.seen)} times, tool_calls {res['tool_calls']}, expected 4 and 4"
    assert len(res["messages"]) == 9, f"expected 1 + 4 × 2 = 9 messages, got {len(res['messages'])}"
    model = _counting(lambda m, i: _call("Paris" if i % 2 else "Oslo"))
    res = _run(model, *_weather()[:2])
    assert len(model.seen) == 10 and res["status"] == "max_steps", f"default max_steps should be 10, the model was called {len(model.seen)} times"
    a, b = _call("Paris"), _call("Oslo")
    res = _run(_script(a, b, {"final": "done"}), *_weather()[:2], max_steps=3)
    assert res["status"] == "done", f"final answer at step 3 with max_steps=3: status {res['status']!r}, expected 'done'"
    res = _run(_script(a, b, {"final": "done"}), *_weather()[:2], max_steps=2)
    assert res["status"] == "max_steps" and res["tool_calls"] == 2, f"max_steps=2: status {res['status']!r}, tool_calls {res['tool_calls']}"


# ---------- pass@k and pass^k ----------

def test_pass_k_example():
    "pass@k / pass^k, 6 of 8 trials pass: pass@1 = pass^1 = 0.75, pass@2 = 27/28, pass^2 = 15/28, pass^4 = 15/70, pass@4 = 1"
    for got, want, what in [
        (pass_at_k(8, 6, 1), 0.75, "pass@1"), (pass_hat_k(8, 6, 1), 0.75, "pass^1"),
        (pass_at_k(8, 6, 2), 27 / 28, "pass@2 = 1 − C(2,2)/C(8,2)"), (pass_hat_k(8, 6, 2), 15 / 28, "pass^2 = C(6,2)/C(8,2)"),
        (pass_hat_k(8, 6, 4), 15 / 70, "pass^4 = C(6,4)/C(8,4)"), (pass_at_k(8, 6, 4), 1.0, "pass@4 (only 2 failures, so 4 samples always contain a pass)"),
    ]:
        assert _close(got, want, 1e-12), f"{what}: got {got}, expected {want:.6f}"
    assert not _close(pass_at_k(8, 6, 2), 1 - 0.25 ** 2, 1e-6), "pass@2 = 0.9375 is 1 − (1 − c/n)^k: sample without replacement, use the binomial formula"
    assert not _close(pass_hat_k(8, 6, 2), 0.75 ** 2, 1e-6), "pass^2 = 0.5625 is (c/n)^k: sample without replacement, use C(c,k)/C(n,k)"


def test_pass_k_edges():
    "pass@k / pass^k: all pass → 1, none pass → 0; ValueError unless 0 ≤ c ≤ n and 1 ≤ k ≤ n"
    for n, k in [(1, 1), (5, 3), (10, 10)]:
        assert _close(pass_at_k(n, n, k), 1) and _close(pass_hat_k(n, n, k), 1), f"c = n = {n}, k = {k}: both should be 1"
        assert _close(pass_at_k(n, 0, k), 0) and _close(pass_hat_k(n, 0, k), 0), f"c = 0, n = {n}, k = {k}: both should be 0"
    for fn in (pass_at_k, pass_hat_k):
        for args in [(5, 6, 1), (5, 2, 6), (-1, 0, 1), (5, -1, 1), (5, 2, 0), (5, 2, -1)]:
            try:
                fn(*args)
            except ValueError:
                continue
            raise AssertionError(f"{fn.__name__}{args} should raise ValueError")


def test_pass_k_order():
    "pass^k ≤ pass@1 ≤ pass@k for every n, c, k; pass@k grows and pass^k falls with k; n = 2000 works (exact integers, no overflow)"
    for n in range(1, 11):
        for c in range(n + 1):
            at = [pass_at_k(n, c, k) for k in range(1, n + 1)]
            hat = [pass_hat_k(n, c, k) for k in range(1, n + 1)]
            assert _close(at[0], c / n, 1e-12) and _close(hat[0], c / n, 1e-12), f"n={n}, c={c}: pass@1 and pass^1 should equal c/n"
            for k in range(n):
                assert hat[k] <= c / n + 1e-12 <= at[k] + 2e-12, f"n={n}, c={c}, k={k + 1}: pass^k={hat[k]:.4f}, pass@1={c / n:.4f}, pass@k={at[k]:.4f}"
            assert all(x <= y + 1e-12 for x, y in zip(at, at[1:])), f"n={n}, c={c}: pass@k should not fall with k: {at}"
            assert all(x >= y - 1e-12 for x, y in zip(hat, hat[1:])), f"n={n}, c={c}: pass^k should not grow with k: {hat}"
    want = float(_Fraction(_math.comb(1990, 1000), _math.comb(2000, 1000)))
    got = pass_hat_k(2000, 1990, 1000)
    assert abs(got - want) <= 1e-9 * want, f"pass^1000 for n=2000, c=1990: got {got}, expected {want:.6e} (C(2000, 1000) ≈ 2e600 overflows a float)"
    assert _close(pass_at_k(2000, 1000, 1000), 1.0, 1e-12), "pass@1000 for n=2000, c=1000 should be 1 − 1/C(2000,1000) ≈ 1"


# ---------- compounding errors ----------

def test_task_success():
    "task_success = p^n: 0.95^20 ≈ 0.3585, 0.99^100 ≈ 0.3660, n = 0 gives 1; works on arrays"
    for p, n, want in [(0.95, 20, 0.3584859224), (0.99, 100, 0.3660323413), (0.9, 10, 0.3486784401), (0.7, 0, 1.0)]:
        assert _close(task_success(p, n), want, 1e-9), f"task_success({p}, {n}) = {task_success(p, n)}, expected {want:.4f}"
    _np.testing.assert_allclose(task_success(0.9, _np.arange(4)), [1, 0.9, 0.81, 0.729], rtol=1e-12)
    _np.testing.assert_allclose(task_success(_np.array([0.9, 0.99]), 10), [0.9 ** 10, 0.99 ** 10], rtol=1e-12)


def test_steps_for_target():
    "steps_for_target: p = 0.99, target 0.8 → 22 (0.99^22 ≈ 0.8016, 0.99^23 ≈ 0.7936); 0.95 / 0.5 → 13; target 1 → 0; p = 1 → inf; no off-by-one from rounding"
    for p, t, want in [(0.99, 0.8, 22), (0.95, 0.5, 13), (0.9, 0.5, 6), (0.99, 0.99, 1), (0.9, 1.0, 0), (0.5, 0.25, 2), (0.5, 0.2, 2), (0.9, 0.81, 2)]:
        got = steps_for_target(p, t)
        assert got == want, f"steps_for_target({p}, {t}) = {got}, expected {want} ({p}^{want} = {p ** want:.17g}, {p}^{want + 1} = {p ** (want + 1):.4f})"
    assert steps_for_target(1.0, 0.8) == _math.inf, f"p = 1 never fails: expected math.inf, got {steps_for_target(1.0, 0.8)}"
    for p in (0.5, 0.8, 0.9, 0.95, 0.99, 0.999):
        for t in (0.1, 0.3, 0.5, 0.8, 0.95):
            n = steps_for_target(p, t)
            assert n == int(n) and n >= 0, f"steps_for_target({p}, {t}) = {n}: expected a whole number ≥ 0"
            n = int(n)
            assert p ** n >= t > p ** (n + 1), f"steps_for_target({p}, {t}) = {n}, but {p}^{n} = {p ** n:.6f} and {p}^{n + 1} = {p ** (n + 1):.6f}"


# ---------- token cost of the loop ----------

def test_tokens_hand():
    "agent_input_tokens by hand: prefix 1000, added [200, 300, 100] → 1000 + 1200 + 1500 = 3700; with d = 0.1 → 1000 + 300 + 420 = 1720"
    got = agent_input_tokens(1000, [200, 300, 100])
    assert _close(got, 3700), f"no cache: got {got}, expected 1000 + 1200 + 1500 = 3700 (the last chunk is never read)"
    got = agent_input_tokens(1000, [200, 300, 100], cache_discount=0.1)
    assert _close(got, 1720), f"d = 0.1: got {got}, expected 1000 (cold) + (0.1·1000 + 200) + (0.1·1200 + 300) = 1720"


def test_tokens_quadratic():
    "agent_input_tokens: constant chunk c over n steps = n·prefix + c·n(n − 1)/2 (quadratic in n); an empty list gives 0; numpy input works"
    for n in (1, 2, 5, 50, 200):
        want = n * 2000 + 500 * n * (n - 1) / 2
        got = agent_input_tokens(2000, [500] * n)
        assert _close(got, want, 1e-6), f"n={n}: got {got}, expected {n}·2000 + 500·{n}·{n - 1}/2 = {want:.0f}"
    assert _close(agent_input_tokens(2000, _np.full(50, 500)), 712500), "numpy array input: expected 50·2000 + 500·50·49/2 = 712500"
    assert _close(agent_input_tokens(2000, []), 0), "no steps: 0 tokens"


def test_tokens_cache():
    "agent_input_tokens with cache: cheaper for d < 1; d = 1 equals no cache; d = 0 is linear: prefix + sum(added[:-1]); one step is a cold read"
    added = [120, 800, 45, 3000, 260, 90, 700]
    full = agent_input_tokens(1500, added)
    for d in (0.0, 0.1, 0.5, 0.9):
        assert agent_input_tokens(1500, added, cache_discount=d) < full, f"d = {d}: caching should cost less than {full}"
    assert _close(agent_input_tokens(1500, added, cache_discount=1.0), full, 1e-6), "d = 1 means cached tokens cost full price: should equal no cache"
    want = 1500 + sum(added[:-1])
    got = agent_input_tokens(1500, added, cache_discount=0.0)
    assert _close(got, want, 1e-6), f"d = 0: got {got}, expected {want}: every token is paid once, when it is new"
    assert _close(agent_input_tokens(1500, [400], cache_discount=0.1), 1500), "one step: the first call has a cold cache, pay the full prefix"


def test_no_mutation():
    "no function changes its inputs"
    schema, args = _copy.deepcopy(_S), {"city": 3, "days": True, "zipcode": 1}
    s0, a0 = _copy.deepcopy(schema), dict(args)
    validate_args(schema, args)
    assert schema == s0 and args == a0, "validate_args modified the schema or the arguments"
    tools, schemas, _ = _weather()
    sc0 = _copy.deepcopy(schemas)
    _run(_script(_call("Paris"), {"final": "x"}), tools, schemas)
    assert schemas == sc0, "run_agent modified the schemas"
    added = _np.array([10.0, 20.0, 30.0])
    agent_input_tokens(100, added, cache_discount=0.5)
    assert (added == [10, 20, 30]).all(), "agent_input_tokens modified the added array"


_results = []
for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
        try:
            _fn()
            _results.append({"id": _name, "name": _fn.__doc__, "ok": True})
        except NotImplementedError:
            _results.append({"id": _name, "name": _fn.__doc__, "ok": False, "error": "not implemented yet", "code": "not_implemented"})
        except Exception as _e:
            _results.append({"id": _name, "name": _fn.__doc__, "ok": False, "error": f"{type(_e).__name__}: {str(_e)[:300]}"})
_json.dumps(_results)
