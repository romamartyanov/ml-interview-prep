import json
import math

import numpy as np

_TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),           # bool is a subclass of int
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
}


def validate_args(schema, args):
    props = schema.get("properties", {})
    errors = [f"missing required argument '{k}'" for k in schema.get("required", []) if k not in args]
    for key, value in args.items():
        spec = props.get(key)
        if spec is None:
            if schema.get("additionalProperties", True) is False:
                errors.append(f"unexpected argument '{key}'")
            continue
        t = spec.get("type")
        if t is not None and not _TYPES[t](value):
            errors.append(f"argument '{key}' must be {t}, got {type(value).__name__} {value!r}")
            continue                                                                # skip the value checks: "5" < 0 would crash
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"argument '{key}' must be one of {spec['enum']}, got {value!r}")
        if "minimum" in spec and value < spec["minimum"]:
            errors.append(f"argument '{key}' must be >= {spec['minimum']}, got {value!r}")
        if "maximum" in spec and value > spec["maximum"]:
            errors.append(f"argument '{key}' must be <= {spec['maximum']}, got {value!r}")
    return errors


def run_agent(model, tools, schemas, task, max_steps=10):
    messages = [{"role": "user", "content": task}]
    last_key, repeats, executed = None, 0, 0
    for _ in range(max_steps):
        out = model(messages)
        if "final" in out:
            messages.append({"role": "assistant", "content": out["final"]})
            return {"status": "done", "answer": out["final"], "messages": messages, "tool_calls": executed}
        name, args = out.get("tool"), out.get("args", {})
        messages.append({"role": "assistant", "content": {"tool": name, "args": args}})
        key = json.dumps({"tool": name, "args": args}, sort_keys=True, default=str)
        repeats = repeats + 1 if key == last_key else 1
        last_key = key
        if repeats >= 3:                                                            # stuck: same call 3 times in a row
            return {"status": "loop", "answer": None, "messages": messages, "tool_calls": executed}
        if name not in tools:
            obs, err = f"error: unknown tool '{name}'; available tools: {sorted(tools)}", True
        else:
            problems = validate_args(schemas.get(name, {}), args)
            if problems:
                obs, err = "error: invalid arguments: " + "; ".join(problems), True     # the tool never sees bad args
            else:
                executed += 1
                try:
                    obs, err = tools[name](**args), False
                except Exception as e:                                              # an observation, not a crash
                    obs, err = f"error: {type(e).__name__}: {e}", True
        messages.append({"role": "tool", "content": obs, "is_error": err})
    return {"status": "max_steps", "answer": None, "messages": messages, "tool_calls": executed}


def _check(n, c, k):
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n}, c={c}, k={k}")


def pass_at_k(n, c, k):
    _check(n, c, k)
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)      # exact integers; comb(a, k) = 0 when k > a


def pass_hat_k(n, c, k):
    _check(n, c, k)
    return math.comb(c, k) / math.comb(n, k)


def task_success(p, n):
    return p ** n


def steps_for_target(p, target):
    if p >= 1:
        return math.inf
    n = max(0, math.floor(math.log(target) / math.log(p)))
    while p ** (n + 1) >= target:                           # fix the floor if rounding pushed it off by one
        n += 1
    while n > 0 and p ** n < target:
        n -= 1
    return n


def agent_input_tokens(prefix, added, cache_discount=None):
    added = np.asarray(added, dtype=float)
    if added.size == 0:
        return 0.0
    history = np.concatenate([[0.0], np.cumsum(added)[:-1]])   # step i has seen added[:i]
    reads = prefix + history
    if cache_discount is None:
        return float(reads.sum())
    fresh = np.concatenate([[prefix], added[:-1]])              # step 0: cold cache; later: only the newest chunk is new
    cached = reads - fresh
    return float((fresh + cache_discount * cached).sum())
