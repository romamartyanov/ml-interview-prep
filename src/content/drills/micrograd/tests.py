# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import random as _random

_rnd = _random.Random(0)


def _close(a, b, tol=1e-6, what=""):
    assert abs(a - b) <= tol * max(1.0, abs(b)), f"{what}: got {a}, expected {b}"


def _check_grads(f, xs, tol=1e-5):
    """Build f on Values, call backward, compare every input grad with a central finite difference."""
    vs = [Value(x) for x in xs]
    out = f(vs)
    out.backward()
    eps = 1e-6
    for i in range(len(xs)):
        up = list(xs); up[i] += eps
        dn = list(xs); dn[i] -= eps
        num = (f([Value(x) for x in up]).data - f([Value(x) for x in dn]).data) / (2 * eps)
        _close(vs[i].grad, num, tol, f"d/dx{i}")


def test_forward_ops():
    "forward values of +, *, **, -, / (also with plain numbers on the left)"
    a, b = Value(2.0), Value(-3.0)
    for got, want, name in [
        (a + b, -1.0, "a + b"), (a * b, -6.0, "a * b"), (a ** 3, 8.0, "a ** 3"), (a - b, 5.0, "a - b"),
        (a / b, -2 / 3, "a / b"), (-a, -2.0, "-a"), (2 + a, 4.0, "2 + a"), (3 * a, 6.0, "3 * a"),
        (1 - a, -1.0, "1 - a"), (1 / a, 0.5, "1 / a"), (a + 1.5, 3.5, "a + 1.5"),
    ]:
        assert isinstance(got, Value), f"{name} should return a Value, got {type(got).__name__}"
        _close(got.data, want, 1e-12, name)


def test_hand_computed():
    "f = a·b + c at a=2, b=−3, c=10: ∂f/∂a = −3, ∂f/∂b = 2, ∂f/∂c = 1"
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    f = a * b + c
    f.backward()
    _close(f.data, 4.0, 1e-12, "f")
    _close(f.grad, 1.0, 1e-12, "df/df")
    _close(a.grad, -3.0, 1e-12, "df/da")
    _close(b.grad, 2.0, 1e-12, "df/db")
    _close(c.grad, 1.0, 1e-12, "df/dc")


def test_fanout_accumulates():
    "a value used twice gets the sum of both gradients (x + x, x·x, x·x·x)"
    x = Value(3.0)
    (x + x).backward()
    _close(x.grad, 2.0, 1e-12, "d(x+x)/dx")
    x = Value(3.0)
    (x * x).backward()
    _close(x.grad, 6.0, 1e-12, "d(x*x)/dx")
    x = Value(3.0)
    (x * x * x).backward()
    _close(x.grad, 27.0, 1e-12, "d(x^3)/dx")


def test_tanh_relu():
    "tanh and relu: values and local gradients (relu gives 0 for negative input)"
    x = Value(0.5)
    y = x.tanh()
    y.backward()
    _close(y.data, _math.tanh(0.5), 1e-12, "tanh(0.5)")
    _close(x.grad, 1 - _math.tanh(0.5) ** 2, 1e-12, "dtanh/dx")
    p, n = Value(1.5), Value(-2.0)
    out = p.relu() * 2 + n.relu() * 3
    out.backward()
    _close(out.data, 3.0, 1e-12, "relu forward")
    _close(p.grad, 2.0, 1e-12, "relu grad, positive input")
    _close(n.grad, 0.0, 1e-12, "relu grad, negative input")


def test_pow_div_sub_finite_diff():
    "**, / and − agree with finite differences"
    f = lambda v: (v[0] - v[1]) ** 2 / (v[0] + 3) + 1 / v[1] - v[2] ** 0.5
    _check_grads(f, [1.3, -0.7, 2.2])
    _check_grads(f, [-0.4, 2.5, 0.3])


def test_shared_node_two_branches():
    "backward on a graph where h = tanh(x) feeds two branches: h·h + 3h"
    x = Value(0.8)
    h = x.tanh()
    out = h * h + h * 3
    out.backward()
    t = _math.tanh(0.8)
    _close(h.grad, 2 * t + 3, 1e-9, "d out/dh")
    _close(x.grad, (2 * t + 3) * (1 - t * t), 1e-9, "d out/dx (needs a topological order)")


def test_random_expressions():
    "random expressions mixing every op agree with finite differences"
    f1 = lambda v: ((v[0] * v[1]).tanh() + v[2] * v[0] - 2) ** 2 + (v[1] + 1).relu() * v[2]
    f2 = lambda v: (v[0] + v[1] * v[2]).tanh() * v[0] / (1 + v[2] ** 2) - 3 / (2 + v[1] ** 2)
    for _ in range(5):
        xs = [_rnd.uniform(-1.5, 1.5) for _ in range(3)]
        if abs(xs[1] + 1) < 1e-3:
            continue  # relu kink
        _check_grads(f1, xs)
        _check_grads(f2, xs)


def test_mlp_gradcheck():
    "a 2-layer MLP (3 → 4 → 1, tanh) matches finite differences for every weight"
    n_in, n_hid = 3, 4
    data = [([0.5, -1.0, 2.0], 1.0), ([-0.3, 0.8, -1.2], -1.0)]
    n_params = n_hid * n_in + n_hid + n_hid + 1

    def loss(ps):
        it = iter(ps)
        W1 = [[next(it) for _ in range(n_in)] for _ in range(n_hid)]
        b1 = [next(it) for _ in range(n_hid)]
        W2 = [next(it) for _ in range(n_hid)]
        b2 = next(it)
        total = 0
        for x, y in data:
            h = [sum((w * xi for w, xi in zip(row, x)), b).tanh() for row, b in zip(W1, b1)]
            pred = sum((w * hi for w, hi in zip(W2, h)), b2)
            total = total + (pred - y) ** 2
        return total / len(data)

    ps = [_rnd.uniform(-1, 1) for _ in range(n_params)]
    _check_grads(loss, ps)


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
