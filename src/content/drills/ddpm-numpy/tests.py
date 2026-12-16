# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)
_T = 1000
_B = _np.linspace(1e-4, 0.02, _T)
_AB = _np.cumprod(1 - _B)


def _oracle(mu, sigma):
    def eps_model(x, t):
        ab = _AB[t]
        return _np.sqrt(1 - ab) * (x - _np.sqrt(ab) * mu) / (ab * sigma**2 + 1 - ab)
    return eps_model


def test_schedule_values():
    "linear_schedule: β from 1e-4 to 0.02, α = 1 − β, ᾱ matches known values"
    betas, alphas, abars = linear_schedule(1000, 1e-4, 0.02)
    for name, a in (("betas", betas), ("alphas", alphas), ("alpha_bars", abars)):
        assert _np.shape(a) == (1000,), f"{name} shape {_np.shape(a)}, expected (1000,)"
    _np.testing.assert_allclose([betas[0], betas[-1]], [1e-4, 0.02], rtol=1e-12)
    _np.testing.assert_allclose(alphas, 1 - betas, rtol=1e-12)
    _np.testing.assert_allclose([abars[0], abars[499], abars[999]], [0.9999, 0.0785872429, 4.03582977e-5], rtol=1e-6)


def test_schedule_cumprod():
    "ᾱ is the running product of α (small custom schedule)"
    betas, alphas, abars = linear_schedule(5, 0.1, 0.5)
    _np.testing.assert_allclose(betas, [0.1, 0.2, 0.3, 0.4, 0.5], rtol=1e-12)
    _np.testing.assert_allclose(abars, [0.9, 0.72, 0.504, 0.3024, 0.1512], rtol=1e-12)


def test_q_sample_example():
    "q_sample matches the worked example: x₀ = 0.8, ε = 0.5 at t = 499 gives ≈ 0.704"
    got = q_sample(_np.array([0.8]), 499, _np.array([0.5]), _AB)
    _np.testing.assert_allclose(got, [_np.sqrt(_AB[499]) * 0.8 + _np.sqrt(1 - _AB[499]) * 0.5], rtol=1e-12)
    _np.testing.assert_allclose(got, [0.70422], atol=1e-4)


def test_q_sample_batch_t():
    "q_sample with one t per example broadcasts over (B, C, H, W)"
    x0 = _rng.standard_normal((4, 3, 2, 2))
    noise = _rng.standard_normal((4, 3, 2, 2))
    t = _np.array([0, 10, 500, 999])
    got = q_sample(x0, t, noise, _AB)
    assert _np.shape(got) == (4, 3, 2, 2), f"shape {_np.shape(got)}, expected (4, 3, 2, 2)"
    for i, ti in enumerate(t):
        _np.testing.assert_allclose(got[i], _np.sqrt(_AB[ti]) * x0[i] + _np.sqrt(1 - _AB[ti]) * noise[i], rtol=1e-12)


def test_q_sample_stats():
    "q_sample statistics: mean √ᾱ·x₀ and variance 1 − ᾱ"
    x0 = _np.full((200000, 1), 2.0)
    noise = _rng.standard_normal((200000, 1))
    got = q_sample(x0, 250, noise, _AB)
    assert abs(got.mean() - _np.sqrt(_AB[250]) * 2.0) < 0.01, f"mean {got.mean():.4f}, expected {_np.sqrt(_AB[250]) * 2:.4f}"
    assert abs(got.var() - (1 - _AB[250])) < 0.01, f"variance {got.var():.4f}, expected {1 - _AB[250]:.4f}"


def test_training_loss():
    "training_loss is the mean squared error, a float, 0 when exact"
    a = _np.array([[1.0, 2.0], [3.0, 4.0]])
    b = _np.array([[1.0, 0.0], [3.0, 1.0]])
    got = training_loss(a, b)
    assert isinstance(got, float), f"type {type(got).__name__}, expected float"
    assert abs(got - (4 + 9) / 4) < 1e-12, f"got {got}, expected 3.25"
    assert training_loss(a, a) == 0.0


def test_predict_x0_exact():
    "predict_x0 recovers x₀ exactly when ε is the true noise (int t and per-example t)"
    x0 = _rng.standard_normal((3, 8))
    noise = _rng.standard_normal((3, 8))
    for t in (0, 300, 900):
        _np.testing.assert_allclose(predict_x0(q_sample(x0, t, noise, _AB), noise, t, _AB), x0, atol=1e-9)
    tb = _np.array([5, 400, 800])
    _np.testing.assert_allclose(predict_x0(q_sample(x0, tb, noise, _AB), noise, tb, _AB), x0, atol=1e-9)


def test_ddim_step_reference():
    "ddim_step matches the reference DDIM (η = 0) update"
    x = _rng.standard_normal((5, 4))
    eps = _rng.standard_normal((5, 4))
    for t, tp in ((999, 949), (500, 300), (40, 0)):
        x0h = (x - _np.sqrt(1 - _AB[t]) * eps) / _np.sqrt(_AB[t])
        want = _np.sqrt(_AB[tp]) * x0h + _np.sqrt(1 - _AB[tp]) * eps
        _np.testing.assert_allclose(ddim_step(x, eps, t, tp, _AB), want, rtol=1e-10, atol=1e-12)


def test_ddim_step_to_clean():
    "t_prev = −1 returns the x₀ guess; with the true noise a step lands on q_sample(x₀, t_prev)"
    x0 = _rng.standard_normal((2, 6))
    noise = _rng.standard_normal((2, 6))
    xt = q_sample(x0, 700, noise, _AB)
    _np.testing.assert_allclose(ddim_step(xt, noise, 700, -1, _AB), x0, atol=1e-9)
    _np.testing.assert_allclose(ddim_step(xt, noise, 700, 200, _AB), q_sample(x0, 200, noise, _AB), atol=1e-9)


def test_sampler_gaussian():
    "ddim_sample with the exact oracle lands on the target: mean ≈ 1.5, std ≈ 0.5"
    calls = []
    oracle = _oracle(1.5, 0.5)

    def counted(x, t):
        calls.append(int(t))
        return oracle(x, t)

    x = ddim_sample(counted, (4000, 2), 50, _AB, _np.random.default_rng(1))
    assert _np.shape(x) == (4000, 2), f"shape {_np.shape(x)}, expected (4000, 2)"
    assert len(calls) == 50, f"{len(calls)} model calls, expected 50 (one per step)"
    assert calls[0] == 999, f"first call at t = {calls[0]}, expected the noisiest step 999"
    assert abs(x.mean() - 1.5) < 0.05, f"mean {x.mean():.3f}, expected ≈ 1.5"
    assert abs(x.std() - 0.5) < 0.05, f"std {x.std():.3f}, expected ≈ 0.5"


def test_sampler_deterministic():
    "ddim_sample is deterministic: the same seed gives the same samples"
    a = ddim_sample(_oracle(-1.0, 0.3), (500,), 20, _AB, _np.random.default_rng(7))
    b = ddim_sample(_oracle(-1.0, 0.3), (500,), 20, _AB, _np.random.default_rng(7))
    _np.testing.assert_array_equal(a, b)
    assert abs(a.mean() + 1.0) < 0.1, f"mean {a.mean():.3f}, expected ≈ −1.0"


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
