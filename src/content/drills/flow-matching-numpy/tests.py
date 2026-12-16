# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import numpy as _np

_rng = _np.random.default_rng(0)


def _ref_unpatchify(tokens, T, H, W, C, pt, ph, pw):
    # plain loops: inverse of the (t, h, w) raster order with (pt, ph, pw, C) inside a token
    out = _np.zeros((T, H, W, C), dtype=tokens.dtype)
    n = 0
    for a in range(T // pt):
        for b in range(H // ph):
            for c in range(W // pw):
                out[a * pt:(a + 1) * pt, b * ph:(b + 1) * ph, c * pw:(c + 1) * pw, :] = tokens[n].reshape(pt, ph, pw, C)
                n += 1
    return out


def _gauss_velocity(mu, s):
    # exact flow-matching velocity E[eps - x0 | x_t = x] for data x0 ~ N(mu, s^2), eps ~ N(0, 1), per element
    def v(x, t):
        var = (1 - t) ** 2 * s ** 2 + t ** 2
        r = x - (1 - t) * mu
        e_x0 = mu + (1 - t) * s ** 2 / var * r
        e_eps = t / var * r
        return e_eps - e_x0
    return v


def _raises(fn, what):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{what}: expected ValueError")


def test_interpolate_endpoints():
    "interpolate: t = 0 gives the data, t = 1 gives the noise, t = 0.25 is 3/4 data + 1/4 noise"
    x0 = _rng.normal(size=(3, 4))
    eps = _rng.normal(size=(3, 4))
    _np.testing.assert_allclose(interpolate(x0, eps, 0.0), x0, err_msg="t = 0 should give x0")
    _np.testing.assert_allclose(interpolate(x0, eps, 1.0), eps, err_msg="t = 1 should give eps")
    _np.testing.assert_allclose(interpolate(x0, eps, 0.25), 0.75 * x0 + 0.25 * eps, err_msg="t = 0.25")


def test_interpolate_per_sample_t():
    "interpolate: a t of shape (B,) gives each sample its own t, broadcast over the other axes"
    x0 = _rng.normal(size=(3, 2, 5))
    eps = _rng.normal(size=(3, 2, 5))
    t = _np.array([0.0, 0.5, 1.0])
    got = _np.asarray(interpolate(x0, eps, t))
    assert got.shape == (3, 2, 5), f"shape {got.shape}, expected (3, 2, 5)"
    _np.testing.assert_allclose(got[0], x0[0])
    _np.testing.assert_allclose(got[1], 0.5 * x0[1] + 0.5 * eps[1])
    _np.testing.assert_allclose(got[2], eps[2])


def test_velocity_constant():
    "target_velocity = eps - x0, and it equals d x_t / dt at every t (the path is straight)"
    x0 = _rng.normal(size=(4, 3))
    eps = _rng.normal(size=(4, 3))
    v = _np.asarray(target_velocity(x0, eps))
    _np.testing.assert_allclose(v, eps - x0, err_msg="target_velocity should be eps - x0")
    h = 1e-4
    for t in [0.1, 0.5, 0.9]:
        fd = (_np.asarray(interpolate(x0, eps, t + h)) - _np.asarray(interpolate(x0, eps, t - h))) / (2 * h)
        _np.testing.assert_allclose(fd, v, atol=1e-6, err_msg=f"d x_t / dt at t = {t} should equal the velocity")


def test_fm_loss():
    "fm_loss is the mean squared error over all elements"
    a = _np.array([[1.0, 2.0], [3.0, 4.0]])
    b = _np.array([[1.0, 0.0], [3.0, 1.0]])
    got = fm_loss(a, b)
    assert abs(got - (0 + 4 + 0 + 9) / 4) < 1e-12, f"fm_loss = {got}, expected 3.25"
    assert abs(fm_loss(a, a)) < 1e-12, "loss of identical inputs should be 0"
    p, q = _rng.normal(size=(5, 3, 2)), _rng.normal(size=(5, 3, 2))
    assert abs(fm_loss(p, q) - _np.mean((p - q) ** 2)) < 1e-12, "should average over every element"


def test_euler_time_grid():
    "euler_sample calls the velocity at t = 1, 0.75, 0.5, 0.25 for 4 steps (never at t = 0)"
    seen = []

    def v(x, t):
        seen.append(round(float(t), 10))
        return _np.zeros_like(x)

    out = euler_sample(v, _np.ones(3), 4)
    assert seen == [1.0, 0.75, 0.5, 0.25], f"velocity was called at t = {seen}"
    _np.testing.assert_allclose(out, _np.ones(3), err_msg="zero velocity should not move x")


def test_one_step_point_mass():
    "single data point c: exact velocity (x - c) / t, so ONE Euler step from noise lands exactly on c"
    c = _np.array([1.5, -0.5, 2.0])
    v = lambda x, t: (x - c) / t
    for n in [1, 5]:
        x1 = _rng.normal(size=3)
        got = euler_sample(v, x1, n)
        _np.testing.assert_allclose(got, c, atol=1e-10, err_msg=f"{n} step(s) should land on c")


def test_gaussian_target():
    "with the exact velocity for data N(2, 0.5²), 100 Euler steps turn N(0, 1) noise into mean ≈ 2, std ≈ 0.5"
    mu, s = 2.0, 0.5
    x1 = _np.random.default_rng(1).normal(size=20000)
    out = _np.asarray(euler_sample(_gauss_velocity(mu, s), x1, 100))
    assert abs(out.mean() - mu) < 0.03, f"mean {out.mean():.3f}, expected about {mu}"
    assert abs(out.std() - s) < 0.03, f"std {out.std():.3f}, expected about {s}"


def test_patchify_shapes():
    "patchify_video: (8, 16, 16, 4) -> (256, 32) with patch (2, 2, 2) and (512, 16) with (1, 2, 2)"
    lat = _np.zeros((8, 16, 16, 4))
    got = _np.shape(patchify_video(lat, 2, 2, 2))
    assert got == (256, 32), f"shape {got}, expected (256, 32)"
    got = _np.shape(patchify_video(lat, 1, 2, 2))
    assert got == (512, 16), f"shape {got}, expected (512, 16)"
    got = _np.shape(patchify_video(_np.zeros((13, 60, 90, 16)), 1, 2, 2))
    assert got == (17550, 64), f"CogVideoX-5B-sized latent: shape {got}, expected (17550, 64)"


def test_patchify_order():
    "tokens go in (t, h, w) raster order; each token is its patch flattened in (pt, ph, pw, C) order"
    T, H, W, C, pt, ph, pw = 4, 4, 6, 2, 2, 2, 3
    lat = _np.arange(T * H * W * C).reshape(T, H, W, C)
    tok = _np.asarray(patchify_video(lat, pt, ph, pw))
    _np.testing.assert_array_equal(tok[0], lat[0:2, 0:2, 0:3, :].reshape(-1), err_msg="token 0")
    _np.testing.assert_array_equal(tok[1], lat[0:2, 0:2, 3:6, :].reshape(-1), err_msg="token 1 should be the next patch along W")
    _np.testing.assert_array_equal(tok[2], lat[0:2, 2:4, 0:3, :].reshape(-1), err_msg="token 2 should start the next row (H)")
    _np.testing.assert_array_equal(tok[4], lat[2:4, 0:2, 0:3, :].reshape(-1), err_msg="token 4 should start the next time slice")


def test_patchify_roundtrip():
    "the tokens can be put back exactly; ValueError when a size is not divisible"
    lat = _rng.normal(size=(6, 8, 10, 3))
    tok = _np.asarray(patchify_video(lat, 2, 4, 5))
    assert _np.array_equal(_ref_unpatchify(tok, 6, 8, 10, 3, 2, 4, 5), lat), "round trip changed the latent"
    _raises(lambda: patchify_video(_np.zeros((5, 8, 8, 1)), 2, 2, 2), "T = 5, pt = 2")
    _raises(lambda: patchify_video(_np.zeros((4, 8, 9, 1)), 1, 2, 2), "W = 9, pw = 2")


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
