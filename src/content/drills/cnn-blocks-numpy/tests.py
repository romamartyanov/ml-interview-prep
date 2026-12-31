# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import math as _math
import numpy as _np

_rng = _np.random.default_rng(0)


def _conv(x, w, b=None, stride=1, padding=0, groups=1):
    # reference conv: NCHW input, (C_out, C_in / groups, k_h, k_w) weights, zero padding, no kernel flip
    N, C, H, W = x.shape
    O, Cg, kh, kw = w.shape
    xp = _np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    Ho = (H + 2 * padding - kh) // stride + 1
    Wo = (W + 2 * padding - kw) // stride + 1
    out = _np.zeros((N, O, Ho, Wo))
    og = O // groups
    for g in range(groups):
        xs, ws = xp[:, g * Cg:(g + 1) * Cg], w[g * og:(g + 1) * og]
        for u in range(kh):
            for v in range(kw):
                patch = xs[:, :, u:u + stride * (Ho - 1) + 1:stride, v:v + stride * (Wo - 1) + 1:stride]
                out[:, g * og:(g + 1) * og] += _np.einsum("nchw,oc->nohw", patch, ws[:, :, u, v])
    if b is not None:
        out += _np.asarray(b)[None, :, None, None]
    return out


def _bn(y, gamma, beta, mean, var, eps):
    # BatchNorm in eval mode: fixed running statistics, one affine map per channel
    s = lambda a: _np.asarray(a, dtype=float)[None, :, None, None]
    return s(gamma) * (y - s(mean)) / _np.sqrt(s(var) + eps) + s(beta)


def _rand_bn(C, eps=1e-5, var_lo=0.5, var_hi=2.0):
    return (_rng.uniform(0.5, 1.5, C), _rng.normal(size=C), _rng.normal(size=C), _rng.uniform(var_lo, var_hi, C), eps)


def _close(got, want, what, atol=1e-6):
    got = _np.asarray(got, dtype=float)
    assert got.shape == want.shape, f"{what}: shape {got.shape}, expected {want.shape}"
    err = float(_np.max(_np.abs(got - want)))
    assert err <= atol, f"{what}: max abs error {err:.3g} (allowed {atol})"


def _raises(fn, exc, what):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"{what}: expected {exc.__name__}")


def _cost(got, params, macs, what):
    assert isinstance(got, dict), f"{what}: expected a dict, got {type(got).__name__}"
    assert got["params"] == params, f"{what}: params {got['params']:,}, expected {params:,}"
    assert got["macs"] == macs, f"{what}: macs {got['macs']:,}, expected {macs:,}"


def _block(kind, c, h, w, layer_params, layer_macs, **kw):
    got = block_cost(kind, c, h, w, **kw)
    what = f"block_cost({kind!r}, c={c}, {h}x{w}" + "".join(f", {k}={v}" for k, v in kw.items()) + ")"
    layers = got["layers"]
    p = [l["params"] for l in layers]
    m = [l["macs"] for l in layers]
    assert p == layer_params, f"{what}: layer params {p}, expected {layer_params}"
    assert m == layer_macs, f"{what}: layer macs {m}, expected {layer_macs}"
    assert all(isinstance(l.get("name"), str) for l in layers), f"{what}: every layer needs a 'name' string"
    _cost(got, sum(layer_params), sum(layer_macs), what + " totals")
    return got


# ---------- 1. conv_cost ----------

def test_conv_cost_resnet():
    "conv_cost: 3×3 conv 64→64 at 56×56 → 36,864 params, 115,605,504 MACs"
    _cost(conv_cost(64, 64, 3, 56, 56), 36_864, 115_605_504, "3x3 64->64 at 56x56")
    _cost(conv_cost(256, 64, 1, 56, 56), 16_384, 16_384 * 3136, "1x1 256->64 at 56x56")
    _cost(conv_cost(3, 64, 7, 112, 112), 9_408, 9_408 * 112 * 112, "7x7 stem 3->64 at 112x112")


def test_conv_cost_depthwise():
    "conv_cost, depthwise (groups = C): 3×3 at C = 32 → 288 params, 32× fewer than a full 3×3 conv"
    dw = conv_cost(32, 32, 3, 112, 112, groups=32)
    _cost(dw, 288, 288 * 112 * 112, "depthwise 3x3, C=32, 112x112")
    full = conv_cost(32, 32, 3, 112, 112)
    assert full["params"] == 32 * dw["params"], f"full 3x3 conv has {full['params']} params, expected 32 x 288 = 9216"


def test_conv_cost_grouped():
    "conv_cost, grouped: 3×3 64→128 with groups = 4 → 18,432 params; g groups divide the cost by g"
    _cost(conv_cost(64, 128, 3, 28, 28, groups=4), 18_432, 18_432 * 784, "3x3 64->128 groups=4 at 28x28")
    full = conv_cost(64, 128, 3, 28, 28)
    for g in (1, 2, 8, 32, 64):
        got = conv_cost(64, 128, 3, 28, 28, groups=g)
        _cost(got, full["params"] // g, full["macs"] // g, f"3x3 64->128 groups={g}")


def test_conv_cost_bias():
    "conv_cost, bias=True adds c_out params and no MACs (36,864 → 36,928; depthwise 288 → 320)"
    _cost(conv_cost(64, 64, 3, 56, 56, bias=True), 36_928, 115_605_504, "3x3 64->64 with bias")
    _cost(conv_cost(32, 32, 3, 10, 10, groups=32, bias=True), 320, 28_800, "depthwise 3x3 C=32 with bias")
    _cost(conv_cost(64, 64, 3, 56, 56, bias=False), 36_864, 115_605_504, "bias=False")


def test_conv_cost_invalid():
    "conv_cost raises ValueError when c_in or c_out is not divisible by groups"
    _raises(lambda: conv_cost(30, 32, 3, 8, 8, groups=4), ValueError, "c_in=30, groups=4")
    _raises(lambda: conv_cost(32, 30, 3, 8, 8, groups=4), ValueError, "c_out=30, groups=4")


# ---------- 2. block_cost ----------

def test_block_bottleneck():
    "block_cost bottleneck, c = 256 at 56×56: 16,384 + 36,864 + 16,384 = 69,632 params, MACs = params × 56 × 56"
    p = [16_384, 36_864, 16_384]
    _block("bottleneck", 256, 56, 56, p, [x * 3136 for x in p])
    m = 128  # c = 512 -> mid 128
    p = [512 * m, 9 * m * m, m * 512]
    _block("bottleneck", 512, 28, 28, p, [x * 784 for x in p])


def test_block_basic():
    "block_cost basic, c = 256: two 3×3 convs = 1,179,648 params, about 17× a bottleneck of the same width"
    p = [589_824, 589_824]
    got = _block("basic", 256, 56, 56, p, [x * 3136 for x in p])
    assert got["params"] == 1_179_648, f"basic block at c=256: {got['params']:,} params, expected 1,179,648"
    p = [9 * 64 * 64] * 2
    _block("basic", 64, 7, 9, p, [x * 63 for x in p])


def test_block_inverted():
    "block_cost inverted, c = 24, t = 6: expand 24→144 (3,456) + depthwise 3×3 (1,296) + project 144→24 (3,456)"
    c, t = 24, 6
    e = t * c
    p = [c * e, 9 * e, e * c]
    assert p == [3_456, 1_296, 3_456]
    _block("inverted", c, 56, 56, p, [x * 3136 for x in p], t=t)
    c, t = 16, 4
    e = t * c
    p = [c * e, 9 * e, e * c]
    _block("inverted", c, 14, 14, p, [x * 196 for x in p], t=t)
    p = [32 * 192, 9 * 192, 192 * 32]          # default t = 6
    _block("inverted", 32, 7, 7, p, [x * 49 for x in p])


def test_block_inverted_t1():
    "block_cost inverted with t = 1 has no expansion layer: depthwise 3×3 + project only"
    c = 32
    p = [9 * c, c * c]
    _block("inverted", c, 112, 112, p, [x * 112 * 112 for x in p], t=1)


def test_block_se():
    "SE adds 2·C²/r + C/r + C params and 2·C²/r MACs (once per image), after the block's last 3×3 / depthwise output"
    def se(C, r):
        hdn = C // r
        return [C * hdn + hdn, hdn * C + C], [C * hdn, hdn * C]

    # basic, c = 64, r = 16: SE on the output of the second 3x3 (C = 64) -> +580 params, +512 MACs
    sp, sm = se(64, 16)
    assert sum(sp) == 2 * 64 * 64 // 16 + 64 // 16 + 64 == 580
    p = [9 * 64 * 64] * 2
    _block("basic", 64, 56, 56, p + sp, [x * 3136 for x in p] + sm, se_ratio=16)
    # bottleneck, c = 256, r = 16: SE on the block output (C = 256)
    sp, sm = se(256, 16)
    p = [16_384, 36_864, 16_384]
    _block("bottleneck", 256, 56, 56, p + sp, [x * 3136 for x in p] + sm, se_ratio=16)
    # inverted, c = 24, t = 6, r = 4: SE on the depthwise output (C = 144), before the projection
    sp, sm = se(144, 4)
    assert sum(sp) == 10_548
    p, m = [3_456, 1_296], [3_456 * 784, 1_296 * 784]
    _block("inverted", 24, 28, 28, p + sp + [3_456], m + sm + [3_456 * 784], t=6, se_ratio=4)


def test_block_invalid():
    "block_cost raises ValueError for an unknown block kind"
    _raises(lambda: block_cost("dense", 64, 8, 8), ValueError, "kind='dense'")


# ---------- 3. fold_bn ----------

def test_fold_bn_matches():
    "fold_bn: conv + BN in eval mode = the folded conv on random input (with and without conv bias)"
    x = _rng.normal(size=(2, 3, 7, 6))
    w = _rng.normal(size=(5, 3, 3, 3))
    b = _rng.normal(size=5)
    for bias in (b, None):
        g, be, mu, var, eps = bn = _rand_bn(5)
        args = [a.copy() for a in (w, g, be, mu, var)]
        want = _bn(_conv(x, w, bias, padding=1), *bn)
        w2, b2 = fold_bn(w, bias, g, be, mu, var)
        assert _np.shape(b2) == (5,), f"folded bias shape {_np.shape(b2)}, expected (5,) (b=None counts as zeros)"
        _close(_conv(x, _np.asarray(w2), b2, padding=1), want, f"b={'None' if bias is None else 'random'}")
        for a, a0, name in zip((w, g, be, mu, var), args, ("w", "gamma", "beta", "mean", "var")):
            assert _np.array_equal(a, a0), f"fold_bn changed its input {name}"


def test_fold_bn_eps():
    "fold_bn uses eps: default 1e-5, and the eps you pass (small running variance makes a wrong eps visible)"
    x = _rng.normal(size=(1, 4, 6, 6))
    w = _rng.normal(size=(4, 4, 3, 3))
    bn = _rand_bn(4, eps=1e-5, var_lo=1e-5, var_hi=4e-5)
    w2, b2 = fold_bn(w, None, *bn[:4])
    _close(_conv(x, _np.asarray(w2), b2), _bn(_conv(x, w), *bn), "default eps=1e-5", atol=1e-6 * 300)
    bn = _rand_bn(4, eps=1e-3, var_lo=1e-4, var_hi=5e-4)
    w2, b2 = fold_bn(w, None, *bn)
    _close(_conv(x, _np.asarray(w2), b2), _bn(_conv(x, w), *bn), "eps=1e-3 passed in", atol=1e-6 * 30)


def test_fold_bn_depthwise():
    "fold_bn works for a depthwise conv (weights (C, 1, 3, 3)): the scale goes per OUTPUT channel"
    C = 6
    x = _rng.normal(size=(2, C, 5, 5))
    w = _rng.normal(size=(C, 1, 3, 3))
    b = _rng.normal(size=C)
    bn = _rand_bn(C, eps=1e-3)
    w2, b2 = fold_bn(w, b, *bn)
    _close(_conv(_np.asarray(x), _np.asarray(w2), b2, padding=1, groups=C), _bn(_conv(x, w, b, padding=1, groups=C), *bn), "depthwise")


def test_fold_bn_by_hand():
    "fold_bn by hand: w = 2, b = 1, γ = 3, β = 0.5, μ = 2, σ² = 4 − ε → w' = 3, b' = −1"
    eps = 1e-5
    w2, b2 = fold_bn(_np.full((1, 1, 1, 1), 2.0), _np.array([1.0]), _np.array([3.0]), _np.array([0.5]), _np.array([2.0]), _np.array([4.0 - eps]))
    _close(w2, _np.full((1, 1, 1, 1), 3.0), "w' = 2 * 3 / 2", atol=1e-9)
    _close(b2, _np.array([-1.0]), "b' = (1 - 2) * 3 / 2 + 0.5", atol=1e-9)


# ---------- 4. repvgg_merge ----------

def _branches(x, k3, bn3, k1, bn1, bn_id=None, stride=1):
    y = _bn(_conv(x, k3, stride=stride, padding=1), *bn3) + _bn(_conv(x, k1, stride=stride), *bn1)
    if bn_id is not None:
        y = y + _bn(x, *bn_id)
    return y


def test_repvgg_by_hand():
    "repvgg_merge by hand: identity branch with γ = 2 → 2 at the centre of channel i → i; a 1×1 kernel lands in the centre"
    C = 3
    plain = lambda n, g=1.0: (_np.full(n, g), _np.zeros(n), _np.zeros(n), _np.full(n, 1 - 1e-5), 1e-5)  # scale g, shift 0
    k, b = repvgg_merge(_np.zeros((C, C, 3, 3)), plain(C), _np.zeros((C, C, 1, 1)), plain(C), plain(C, 2.0))
    want = _np.zeros((C, C, 3, 3))
    for i in range(C):
        want[i, i, 1, 1] = 2.0
    _close(k, want, "identity kernel", atol=1e-9)
    _close(b, _np.zeros(C), "bias", atol=1e-9)
    # a 1x1 kernel of ones with a neutral BN lands in the centre only
    k, b = repvgg_merge(_np.zeros((1, 1, 3, 3)), plain(1), _np.ones((1, 1, 1, 1)), plain(1))
    want = _np.zeros((1, 1, 3, 3))
    want[0, 0, 1, 1] = 1.0
    _close(k, want, "1x1 kernel padded to 3x3", atol=1e-9)


def test_repvgg_identity():
    "repvgg_merge, c_in = c_out = 4: one 3×3 conv (padding 1) = 3×3+BN + 1×1+BN + identity+BN on random input"
    C = 4
    x = _rng.normal(size=(2, C, 6, 7))
    k3, k1 = _rng.normal(size=(C, C, 3, 3)), _rng.normal(size=(C, C, 1, 1))
    bn3, bn1, bnid = _rand_bn(C, 1e-5), _rand_bn(C, 1e-3, 0.01, 0.05), _rand_bn(C, 1e-2, 0.01, 0.05)
    k, b = repvgg_merge(k3, bn3, k1, bn1, bnid)
    assert _np.shape(k) == (C, C, 3, 3) and _np.shape(b) == (C,), f"shapes {_np.shape(k)}, {_np.shape(b)}; expected (4, 4, 3, 3), (4,)"
    _close(_conv(x, _np.asarray(k), b, padding=1), _branches(x, k3, bn3, k1, bn1, bnid), "three branches", atol=1e-6 * 10)


def test_repvgg_no_identity():
    "repvgg_merge, c_in = 3 → c_out = 5 (no identity branch): merged conv = 3×3+BN + 1×1+BN"
    x = _rng.normal(size=(2, 3, 5, 6))
    k3, k1 = _rng.normal(size=(5, 3, 3, 3)), _rng.normal(size=(5, 3, 1, 1))
    bn3, bn1 = _rand_bn(5, 1e-3, 0.01, 0.05), _rand_bn(5)
    k, b = repvgg_merge(k3, bn3, k1, bn1)
    _close(_conv(x, _np.asarray(k), b, padding=1), _branches(x, k3, bn3, k1, bn1), "two branches", atol=1e-6 * 10)


def test_repvgg_stride2():
    "repvgg_merge also works for a stride-2 layer (no identity): 3×3 pad 1 vs 1×1 pad 0 stay aligned"
    x = _rng.normal(size=(1, 4, 8, 9))
    k3, k1 = _rng.normal(size=(6, 4, 3, 3)), _rng.normal(size=(6, 4, 1, 1))
    bn3, bn1 = _rand_bn(6), _rand_bn(6)
    k, b = repvgg_merge(k3, bn3, k1, bn1)
    _close(_conv(x, _np.asarray(k), b, stride=2, padding=1), _branches(x, k3, bn3, k1, bn1, stride=2), "stride 2")


def test_repvgg_invalid():
    "repvgg_merge raises ValueError if an identity BN is given while c_in ≠ c_out"
    bn = _rand_bn(5)
    _raises(lambda: repvgg_merge(_np.ones((5, 3, 3, 3)), bn, _np.ones((5, 3, 1, 1)), bn, bn), ValueError, "c_in=3, c_out=5 with bn_id")


# ---------- 5. compound_scale ----------

_KEYS = ("depth_mult", "width_mult", "res_mult", "flops_mult", "depth", "width", "resolution")


def _scale(*a, **kw):
    got = compound_scale(*a, **kw)
    missing = [k for k in _KEYS if k not in got]
    assert not missing, f"compound_scale result is missing keys {missing}"
    return got


def test_compound_constants():
    "compound_scale: EfficientNet's α = 1.2, β = 1.1, γ = 1.15 give α·β²·γ² ≈ 1.9203 (FLOPs about ×2 per φ step)"
    got = _scale(1)
    for k, want in (("depth_mult", 1.2), ("width_mult", 1.1), ("res_mult", 1.15), ("flops_mult", 1.2 * 1.1 ** 2 * 1.15 ** 2)):
        assert abs(got[k] - want) < 1e-9, f"phi=1: {k} = {got[k]}, expected {want}"
    assert abs(got["flops_mult"] - 1.9203) < 1e-4, f"phi=1: flops_mult = {got['flops_mult']}, expected about 1.9203"


def test_compound_phi0():
    "compound_scale with φ = 0 changes nothing: all multipliers 1, depth / width / resolution = the base values"
    got = _scale(0, base_depth=16, base_width=32, base_res=224)
    for k in ("depth_mult", "width_mult", "res_mult", "flops_mult"):
        assert abs(got[k] - 1) < 1e-12, f"phi=0: {k} = {got[k]}, expected 1"
    assert (got["depth"], got["width"], got["resolution"]) == (16, 32, 224), f"phi=0: got {got['depth'], got['width'], got['resolution']}, expected (16, 32, 224)"


def test_compound_flops():
    "FLOPs multiplier = d·w²·r² (not d·w·r): φ = 3 → ≈ 7.08; also for other φ and constants"
    got = _scale(3)
    assert abs(got["flops_mult"] - 7.0809) < 1e-3, f"phi=3: flops_mult = {got['flops_mult']:.4f}, expected about 7.0809 (= 1.9203^3)"
    for phi, a, b, g in [(2, 1.2, 1.1, 1.15), (0.5, 1.4, 1.2, 1.3), (4, 1.1, 1.3, 1.05), (-1, 1.2, 1.1, 1.15)]:
        got = _scale(phi, alpha=a, beta=b, gamma=g)
        d, w, r = a ** phi, b ** phi, g ** phi
        for k, want in (("depth_mult", d), ("width_mult", w), ("res_mult", r), ("flops_mult", d * w * w * r * r)):
            assert abs(got[k] - want) < 1e-9 * max(1, want), f"phi={phi}, alpha={a}, beta={b}, gamma={g}: {k} = {got[k]}, expected {want}"


def test_compound_rounding():
    "rounding: depth = ceil, resolution = nearest integer, width = nearest multiple of 8 that is ≥ 8 and not >10% below"
    got = _scale(1, base_depth=16, base_width=32, base_res=224)
    assert got["depth"] == 20, f"phi=1: depth = ceil(16 * 1.2 = 19.2) = 20, got {got['depth']}"
    assert got["resolution"] == 258, f"phi=1: resolution = round(224 * 1.15 = 257.6) = 258, got {got['resolution']}"
    assert got["width"] == 32, f"phi=1: width 32 * 1.1 = 35.2 -> 32, got {got['width']}"
    got = _scale(2, base_depth=16, base_width=32, base_res=224)
    assert (got["depth"], got["width"], got["resolution"]) == (24, 40, 296), \
        f"phi=2: depth ceil(23.04) = 24, width 38.72 -> 40, resolution round(296.24) = 296; got {got['depth'], got['width'], got['resolution']}"
    # beta = 1 keeps the width at base_width, so these test the multiple-of-8 rule directly
    for base, want in [(36, 40), (35, 32), (19, 24), (11, 16), (4, 8), (3, 8), (64, 64), (100, 104)]:
        w = _scale(1, beta=1.0, base_width=base)["width"]
        assert w == want, f"width {base} -> {w}, expected {want}"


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
