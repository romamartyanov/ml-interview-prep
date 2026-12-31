import math

import numpy as np


def conv_cost(c_in, c_out, k, h_out, w_out, groups=1, bias=False):
    if c_in % groups or c_out % groups:
        raise ValueError(f"channels {c_in} -> {c_out} are not divisible by groups={groups}")
    weights = k * k * (c_in // groups) * c_out            # each output channel sees only c_in / groups input channels
    params = weights + (c_out if bias else 0)
    macs = weights * h_out * w_out                        # every weight is used once per output pixel
    return {"params": params, "macs": macs}


def _layer(name, cost):
    return {"name": name, "params": cost["params"], "macs": cost["macs"]}


def _se(C, r):
    # squeeze-and-excitation on a C-channel feature map: global average pool -> FC C->C/r + ReLU -> FC C/r->C + sigmoid
    # the FCs act on one pooled vector per image, so their MACs are not multiplied by H*W
    h = C // r
    return [{"name": "se_fc1", "params": C * h + h, "macs": C * h},
            {"name": "se_fc2", "params": h * C + C, "macs": h * C}]


def block_cost(kind, c, h, w, t=6, se_ratio=None):
    if kind == "basic":
        layers = [_layer("conv3x3_a", conv_cost(c, c, 3, h, w)),
                  _layer("conv3x3_b", conv_cost(c, c, 3, h, w))]
        if se_ratio:
            layers += _se(c, se_ratio)
    elif kind == "bottleneck":
        m = c // 4
        layers = [_layer("reduce1x1", conv_cost(c, m, 1, h, w)),
                  _layer("conv3x3", conv_cost(m, m, 3, h, w)),
                  _layer("expand1x1", conv_cost(m, c, 1, h, w))]
        if se_ratio:
            layers += _se(c, se_ratio)
    elif kind == "inverted":
        e = t * c
        layers = [] if t == 1 else [_layer("expand1x1", conv_cost(c, e, 1, h, w))]   # t = 1: no expansion layer
        layers.append(_layer("depthwise3x3", conv_cost(e, e, 3, h, w, groups=e)))
        if se_ratio:
            layers += _se(e, se_ratio)                                                    # SE gates the depthwise output
        layers.append(_layer("project1x1", conv_cost(e, c, 1, h, w)))
    else:
        raise ValueError(f"unknown block kind {kind!r}")
    return {"params": sum(l["params"] for l in layers), "macs": sum(l["macs"] for l in layers), "layers": layers}


def fold_bn(w, b, gamma, beta, mean, var, eps=1e-5):
    w = np.asarray(w, dtype=float)
    b = np.zeros(w.shape[0]) if b is None else np.asarray(b, dtype=float)
    scale = np.asarray(gamma, dtype=float) / np.sqrt(np.asarray(var, dtype=float) + eps)   # one number per output channel
    w2 = w * scale.reshape(-1, *([1] * (w.ndim - 1)))
    b2 = (b - np.asarray(mean, dtype=float)) * scale + np.asarray(beta, dtype=float)
    return w2, b2


def repvgg_merge(k3, bn3, k1, bn1, bn_id=None):
    k3 = np.asarray(k3, dtype=float)
    c_out, c_in = k3.shape[:2]
    w3, b3 = fold_bn(k3, None, *bn3)
    w1, b1 = fold_bn(np.pad(np.asarray(k1, dtype=float), ((0, 0), (0, 0), (1, 1), (1, 1))), None, *bn1)  # 1x1 -> centre of 3x3
    k, b = w3 + w1, b3 + b1
    if bn_id is not None:
        if c_in != c_out:
            raise ValueError(f"identity branch needs c_in == c_out, got {c_in} -> {c_out}")
        ident = np.zeros((c_out, c_in, 3, 3))
        ident[np.arange(c_out), np.arange(c_in), 1, 1] = 1.0                # output channel i copies input channel i
        wi, bi = fold_bn(ident, None, *bn_id)
        k, b = k + wi, b + bi
    return k, b


def _round_filters(x, divisor=8):
    new = max(divisor, int(x + divisor / 2) // divisor * divisor)   # nearest multiple of 8, at least 8
    if new < 0.9 * x:                                                # never go down by more than 10%
        new += divisor
    return new


def compound_scale(phi, alpha=1.2, beta=1.1, gamma=1.15, base_depth=16, base_width=32, base_res=224):
    d, w, r = alpha ** phi, beta ** phi, gamma ** phi
    return {
        "depth_mult": d,
        "width_mult": w,
        "res_mult": r,
        "flops_mult": d * w ** 2 * r ** 2,          # FLOPs ~ layers x channels^2 x pixels
        "depth": int(math.ceil(base_depth * d)),
        "width": _round_filters(base_width * w),
        "resolution": int(round(base_res * r)),
    }
