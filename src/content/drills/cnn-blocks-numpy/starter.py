import math

import numpy as np

# numpy and the Python standard library only.
# Conv weights follow PyTorch: (C_out, C_in / groups, k_h, k_w). A MAC is one multiply-add.


def conv_cost(c_in, c_out, k, h_out, w_out, groups=1, bias=False):
    # k x k conv, c_in -> c_out channels, output map h_out x w_out
    # each output channel sees only c_in / groups input channels
    # params = k^2 * (c_in / groups) * c_out  (+ c_out if bias)
    # macs   = k^2 * (c_in / groups) * c_out * h_out * w_out  (the bias adds no MACs)
    # c_in or c_out not divisible by groups -> ValueError
    # returns {"params": int, "macs": int}
    raise NotImplementedError


def block_cost(kind, c, h, w, t=6, se_ratio=None):
    # one block at stride 1: c channels in, c channels out, every layer works on an h x w map
    # no conv biases, no BN parameters; build it from conv_cost
    #   "basic":      3x3 c->c, 3x3 c->c
    #   "bottleneck": 1x1 c->c//4, 3x3 c//4->c//4, 1x1 c//4->c
    #   "inverted":   1x1 c->t*c (skip it when t == 1), depthwise 3x3 on t*c, 1x1 t*c->c
    # se_ratio = r (None = no SE): squeeze-and-excitation on a C-channel map, hidden size C // r
    #   two FC layers with biases: C -> C//r and C//r -> C; their MACs are counted once per image, not per pixel
    #   C and position: basic / bottleneck -> the block output (C = c), after the last conv;
    #                   inverted -> the depthwise output (C = t*c), between the depthwise and the projection
    # unknown kind -> ValueError
    # returns {"params": int, "macs": int, "layers": [{"name": str, "params": int, "macs": int}, ...]} in order
    raise NotImplementedError


def fold_bn(w, b, gamma, beta, mean, var, eps=1e-5):
    # conv (weights w, bias b or None) followed by BatchNorm in eval mode -> one conv (w2, b2)
    # BN per output channel o: y = gamma[o] * (z - mean[o]) / sqrt(var[o] + eps) + beta[o]
    # do not change the inputs
    # returns (w2 with the shape of w, b2 with shape (C_out,))
    raise NotImplementedError


def repvgg_merge(k3, bn3, k1, bn1, bn_id=None):
    # RepVGG block, three branches added together (eval mode):
    #   BN3(conv3x3(x, k3, padding 1)) + BN1(conv1x1(x, k1)) + BN_id(x)   (the last one only if bn_id is given)
    # k3: (C_out, C_in, 3, 3), k1: (C_out, C_in, 1, 1); the branch convs have no bias
    # each bn is a tuple (gamma, beta, mean, var, eps)
    # bn_id given while C_in != C_out -> ValueError
    # returns (k, b): one 3x3 kernel (C_out, C_in, 3, 3) and bias (C_out,) that give the same output with padding 1
    raise NotImplementedError


def compound_scale(phi, alpha=1.2, beta=1.1, gamma=1.15, base_depth=16, base_width=32, base_res=224):
    # EfficientNet compound scaling: d = alpha^phi, w = beta^phi, r = gamma^phi
    # flops_mult = d * w^2 * r^2
    # depth = ceil(base_depth * d); resolution = round(base_res * r)
    # width: x = base_width * w; nearest multiple of 8 (halves round up), at least 8;
    #        if that is below 0.9 * x, add 8
    # returns {"depth_mult", "width_mult", "res_mult", "flops_mult": float, "depth", "width", "resolution": int}
    raise NotImplementedError
