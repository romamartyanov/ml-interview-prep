import numpy as np

# Shapes: a video latent is (T, H, W, C): latent frames, height, width, channels.
# Pixel videos for the metrics are (T, H, W) or (T, H, W, C) float arrays.


def latent_frames(F, t_comp=4):
    if F < 1 or (F - 1) % t_comp != 0:
        raise ValueError(f"{F} frames do not fit a causal VAE with {t_comp}x time compression (need 1 + {t_comp}k)")
    return 1 + (F - 1) // t_comp


def spacetime_patchify(latent, pt, ph, pw):
    T, H, W, C = latent.shape
    if T % pt or H % ph or W % pw:
        raise ValueError(f"latent {latent.shape} does not divide into {pt} x {ph} x {pw} patches")
    x = latent.reshape(T // pt, pt, H // ph, ph, W // pw, pw, C)
    x = x.transpose(0, 2, 4, 1, 3, 5, 6)          # (nt, nh, nw, pt, ph, pw, C)
    return x.reshape(-1, pt * ph * pw * C)


def attention_pairs(T, H, W, mode, w=1):
    S = H * W
    if mode == "full":
        return (T * S) ** 2
    if mode == "factorised":
        return T * S * S + S * T * T
    if mode == "window":
        seen = sum(min(T - 1, t + w) - max(0, t - w) + 1 for t in range(T))
        return S * S * seen
    raise ValueError(f"unknown mode {mode!r}")


def temporal_flicker(frames):
    frames = np.asarray(frames, dtype=float)
    if frames.shape[0] < 2:
        raise ValueError("need at least 2 frames")
    d = np.abs(np.diff(frames, axis=0))
    return float(d.reshape(d.shape[0], -1).mean(axis=1).mean())


def warp_error(frames, flow):
    frames = np.asarray(frames, dtype=float)
    flow = np.asarray(flow)
    T, H, W = frames.shape[:3]
    if flow.shape != (T - 1, 2):
        raise ValueError(f"flow shape {flow.shape}, expected {(T - 1, 2)}")
    errs = []
    for t, (dy, dx) in enumerate(flow.astype(int)):
        if abs(dy) >= H or abs(dx) >= W:
            raise ValueError(f"shift {(dy, dx)} leaves no overlap")
        # target rows/cols in frame t + 1, and where they came from in frame t
        ys, xs = slice(max(0, dy), H + min(0, dy)), slice(max(0, dx), W + min(0, dx))
        ys0, xs0 = slice(max(0, -dy), H - max(0, dy)), slice(max(0, -dx), W - max(0, dx))
        errs.append(np.abs(frames[t + 1][ys, xs] - frames[t][ys0, xs0]).mean())
    return float(np.mean(errs))


def chunk_schedule(total, chunk, context):
    if total < 0 or chunk < 1 or context < 0:
        raise ValueError("need total >= 0, chunk >= 1, context >= 0")
    return [(max(0, g - context), min(total, g + chunk)) for g in range(0, total, chunk)]
