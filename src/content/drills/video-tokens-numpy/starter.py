import numpy as np

# Shapes: a video latent is (T, H, W, C): latent frames, height, width, channels.
# Pixel videos for the metrics are (T, H, W) or (T, H, W, C) float arrays.


def latent_frames(F, t_comp=4):
    # Causal video VAE: the first frame alone, then every t_comp frames → one latent frame.
    # Return 1 + (F - 1) / t_comp. Raise ValueError if F < 1 or (F - 1) is not divisible by t_comp.
    raise NotImplementedError


def spacetime_patchify(latent, pt, ph, pw):
    # (T, H, W, C) → (N, pt * ph * pw * C), N = (T/pt) * (H/ph) * (W/pw).
    # Tokens in (t, h, w) raster order: time outermost, then rows, then columns.
    # Inside a token, features are flattened in (pt, ph, pw, C) order.
    # Raise ValueError if T, H or W is not divisible by its patch size.
    raise NotImplementedError


def attention_pairs(T, H, W, mode, w=1):
    # Number of (query, key) token pairs for a T × H × W grid of tokens.
    # "full":       every token attends to every token.
    # "factorised": spatial attention inside each frame, then temporal attention at each position.
    # "window":     each token attends to all tokens of the frames t' with |t - t'| <= w.
    # Raise ValueError for an unknown mode.
    raise NotImplementedError


def temporal_flicker(frames):
    # Mean absolute change between neighbouring frames: average over pixels, then over the T - 1 pairs.
    # Raise ValueError if there are fewer than 2 frames.
    raise NotImplementedError


def warp_error(frames, flow):
    # flow: (T - 1, 2) integer shifts (dy, dx): content at (y, x) in frame t moves to (y + dy, x + dx) in frame t + 1.
    # For each pair, shift frame t by its flow and compare with frame t + 1 on the region where both exist
    # (mean absolute difference); return the mean over pairs.
    # Raise ValueError if flow has the wrong shape or a shift leaves no overlap.
    raise NotImplementedError


def chunk_schedule(total, chunk, context):
    # Autoregressive generation in chunks of `chunk` new latent frames; each chunk also sees up to
    # `context` earlier frames. Return a list of (start, end) windows: the frames the model attends to
    # while it generates frames [end - new, end). The last chunk may be shorter.
    # Raise ValueError if total < 0, chunk < 1 or context < 0.
    raise NotImplementedError
