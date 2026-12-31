import math
import numpy as np

# Shapes: an image is (H, W) in pixels; patch features are (N, D) in raster order (row by row, left to right).


def smart_resize(h, w, factor=28, min_pixels=56 * 56, max_pixels=28 * 28 * 1280):
    hb = round(h / factor) * factor
    wb = round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb


def count_tokens(h, w, strategy, size=336, p=14, grid=(2, 2), global_view=True,
                 min_pixels=56 * 56, max_pixels=28 * 28 * 1280):
    per_pass = (size // p) ** 2
    if strategy == "resize":
        return per_pass
    if strategy == "anyres":
        tiles = grid[0] * grid[1]
        return (tiles + (1 if global_view and tiles > 1 else 0)) * per_pass
    if strategy == "dynamic":
        hb, wb = smart_resize(h, w, 2 * p, min_pixels, max_pixels)
        return (hb // p) * (wb // p) // 4
    raise ValueError(f"unknown strategy {strategy!r}")


def merge_2x2(feats, gh, gw):
    feats = np.asarray(feats)
    if gh % 2 or gw % 2:
        raise ValueError("gh and gw must be even")
    if feats.ndim != 2 or feats.shape[0] != gh * gw:
        raise ValueError(f"expected {gh * gw} rows, got shape {feats.shape}")
    d = feats.shape[1]
    x = feats.reshape(gh // 2, 2, gw // 2, 2, d)       # (block row, row in block, block col, col in block, D)
    x = x.transpose(0, 2, 1, 3, 4)                      # (block row, block col, 2, 2, D): TL, TR, BL, BR
    return x.reshape((gh // 2) * (gw // 2), 4 * d)


def build_sequence(text_ids, embed_table, images, image_id):
    embed_table = np.asarray(embed_table)
    d = embed_table.shape[1]
    n_ph = sum(1 for t in text_ids if t == image_id)
    if n_ph != len(images):
        raise ValueError(f"{n_ph} placeholders but {len(images)} images")
    rows, mask, k = [], [], 0
    for t in text_ids:
        if t == image_id:
            img = np.asarray(images[k])
            k += 1
            if img.ndim != 2 or img.shape[1] != d:
                raise ValueError(f"image {k - 1} has shape {img.shape}, expected (n, {d})")
            rows.append(img)
            mask += [True] * img.shape[0]
        else:
            rows.append(embed_table[t][None, :])
            mask.append(False)
    return np.concatenate(rows, axis=0), np.array(mask, dtype=bool)


def mrope_positions(n_before, gh, gw, n_after):
    before = np.tile(np.arange(n_before), (3, 1))
    s = n_before
    rr, cc = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    img = np.stack([np.full(gh * gw, s), s + rr.ravel(), s + cc.ravel()])
    nxt = (img.max() + 1) if gh * gw else s
    after = np.tile(nxt + np.arange(n_after), (3, 1))
    return np.concatenate([before, img, after], axis=1).astype(int)


def kv_bytes(layers, kv_heads, head_dim, n_tokens, bytes_per_el=2):
    return 2 * layers * kv_heads * head_dim * bytes_per_el * n_tokens
