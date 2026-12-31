import math
import numpy as np

# Shapes: an image is (H, W) in pixels; patch features are (N, D) in raster order (row by row, left to right).


def smart_resize(h, w, factor=28, min_pixels=56 * 56, max_pixels=28 * 28 * 1280):
    # Qwen2-VL's resize rule. Returns (new_h, new_w), both multiples of `factor`.
    # 1. round each side to the NEAREST multiple of factor (use Python's round)
    # 2. if new_h * new_w > max_pixels: beta = sqrt(h * w / max_pixels),
    #    new side = max(factor, floor(side / beta / factor) * factor)
    # 3. elif new_h * new_w < min_pixels: beta = sqrt(min_pixels / (h * w)),
    #    new side = ceil(side * beta / factor) * factor
    raise NotImplementedError


def count_tokens(h, w, strategy, size=336, p=14, grid=(2, 2), global_view=True,
                 min_pixels=56 * 56, max_pixels=28 * 28 * 1280):
    # tokens the LLM gets for one h × w image (no special marker tokens):
    # "resize":  the image is resized to size × size → (size // p) ** 2
    # "anyres":  grid = (rows, cols) tiles of size × size, plus one global view of size × size
    #            if global_view and there is more than one tile; each pass gives (size // p) ** 2
    #            (the simple count: no padding removal or newline tokens as in Hugging Face's LLaVA-NeXT)
    # "dynamic": smart_resize with factor = 2 * p, then (H / p) * (W / p) patches merged 2 × 2
    # raise ValueError for an unknown strategy
    raise NotImplementedError


def merge_2x2(feats, gh, gw):
    # (gh * gw, D) features in raster order → (gh/2 * gw/2, 4 * D), output also in raster order.
    # Each output row concatenates one 2 × 2 block as [top-left, top-right, bottom-left, bottom-right].
    # raise ValueError if gh or gw is odd or feats does not have gh * gw rows
    raise NotImplementedError


def build_sequence(text_ids, embed_table, images, image_id):
    # text_ids: list of ints with ONE image_id placeholder per image, in order.
    # embed_table: (V, D) text embeddings; images: list of (n_i, D) arrays of projected image features.
    # Replace each placeholder by all rows of its image. Return (emb, is_image):
    # emb (L, D) with L = len(text_ids) - len(images) + sum(n_i), is_image a bool array (L,).
    # raise ValueError if the number of placeholders != len(images) or an image has the wrong D
    raise NotImplementedError


def mrope_positions(n_before, gh, gw, n_after):
    # M-RoPE position ids, shape (3, n_before + gh * gw + n_after), rows = (time, height, width).
    # Text tokens: the same id in all three rows, counting up from 0.
    # The image (a gh × gw grid of merged tokens, raster order) starts at s = n_before:
    #   time = s, height = s + row, width = s + col.
    # The text after the image starts at (largest id used so far) + 1.
    raise NotImplementedError


def kv_bytes(layers, kv_heads, head_dim, n_tokens, bytes_per_el=2):
    # KV cache size in bytes for n_tokens (keys and values, all layers)
    raise NotImplementedError
