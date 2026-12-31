// Pure maths for the multimodal-LLM visualisations. No React, no strings: unit-tested in logic.test.ts.
// Sources for the rules (checked against the code, not only the papers):
// - LLaVA-1.5: CLIP ViT-L/14 at 336 px, 24 × 24 = 576 tokens; the original repo pads to a square (image_aspect_ratio pad).
// - AnyRes / InternVL tiling: InternVL's find_closest_aspect_ratio (OpenGVLab model cards), thumbnail when > 1 tile,
//   pixel shuffle 4× (448 px tile → 256 tokens); LLaVA-OneVision writes the count as (a·b + 1)·T.
// - Qwen2-VL: smart_resize in transformers' image_processing_qwen2_vl.py (round to the nearest multiple of 28,
//   Python round = half to even; shrink with floor above max_pixels, grow with ceil below min_pixels), then 2 × 2 merge.
// - BLIP-2: 32 learned queries; image at 224 px with a ViT-L/14 or ViT-g/14 (16 × 16 = 256 patches).

import { kvBytesPerToken } from "../kv-cache/logic";

// ---------------- helpers ----------------

/** Python's round(): halves go to the even neighbour (round(2.5) = 2, round(3.5) = 4). */
export function pyRound(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  if (d === 0.5) return f % 2 === 0 ? f : f + 1;
  return d < 0.5 ? f : f + 1;
}

/** Qwen2-VL's smart_resize: both sides multiples of `factor`, area within [minPixels, maxPixels], aspect ratio kept. */
export function smartResize(h: number, w: number, factor = 28, minPixels = 56 * 56, maxPixels = 28 * 28 * 1280) {
  if (h <= 0 || w <= 0) throw new Error("image sides must be positive");
  if (Math.max(h, w) / Math.min(h, w) > 200) throw new Error("aspect ratio must be below 200");
  let hb = pyRound(h / factor) * factor;
  let wb = pyRound(w / factor) * factor;
  if (hb * wb > maxPixels) {
    const beta = Math.sqrt((h * w) / maxPixels);
    hb = Math.max(factor, Math.floor(h / beta / factor) * factor);
    wb = Math.max(factor, Math.floor(w / beta / factor) * factor);
  } else if (hb * wb < minPixels) {
    const beta = Math.sqrt(minPixels / (h * w));
    hb = Math.ceil((h * beta) / factor) * factor;
    wb = Math.ceil((w * beta) / factor) * factor;
  }
  return { h: hb, w: wb };
}

/** Qwen2-VL token count after the resize: (H/14 · W/14) / 4. `markers` = <|vision_start|> + <|vision_end|>. */
export function qwenTokens(h: number, w: number, patch = 14, merge = 2) {
  if (h % (patch * merge) || w % (patch * merge)) throw new Error("sides must be multiples of patch × merge");
  const patches = (h / patch) * (w / patch);
  return { patches, tokens: patches / (merge * merge), markers: 2 };
}

/**
 * InternVL's tile-grid choice: among grids (cols, rows) with minTiles ≤ cols·rows ≤ maxTiles, take the one whose
 * aspect ratio cols/rows is closest to width/height. On a tie, the later (larger) grid wins if the image area is more
 * than half of the grid's area in pixels. Grids are visited by tile count, then cols, then rows.
 */
export function closestGrid(width: number, height: number, maxTiles = 12, tile = 448, minTiles = 1): [number, number] {
  const ratios: [number, number][] = [];
  for (let i = 1; i <= maxTiles; i++)
    for (let j = 1; j <= maxTiles; j++) if (i * j >= minTiles && i * j <= maxTiles) ratios.push([i, j]);
  ratios.sort((a, b) => a[0] * a[1] - b[0] * b[1] || a[0] - b[0] || a[1] - b[1]);
  const aspect = width / height;
  const area = width * height;
  let best: [number, number] = [1, 1];
  let bestDiff = Infinity;
  for (const r of ratios) {
    const diff = Math.abs(aspect - r[0] / r[1]);
    if (diff < bestDiff) { bestDiff = diff; best = r; }
    else if (diff === bestDiff && area > 0.5 * tile * tile * r[0] * r[1]) best = r;
  }
  return best;
}

/**
 * LLaVA-NeXT's real token count in Hugging Face (LlavaNextProcessor._get_number_of_features): the base (global) view
 * gives (tile/patch)² tokens; the cols × rows tile grid is unpadded back to the image's aspect ratio (the padded patch
 * rows or columns are dropped, int() truncation as in the HF code) and one newline token is added per remaining row of
 * patches. Checked against the real processor (llava-v1.6-mistral-7b-hf): 1344² → 2,928; A4 1240 × 1754 → 2,256.
 */
export function llavaNextTokens(width: number, height: number, cols: number, rows: number, tile = 336, patch = 14) {
  const g = Math.floor(tile / patch);
  let curH = g * rows, curW = g * cols;
  if (width / height > curW / curH) {
    const newH = Math.floor(Number((height * (curW / width)).toFixed(7)));
    curH -= 2 * Math.floor((curH - newH) / 2);
  } else {
    const newW = Math.floor(Number((width * (curH / height)).toFixed(7)));
    curW -= 2 * Math.floor((curW - newW) / 2);
  }
  const unpadded = curH * curW, newline = curH, base = g * g;
  return { unpadded, newline, base, total: unpadded + newline + base };
}

// ---------------- the explorer: image → tokens ----------------

export type Strategy = "resize" | "tiling" | "dynamic" | "qformer";
export type Grid = "auto" | `${number}x${number}`;

export interface TokenCfg {
  width: number; // original image, pixels
  height: number;
  strategy: Strategy;
  patch: number; // ViT patch size (14 or 16)
  size: number; // encoder input side for "resize" (224, 336, 448)
  tile: number; // tile side for "tiling" (336 or 448)
  grid: Grid; // "auto" = InternVL rule with maxTiles, or "2x2" = cols × rows
  maxTiles: number;
  global: boolean; // add a downscaled whole-image view (only when there is more than one tile)
  merge: 1 | 4; // tokens merged per LLM token in "tiling" (4 = pixel shuffle / 2 × 2 merge)
  maxTokens: number; // "dynamic": max_pixels = maxTokens × 28²
  minTokens: number; // "dynamic": min_pixels = minTokens × 28²
  queries: number; // "qformer": learned queries (32 in BLIP-2, 64 in Flamingo's resampler)
}

export interface TokenResult {
  passes: number; // encoder forward passes per image
  passW: number; // pixel size of one pass (a tile, the resized image…)
  passH: number;
  patchesPerPass: number;
  patches: number; // all patches through the ViT
  visual: number; // visual tokens after merging / the resampler
  markers: number; // special tokens around the image (Qwen2-VL: 2)
  llm: number; // visual + markers
  cols: number; // tile grid (1 × 1 if not tiling)
  rows: number;
  globalView: boolean;
  seenW: number; // the resolution at which the image content reaches the encoder
  seenH: number;
  scale: number; // seenH / original height: how much a letter shrinks
  padded: boolean; // the content was padded (to a square, or inside a fixed tile grid)
}

export function parseGrid(g: Grid): [number, number] | null {
  if (g === "auto") return null;
  const [c, r] = g.split("x").map(Number);
  return [c, r];
}

export function countTokens(c: TokenCfg): TokenResult {
  const { width: W, height: H, patch: p } = c;
  if (W <= 0 || H <= 0) throw new Error("image sides must be positive");
  if (c.strategy === "resize" || c.strategy === "qformer") {
    // pad to a square of side max(W, H), then resize to size × size (LLaVA-1.5's "pad" mode; BLIP-2 at 224)
    const S = c.strategy === "qformer" ? 224 : c.size;
    const g = Math.floor(S / p);
    const patches = g * g;
    const scale = S / Math.max(W, H);
    const visual = c.strategy === "qformer" ? c.queries : patches;
    return {
      passes: 1, passW: S, passH: S, patchesPerPass: patches, patches, visual, markers: 0, llm: visual,
      cols: 1, rows: 1, globalView: false, seenW: W * scale, seenH: H * scale, scale, padded: W !== H,
    };
  }
  if (c.strategy === "tiling") {
    // "auto" = InternVL: pick the grid by aspect ratio and stretch the image to it.
    // A fixed grid = LLaVA-NeXT style: resize keeping the aspect ratio, pad the rest of the grid.
    const fixed = parseGrid(c.grid);
    const [cols, rows] = fixed ?? closestGrid(W, H, c.maxTiles, c.tile);
    const tiles = cols * rows;
    const fit = Math.min((cols * c.tile) / W, (rows * c.tile) / H);
    const scale = fixed ? fit : (rows * c.tile) / H;
    const globalView = c.global && tiles > 1;
    const g = Math.floor(c.tile / p);
    const patchesPerPass = g * g;
    const perPass = c.merge === 4 ? Math.floor(g / 2) * Math.floor(g / 2) : patchesPerPass;
    const passes = tiles + (globalView ? 1 : 0);
    return {
      passes, passW: c.tile, passH: c.tile, patchesPerPass, patches: passes * patchesPerPass, visual: passes * perPass,
      markers: 0, llm: passes * perPass, cols, rows, globalView,
      seenW: fixed ? W * fit : cols * c.tile, seenH: fixed ? H * fit : rows * c.tile, scale,
      padded: !!fixed && Math.abs(W / H - cols / rows) > 1e-9,
    };
  }
  // dynamic native resolution, Qwen2-VL style: factor = 2 × patch
  const f = 2 * p;
  const r = smartResize(H, W, f, c.minTokens * f * f, c.maxTokens * f * f);
  const patches = (r.h / p) * (r.w / p);
  const visual = patches / 4;
  return {
    passes: 1, passW: r.w, passH: r.h, patchesPerPass: patches, patches, visual, markers: 2, llm: visual + 2,
    cols: 1, rows: 1, globalView: false, seenW: r.w, seenH: r.h, scale: r.h / H, padded: false,
  };
}

/**
 * "Can the model read small text?" — OUR OWN rule of thumb, not a measured result: compare the letter height after
 * resizing with the ViT patch. At least one patch high: probably readable; half a patch to one patch: borderline;
 * below half a patch: probably lost.
 */
export function readability(letterPx: number, scale: number, patch: number) {
  const px = letterPx * scale;
  const status = px >= patch ? "ok" : px >= patch / 2 ? "risky" : "lost";
  return { px, status } as const;
}

// ---------------- the calculator: prefill and KV cost ----------------

export interface LlmShape {
  layers: number;
  kvHeads: number;
  headDim: number;
  hidden: number; // query heads × head dim (the width attention works in)
  params: number; // LLM parameters
}
export interface VitShape {
  params: number;
  layers: number;
  width: number;
}

/** KV cache per token: the kv-cache page's formula, 2 (K and V) × layers × KV heads × head dim × bytes per number. */
export { kvBytesPerToken };

/** Approximate forward FLOPs of the LLM over n tokens: 2 × params × n (linear layers; the input embedding counted too). */
export const llmLinearFlops = (m: LlmShape, n: number) => 2 * m.params * n;

/** Extra FLOPs of causal attention scores and the weighted sum (the "quadratic part"): 2 × layers × n² × hidden. */
export const llmAttnFlops = (m: LlmShape, n: number) => 2 * m.layers * n * n * m.hidden;

/** ViT FLOPs for one encoder pass over n patches: 2 × params × n (linear) + 4 × layers × n² × width (full attention). */
export function vitFlops(v: VitShape, n: number) {
  const linear = 2 * v.params * n;
  const attn = 4 * v.layers * n * n * v.width;
  return { linear, attn, total: linear + attn };
}

export interface VisualInput {
  tokens: number; // tokens into the LLM per item (image or frame group), markers included
  passes: number; // encoder passes per item
  patchesPerPass: number;
}

export interface RequestCfg {
  llm: LlmShape;
  vit: VitShape;
  items: number; // images (or frame groups for video)
  visual: VisualInput;
  textTokens: number;
  outputTokens: number;
  kvBytes: number; // bytes per number in the cache (2 = bf16/fp16, 1 = fp8)
  tflops: number; // ASSUMED effective GPU throughput for prefill, TFLOP/s
}

export function requestCost(r: RequestCfg) {
  const imageTokens = r.items * r.visual.tokens;
  const prompt = imageTokens + r.textTokens;
  const total = prompt + r.outputTokens;
  const perToken = kvBytesPerToken(r.llm, r.kvBytes);
  const kv = perToken * total;
  const linear = llmLinearFlops(r.llm, prompt);
  const attn = llmAttnFlops(r.llm, prompt);
  const v = vitFlops(r.vit, r.visual.patchesPerPass);
  const vit = r.items * r.visual.passes * v.total;
  const flops = linear + attn + vit;
  return { imageTokens, prompt, total, perToken, kv, linear, attn, vit, flops, seconds: flops / (r.tflops * 1e12) };
}

/** Video: frames sampled at `fps` for `seconds`, grouped `temporal` frames per group (Qwen2-VL: 2), tokens per group. */
export function videoItems(seconds: number, fps: number, temporal: number) {
  const frames = Math.round(seconds * fps);
  return { frames, groups: Math.ceil(frames / temporal) };
}

// ---------------- presets (official configs and papers; see the page's sources) ----------------

export interface ModelPreset {
  id: string;
  llm: LlmShape;
  vit: VitShape;
  context: number;
}

export const PRESETS: ModelPreset[] = [
  {
    // LLaVA-1.5-7B: Vicuna-7B v1.5 config.json (32 layers, 32 heads, 32 KV heads, hidden 4096, head dim 128,
    // max_position_embeddings 4096); LLM 6.74B and vision encoder 303.5M from the LLaVA-NeXT model card;
    // CLIP ViT-L/14-336: 24 layers, width 1024 (llava-hf config.json).
    id: "llava",
    llm: { layers: 32, kvHeads: 32, headDim: 128, hidden: 4096, params: 6.74e9 },
    vit: { params: 303.5e6, layers: 24, width: 1024 },
    context: 4096,
  },
  {
    // Qwen2-VL-7B-Instruct config.json: 28 layers, 28 heads, 4 KV heads, hidden 3584 (head dim 128),
    // max_position_embeddings 32768; vision depth 32, embed_dim 1280. LLM 7.6B and ViT 675M from the paper's Table 1.
    id: "qwen",
    llm: { layers: 28, kvHeads: 4, headDim: 128, hidden: 3584, params: 7.6e9 },
    vit: { params: 675e6, layers: 32, width: 1280 },
    context: 32768,
  },
];

/** Token strategies offered in the calculator, for one 1344 × 1344 photo, computed with countTokens. */
export const PHOTO = { width: 1344, height: 1344 };
export const BASE_CFG: TokenCfg = {
  width: PHOTO.width, height: PHOTO.height, strategy: "resize", patch: 14, size: 336, tile: 336, grid: "2x2",
  maxTiles: 12, global: true, merge: 1, maxTokens: 16384, minTokens: 4, queries: 32,
};
export const CALC_STRATEGIES: { id: string; cfg: Partial<TokenCfg> }[] = [
  { id: "resize", cfg: { strategy: "resize", size: 336 } },
  { id: "anyres", cfg: { strategy: "tiling", tile: 336, grid: "2x2", global: true, merge: 1 } },
  { id: "internvl", cfg: { strategy: "tiling", tile: 448, grid: "auto", maxTiles: 12, global: true, merge: 4 } },
  { id: "dynamic", cfg: { strategy: "dynamic", maxTokens: 16384 } },
  { id: "capped", cfg: { strategy: "dynamic", maxTokens: 1280 } },
  { id: "qformer", cfg: { strategy: "qformer", queries: 32 } },
];
export function calcVisual(id: string): VisualInput {
  const s = CALC_STRATEGIES.find((x) => x.id === id) ?? CALC_STRATEGIES[0];
  const r = countTokens({ ...BASE_CFG, ...s.cfg });
  return { tokens: r.llm, passes: r.passes, patchesPerPass: r.patchesPerPass };
}

/** Video styles: tokens per frame group and patches per encoder pass. */
export const VIDEO_STYLES = [
  // one 336-px image per frame, as LLaVA-1.5 would do it
  { id: "frames", temporal: 1, tokens: 576, patchesPerPass: 576 },
  // LLaVA-OneVision: SigLIP at 384 px (729 patches), pooled 2 × 2 to 196 tokens per frame
  { id: "pooled", temporal: 1, tokens: 196, patchesPerPass: 729 },
  // Qwen2-VL: 2 frames per 3D patch, each frame assumed resized to 448 × 448: 32 × 32 patches → 256 tokens
  { id: "qwen", temporal: 2, tokens: 256, patchesPerPass: 1024 },
] as const;
