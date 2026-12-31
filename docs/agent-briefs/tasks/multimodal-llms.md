Read the brief first and follow it exactly: `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/docs/agent-briefs/concept.md`. Also read `docs/STYLE.md` and `docs/CONTENT_WORKFLOW.md` (especially the "Branches" section). The owner's rule is **quality over speed**: there is no deadline, so take the time you need. Today is 2026-12-31.

## Your task
- **Worktree:** `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/.worktrees/multimodal-llms` (branch `concept/multimodal-llms`).
- **Preview port:** 4370.
- **Build:** run `npx astro check` and then `VAULT_DIR=/nonexistent npx astro build --force`. Do not use `npm run build`; it regenerates the vault index. Do not change `src/data/vault-index.json`.
- **Commit as you go:** after each big piece (page text, visualisations, questions, drill, verification fixes), so little is lost if you are cut off by a usage limit. Do not push; the lead pushes.
- **Page settings:**
  - slug `multimodal-llms`, track `llm`, `order: 57`, page `level: senior` (Senior page: cover the basics quickly, then go deep; see `src/content/concepts/llm/moe.yaml` for a Senior page);
  - title "Multimodal LLMs (vision-language models)";
  - prereqs: `transformer`, `vit-patching`;
  - related: `vit-patching`, `contrastive-clip`, `transformer`, `fine-tuning`, `kv-cache`, `inference-optimization`, `tokenization`, `llm-evaluation`;
  - question id prefix `mm-`; drill slug `vlm-tokens-numpy`.
- **Link to these instead of repeating them** (one-sentence summary plus a relative link; same track `../x/`, other tracks `../../cv/x/`, `../../gen/x/`; confirm every link resolves in `dist/`):
  - `src/i18n/concepts/vit-patching.yaml` (cv): patches → tokens, position embeddings, patch size vs cost, pretraining (CLIP/DINO/MAE), its "High-resolution inputs" section (tiling, NaViT). Your page builds on it; agree with its numbers, and report disagreements; do not edit it.
  - `src/i18n/concepts/contrastive-clip.yaml` (cv): CLIP/SigLIP training and its note that VLMs use CLIP/SigLIP towers.
  - `src/i18n/concepts/transformer.yaml`, `tokenization.yaml`, `kv-cache.yaml`, `fine-tuning.yaml`, `lora.yaml`, `inference-optimization.yaml`, `llm-evaluation.yaml` where relevant.
  - `src/i18n/concepts/dit-flow-matching.yaml` (gen): recaptioning with a VLM. One sentence on VLMs as data tools.
- **Another session writes other pages in parallel on another machine.** Touch only your own files and the shared files listed in the brief.

## Outline (Senior page)
- **Idea in one minute:**
  - A VLM lets an LLM read images (and video and audio).
  - The common recipe: a vision encoder (a ViT, often CLIP/SigLIP) → a projector (MLP or resampler) → image tokens placed in the LLM's input sequence next to text tokens → the LLM generates text.
  - The alternatives: cross-attention into the LLM (Flamingo) and "native"/early-fusion models trained on interleaved tokens from scratch (e.g. Chameleon). The trade-offs in one table.
- **Architecture details (with the math):**
  - **LLaVA** (Liu et al. 2023, "Visual Instruction Tuning"): a CLIP ViT-L/14 + a linear projector (LLaVA-1.5: a 2-layer MLP, 336px). The two-stage training: (1) pretrain the projector only on image–caption pairs; (2) visual instruction tuning with the LLM unfrozen. Check the sizes, data counts and resolutions in the papers.
  - **Token count arithmetic:** 336/14 = 24 → 576 tokens per image for LLaVA-1.5. Show it. Explain why tokens matter: context, prefill compute ∝ tokens, KV cache memory (link kv-cache with a worked number for an assumed model config).
  - **Token compression:** BLIP-2's Q-Former with 32 learned queries (Li et al. 2023); Flamingo's Perceiver Resampler (Alayrac et al. 2022) with gated cross-attention layers into a frozen LM; pixel-shuffle / 2×2 token merging (used in e.g. InternVL / Idefics3; check one source); Qwen2-VL merging adjacent 2×2 tokens with an MLP. Only from the papers.
  - **High resolution and any aspect ratio:**
    - tiling (LLaVA-NeXT "AnyRes": a grid of tiles + a downsized global view; check the counts);
    - native dynamic resolution (Qwen2-VL, Naive Dynamic Resolution, plus M-RoPE for 2D/3D positions; check the paper's description);
    - a worked token count for a 1344×1344 image under tiling vs dynamic resolution, with assumptions stated.
  - **Video:** frames sampled × tokens per frame; temporal compression; the token budget explodes; worked numbers.
  - **Audio,** briefly: Whisper-style encoder + adapter, or discrete audio tokens. Name models only if sure.
  - **Interleaved image-text input** and where image tokens sit (special tokens such as `<image>` placeholders).
- **Training (Senior):**
  - the stages (alignment pretraining → instruction tuning → optionally preference tuning / RLHF for VLMs);
  - what to freeze at each stage and why (the risk of damaging the LLM's text ability: "catastrophic forgetting" of language skills, and mixing text-only data in to keep it; cite a source if you give a ratio);
  - data: captions, synthetic captions from a stronger VLM (ShareGPT4V-style; check the source), OCR / doc / chart data, grounding (boxes as text coordinates);
  - Cambrian-1 (Tong et al. 2024) findings on vision encoders and on "vision-centric" evaluation, if you open it;
  - fine-tuning a VLM for your task: LoRA on the LLM, freezing the vision tower vs unfreezing it, resolution choices; link lora / fine-tuning.
- **Failure modes and evaluation (Senior):**
  - object hallucination: POPE (Li et al. 2023) and how it measures it;
  - the language prior dominating ("blind" answers): MMStar or "Are We on the Right Way" (Chen et al. 2024) on benchmarks answerable without the image. Open the paper;
  - counting and spatial reasoning weakness; OCR at low resolution; small text;
  - benchmarks (MMMU, DocVQA, ChartQA, TextVQA, MathVista, Video-MME): what each measures, one line each, from the paper or official page;
  - link llm-evaluation.
- **Serving (Senior):**
  - prefill dominated by image tokens; the vision encoder is computed once per image;
  - caching image embeddings and prefix caching;
  - batching mixed requests;
  - a worked latency/cost example under assumptions (tokens per image × number of images vs text tokens);
  - link inference-optimization and kv-cache.
- **Lead blocks:**
  - **Build vs buy:** an API VLM vs an open model (e.g. the Qwen2.5-VL / InternVL / Llama 3.2 Vision families; state sizes only from official cards) vs a classic CV pipeline (OCR + detector + rules). When a specialised CV model is still better (latency, cost, accuracy on a narrow task; edge devices).
  - **Designing a document-understanding or visual-QA product:** a resolution / tokens budget, evals on your own data with slices, human review, privacy of images (PII in images: faces, documents).
  - **Cost model:** per-image token cost under assumed prices; reduce it with downscaling and token merging; the accuracy trade-off.
  - **Roadmap trends:** native multimodal models, any-to-any generation (image output); keep it short and only sourced.
- **Traps:** 5–7. For example:
  - "an image is one token";
  - "higher resolution is free";
  - "the VLM looked at the image" (a language prior);
  - "freeze everything and only train the projector for a new domain";
  - "CLIP embeddings know OCR";
  - "video = images" (temporal token budget);
  - "benchmark score = your use case".

## Visualisations (`src/viz/multimodal-llms/`)
Two, with the maths tested in `logic.ts`.

**1. Image → tokens explorer**
- A schematic image (an SVG of a document page or a scene; no external images needed) with controls:
  - encoder input size and patch size (14/16);
  - strategy: single resize / AnyRes tiling (grid options + global view) / dynamic native resolution with 2×2 merging / Q-Former with a fixed 32 or 64 queries;
  - image width and height.
- Draws the tile grid and patch grid over the image and counts the tokens per stage: patches → after merging/projector → into the LLM.
- Shows the effect on the context share for an assumed context window, and a "small text readable?" indicator based on effective pixels per character. The indicator is a rule of thumb, labelled as such.
- `?step=N` steps through the strategies, with live captions.

**2. VLM prefill and KV cost calculator**
- Inputs:
  - the LLM config (layers, KV heads, head dim, dtype; presets only from official configs you open, e.g. a 7B Qwen2-VL or LLaVA-1.5-7B; otherwise a custom config);
  - images per request, tokens per image (from the explorer's strategies), text tokens, output tokens;
  - assumed GPU throughput for prefill (labelled).
- Output:
  - total prompt tokens;
  - KV cache bytes per request (2 × layers × kv_heads × head_dim × bytes × tokens);
  - prefill FLOPs ≈ 2 × params × tokens (state the approximation, ignoring attention's quadratic term or including it, and say which);
  - estimated prefill time under assumptions;
  - the comparison "1 image vs 10 images vs a 1-minute video at N fps".
- Tests:
  - the token counts for LLaVA-1.5 (576), BLIP-2 (32), and a tiling example against hand-computed values;
  - Qwen2-VL-style merging (tokens = (H/14 · W/14)/4 after resize to multiples of 28; check the rule);
  - the KV formula against kv-cache's formula on the same config;
  - FLOPs.

## Drill `vlm-tokens-numpy` (Senior, 25–30 min)
- `patchify(img, p)`: (H, W, C) → (N, p·p·C) in row-major patch order; H and W must be divisible by p (raise otherwise); state the flattening order exactly.
- `merge_2x2(tokens, h, w)`: concatenate each 2×2 neighbourhood of patch tokens into one (Qwen2-VL / pixel-shuffle style); h and w even; state the order.
- `build_sequence(text_ids, image_tokens, image_pos, ...)`: insert image token embeddings at the placeholder position; return the embeddings and a modality mask. Or a simpler `interleave` with exact spec.
- `count_tokens(width, height, strategy, ...)` for "resize", "anyres" (with a given grid and global view) and "dynamic" (resize to multiples of 28, then /4).
- `kv_bytes(layers, kv_heads, head_dim, n_tokens, bytes_per_el)`.
- Hidden tests:
  - hand examples;
  - patchify inverse round trip (provide `unpatchify` in the tests);
  - merge order;
  - the LLaVA 576;
  - dynamic resize rounding;
  - KV formula;
  - errors on bad shapes.

## Crash course
- Add a `multimodal-llms` entry to `src/i18n/crash.yaml` (same format as the existing entries, en + ru).
- Append `"multimodal-llms"` to `ORDER` in `src/pages/[lang]/crash.astro`.
- These are shared files: touch only your entry and that one line.

## Report back
- Report as the brief says.
- Include a full list of every fact or number you are not fully sure about. A separate fact-checker will verify each against primary sources later.
- Paper claims (LLaVA/1.5/NeXT, BLIP-2, Flamingo, Chameleon, Qwen2-VL, InternVL, Idefics3, Cambrian-1, ShareGPT4V, POPE, MMStar, the benchmarks) and model configs must come from papers, official cards, configs or code you actually opened. List each with its URL.
