Read the brief first and follow it exactly: `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/docs/agent-briefs/concept.md`. Also read `docs/STYLE.md` and `docs/CONTENT_WORKFLOW.md` (especially the "Branches" section). The owner's rule is **quality over speed**: there is no deadline, so take the time you need. Today is 2026-12-31.

## Your task
- **Worktree:** `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/.worktrees/video-generation` (branch `concept/video-generation`).
- **Preview port:** 4371.
- **Build:** run `npx astro check` and then `VAULT_DIR=/nonexistent npx astro build --force`. Do not use `npm run build`; it regenerates the vault index. Do not change `src/data/vault-index.json`.
- **Commit as you go:** after each big piece (page text, visualisations, questions, drill, verification fixes), so little is lost if you are cut off by a usage limit. Do not push; the lead pushes.
- **Page settings:**
  - slug `video-generation`, track `gen`, `order: 25`, page `level: senior` (Senior page; see `src/content/concepts/llm/moe.yaml`);
  - title "Video generation";
  - prereqs: `dit-flow-matching`;
  - related: `dit-flow-matching`, `diffusion`, `gen-fine-tuning`, `self-attention`, `inference-optimization`, `distributed-training`, and `multimodal-llms` only if `src/content/concepts/llm/multimodal-llms.yaml` exists in your worktree;
  - question id prefix `vgen-`; drill slug `video-tokens-numpy`.
- **The basics already exist. Do not repeat them; build on them and link them.** One-sentence summary plus a relative link; same track `../x/`, other tracks `../../llm/x/`; confirm links resolve in `dist/`.
  - `src/i18n/concepts/dit-flow-matching.yaml`, its `video.body` section, already covers:
    - the 3D causal VAE (4× time, 8×8 space);
    - spacetime patches and 3D RoPE;
    - the HunyuanVideo token-count example (118,800 tokens), and full vs factorised attention with arithmetic;
    - T2V/I2V conditioning;
    - the open-model table (CogVideoX, HunyuanVideo, Wan 2.1, LTX-Video).
    Also its "What an image or a second of video costs" section, few-step distillation, and the data/eval/build-or-buy section. **Read all of it first.** Your numbers must agree with it; report any disagreement, and do not edit that page.
  - `src/i18n/concepts/gen-fine-tuning.yaml`: its "Video models" section (fine-tuning video, cost levers).
  - `src/i18n/concepts/diffusion.yaml`: CFG, samplers, fast sampling.
  - `src/i18n/concepts/self-attention.yaml` / `inference-optimization.yaml` (FlashAttention) and `distributed-training.yaml` (sequence/context parallelism), where relevant.
- **Another session writes other pages in parallel on another machine.** Touch only your own files and the shared files listed in the brief.

## Outline (Senior page; depth beyond the dit-flow-matching section)
- **Idea in one minute:**
  - Video = images + time.
  - The hard parts are consistency over time (identity, physics, no flicker), cost (tokens explode, see the link), length, control, and data.
  - The map of the page.
- **Video latents in more depth:**
  - why a causal 3D VAE (the first frame alone, so images and videos share one VAE);
  - temporal compression vs flicker and detail;
  - the LTX-Video extreme (a link, already covered);
  - the decoder's cost and tiling the VAE decode for memory;
  - check one report you open (e.g. Wan or HunyuanVideo) for the VAE's tiling or chunking.
- **Consistency over time:**
  - what breaks: flicker, identity drift, morphing, physics violations;
  - why full spatio-temporal attention helps (the link already states the reports' findings; do not repeat);
  - temporal attention in older U-Net video models (Video LDM, Blattmann et al. 2023; AnimateDiff motion modules, Guo et al. 2023), one paragraph each from the papers;
  - frame interpolation and super-resolution cascades (Imagen Video, Ho et al. 2022), from the paper.
- **Long videos:**
  - fixed-length clip generation vs extension;
  - autoregressive / chunked generation with context frames;
  - error accumulation;
  - Diffusion Forcing (Chen et al. 2024: per-token independent noise levels) and causal / streaming video models that distil a bidirectional model into an autoregressive one (CausVid, Yin et al. 2024/2025; Self-Forcing, Huang et al. 2025). Only what the papers say; give the setting for any numbers.
  - memory: KV caching of past frames in causal video DiTs.
- **Control:**
  - image-to-video and first/last-frame conditioning;
  - camera control (e.g. CameraCtrl, He et al. 2024, Plücker embeddings), if you open it;
  - motion or trajectory control;
  - video editing / video-to-video;
  - ControlNet-style depth/pose for video (link gen-fine-tuning).
  - Keep each to a few sentences, sourced.
- **Audio,** briefly: joint audio-video generation exists in commercial systems; name one (e.g. Veo 3) only if an official page you open says it generates audio. Open research only if sure.
- **Data (Senior):**
  - a pipeline: shot / scene-cut detection, filtering by motion (optical-flow scores), aesthetics, OCR or watermarks, dedup, captioning with a VLM including camera motion (the link already mentions recaptioning; add the video-specific parts);
  - resolution and duration buckets;
  - image + video joint training;
  - progressive training (low-res short clips → high-res long), from a report you open (Wan, HunyuanVideo, Movie Gen, or Open-Sora). State the stages exactly as the report gives them.
- **Evaluation:**
  - FVD (Unterthiner et al. 2018), what it measures, and its known problems (e.g. content bias: "On the Content Bias in Fréchet Video Distance", Ge et al. 2024, if you open it);
  - VBench (Huang et al. 2024) dimensions;
  - human preference / arena-style evals;
  - why per-frame image metrics miss temporal problems.
- **Inference cost and speed-ups (Senior):**
  - a worked cost for a 5 s 720p clip: steps × tokens × FLOPs per token, under stated assumptions; or reuse the link's numbers and extend them;
  - step distillation for video (link dit-flow-matching few-step);
  - CFG cost (2×) and guidance distillation;
  - sparse or local attention (e.g. Sliding Tile Attention, Zhang et al. 2025; sparse VideoGen) and feature caching across steps (e.g. TeaCache, Liu et al. 2024), from the papers, with their claimed speed-ups and settings;
  - sequence/context parallelism across GPUs for long token sequences (link distributed-training; xDiT/USP if sure);
  - VAE decode as a bottleneck.
- **Lead blocks:**
  - **Build vs buy:** API video models vs open weights (Wan, HunyuanVideo, LTX-Video; sizes from the link's table) vs fine-tuning an open model (link gen-fine-tuning); cost per second of output under assumptions.
  - **Training-cost planning:** order of magnitude only with a source. E.g. Movie Gen's report (30B model, cluster size) or Open-Sora's reported cost; state exactly what the source says.
  - **Safety and provenance:** deepfakes, consent, C2PA / watermarking (SynthID for video, if an official page says so), NSFW filtering; regulation only in general terms.
  - **World models** in two sentences, from a source you open (e.g. Genie 2/3 official posts or a paper), as a direction, not hype.
- **Traps:** 5–7. For example:
  - "video = run the image model per frame";
  - "FVD alone proves quality";
  - "more frames just cost linearly" (attention is quadratic in tokens; link);
  - "autoregressive extension is free" (drift);
  - "factorised attention is always enough";
  - "per-frame CLIP score catches temporal bugs".

## Visualisations (`src/viz/video-generation/`)
Two, with the maths tested in `logic.ts`. Do not duplicate any calculator the dit-flow-matching page already has. Check its viz in `src/viz/dit-flow-matching/` first and build something different.

**1. Temporal consistency lab**
- A toy "video" of a moving shape (e.g. a disk moving across a small grid, 16–32 frames, SVG/canvas).
- Compares generating frames independently (each frame gets its own random perturbation of position or shape, giving flicker or jitter) vs with temporal coupling (shared noise or temporal smoothing across frames, a stand-in for temporal attention).
- Shows a per-frame image metric (unchanged by flicker) and a temporal metric (e.g. frame-to-frame difference or a "warp error" against the true motion) that catches it.
- Clearly a toy illustration of why temporal metrics and temporal modelling matter, not a diffusion model.
- `?step=N` steps through: independent frames, coupled frames, per-frame metric blind spot, temporal metric.

**2. Long-video and cost planner**
- Inputs: resolution, fps, seconds, VAE compression (presets matching the link's table: 4×8×8 and LTX's 8×32×32), patch size, chunk length for autoregressive generation with context frames, denoising steps, CFG on/off, model size (assumed FLOPs per token ≈ 2 × params), GPU throughput (assumed).
- Output:
  - tokens per clip;
  - attention cost full vs chunked (quadratic within a window), with a chart of cost vs seconds for one-shot vs chunked;
  - estimated GPU-seconds per output second;
  - a drift note for chunked generation (qualitative, linked to Diffusion Forcing / Self-Forcing; no invented curve).
- Tests:
  - token counts reproduce the dit-flow-matching numbers (118,800 for HunyuanVideo 720p × 129 frames; LTX 6,144 for 121 frames at 768×512);
  - causal VAE frame count (1 + (F − 1)/4);
  - quadratic vs chunked cost ratios against hand values;
  - FLOPs formula.

## Drill `video-tokens-numpy` (Senior, 25–30 min)
- `latent_frames(F, t_comp)`: causal VAE: 1 + (F − 1)/t_comp; raise if not integral.
- `spacetime_patchify(latent, pt, ph, pw)`: (T, H, W, C) → (N, pt·ph·pw·C) in (t, h, w) order; state the flattening order exactly.
- `attention_pairs(T, H, W, mode)`: the number of score entries for "full", "factorised" (spatial + temporal) and "window" (temporal window w); match the dit-flow-matching arithmetic.
- `temporal_flicker(frames)`: mean absolute frame-to-frame difference; and `warp_error(frames, flow)`, or a simpler version with integer shifts. State it exactly.
- `chunk_schedule(total_latent_frames, chunk, context)`: the list of (start, end) for autoregressive generation with overlap; edge cases stated.
- Hidden tests:
  - hand examples;
  - the HunyuanVideo numbers (33 latent frames, 118,800 tokens);
  - the patchify inverse;
  - factorised vs full ratio ≈ 33× on the link's example;
  - flicker = 0 for a static video;
  - chunk edge cases.

## Crash course
- Add a `video-generation` entry to `src/i18n/crash.yaml` (same format as the existing entries, en + ru).
- Append `"video-generation"` to `ORDER` in `src/pages/[lang]/crash.astro`.
- These are shared files: touch only your entry and that one line.

## Report back
- Report as the brief says.
- Include a full list of every fact or number you are not fully sure about. A separate fact-checker will verify each against primary sources later.
- Paper and report claims (Video LDM, AnimateDiff, Imagen Video, Diffusion Forcing, CausVid, Self-Forcing, CameraCtrl, FVD, the FVD content bias, VBench, Sliding Tile Attention, TeaCache, Movie Gen, Open-Sora, Wan, HunyuanVideo) and product facts (Veo, SynthID, Genie) must come from papers, reports or official pages you actually opened. List each with its URL.
