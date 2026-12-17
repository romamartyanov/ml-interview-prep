# How new topics are added

This is the required process for every new topic (concept page, system-design case, or a large rewrite). A topic is **not done** until step 4 (the independent fact-check) has passed and its fixes are merged.

## 1. Plan
- Pick the slug, track, order, title, related topics, question id prefix and drill slug.
- Write a short topic outline for Mid → Senior → Lead, the visualisation ideas and the drill spec.
- Ask the owner only when a choice is really theirs (for example, which topics come next).

## 2. Write (one agent per topic, in parallel)
- One git worktree and branch per topic:
  ```sh
  git worktree add .worktrees/<slug> -b concept/<slug>
  ln -s ../../node_modules .worktrees/<slug>/node_modules
  ```
  (`.worktrees/` is gitignored; `node_modules` is excluded in `.git/info/exclude`.)
- Start an Opus agent with `docs/agent-briefs/concept.md` plus the task block from step 1 and its own preview port.
- The writing agent follows `docs/STYLE.md` (plain language, both languages), adds visualisations with tested `logic.ts`, a numpy drill and 12–16 questions, checks screenshots, commits on its branch, and reports the facts it is unsure about.

## 3. Review and merge (lead)
- Check the agent's "unsure" list and the key numbers yourself. Look at 2–3 screenshots.
- Run the drill under Pyodide as well as with `scripts/check_drill.py`.
- Merge with `git merge --no-ff concept/<slug>`. Registry conflicts (`VIZ` in `src/content.config.ts`, the VIZ REGISTRY in `src/components/ConceptBody.astro`) are additive: keep both sides.
- Run `npm test`, `npm run i18n`, `npx astro check` and `npm run build`. Remove the worktree. **Do not push yet:** every push to `main` publishes the public site, so new topics are pushed only after step 4.

## 4. Independent fact-check (required)
- A **separate** agent that did not write the content checks every new topic. Start it after the topics are merged, in its own worktree on `review/factcheck-<date>`, with `docs/agent-briefs/factcheck.md` and the list of slugs.
- It verifies facts against primary sources (papers, official docs), recomputes all numbers, runs the chart maths, checks the drills, and checks that the Russian matches the English. It fixes errors in both languages and reports a table of issues with sources.
- The lead reviews the table, merges, runs all checks and pushes (this publishes the site). Then tell the owner what was wrong and what was confirmed.

## 5. Tell the owner
- Give links to the new pages, a short summary, and the fact-check result (errors found and fixed, claims left as "roughly").

## Batch history
| Date | Topics | Fact-check |
|---|---|---|
| 2026-12-10 | self-attention, kv-cache, backprop, iou-nms, rag-assistant case | done: 2 errors + 8 imprecisions fixed |
| 2026-12-10/11 | normalization, decoding, lora, convolution, vit-patching | done: 3 errors + 24 imprecisions fixed |

## Resume here

**Batch 3 (started 2026-12-15), the owner's failed-screening topics.** Owner's choices: 7 focused pages; then a "screening crash course" page (2-minute answer + 5 likely screening questions per topic, linking to the full pages); cover both "how it works" and "how it was made faster/cheaper".

| slug | track/order | q prefix | drill | port | status |
|---|---|---|---|---|---|
| transformer | llm/15 | tf- | transformer-block-numpy | 4331 | merged locally, awaiting fact-check |
| quantization | llm/50 | qz- | quantize-numpy | 4332 | merged locally (84be013), awaiting fact-check |
| inference-optimization | llm/60 | inf- | paged-kv-numpy | 4333 | merged locally, awaiting fact-check |
| fine-tuning | llm/45 | ft- | dpo-loss-numpy | 4334 | merged locally, awaiting fact-check |
| diffusion | gen/10 | dif- | ddpm-numpy | 4335 | merged locally, awaiting fact-check |
| dit-flow-matching | gen/20 | fm- | flow-matching-numpy | 4336 | merged locally, awaiting fact-check |
| gen-fine-tuning | gen/30 | gft- | gen-ft-step-numpy | 4337 | merged locally, awaiting fact-check |

**The owner has limited usage: run only ONE agent at a time** (writers, then fact-checkers, strictly one by one). Queued worktrees/branches already exist and are clean; start the next writer when one finishes. Crash course: merged locally (all 8 topics). Fact-check part 1 (attention rework, transformer, quantization, inference-optimization, fine-tuning) running on `review/factcheck-2026-12-17-a`; part 2 (diffusion, dit-flow-matching, gen-fine-tuning, crash course) next; then publish (owner pre-approved publishing once all fact-checks are merged), then new topics. Next: review + merge each branch locally (do NOT push), then the crash-course page, then the fact-check (2–3 agents split by topic), then push. The `gen` track was added on main for this batch (local commit).

**2026-12-15: the owner asked to publish the 4 merged pages (transformer, quantization, inference-optimization, fine-tuning) before their fact-check.** They are live but NOT yet fact-checked; the fact-check is still required. Two links point to pages not written yet (transformer → gen/dit-flow-matching, fine-tuning → gen/gen-fine-tuning).

**2026-12-16 rework (owner's request):** self-attention retitled "Attention and self-attention" with a new Mid section "Attention in general: a soft lookup" (worked example, history: Bahdanau 2014 additive, Luong 2015 dot-product, Vaswani 2017; self / causal / cross table; scoring functions); transformer step 2 expanded into a full attention summary. Include both in the fact-check.

**For the fact-check: writers' "unsure" lists**
- quantization: Blackwell FP6 at the FP8 rate; MI300 E4M3FNUZ max 240 (derived); H100 ~1,000/2,000 TFLOPS (datasheet 989/1,979); L40S 733 TFLOPS FP8 dense; NVFP4 10 PF (B200 SKUs ~9 PF) / Ultra 15 PF; B200 ~180 GB usable; LLM.int8 threshold 6 and "above ~6B"; vLLM `quantization="fp8"`, `kv_cache_dtype="fp8"`; Marlin, QuaRot/SpinQuant, QuIP#, llm-compressor, imatrix named from memory; "weight-only INT4 often 2–3×", "4 bits hurts 1–3B models more"; Hopper has no INT4 tensor cores; RTX 40 FP8.
- transformer: Llama 2 7B ~184k A100 GPU-hours and ~40% MFU; H100 ~1,000 TFLOPS BF16, "typical" MFU 30–50%; PI "32k with ~1,000 steps", YaRN/NTK claims; Llama 3 RoPE base 500,000; tuned post-norm slightly better, DeepNorm; PaLM no biases for stability, z-loss, skipping batches at spikes; QK-norm in ViT-22B; ALiBi in BLOOM/MPT, Jamba hybrid, SSMs weaker at copying; Mixtral 46.7B/12.9B, DeepSeek-V3 671B/37B; Gemma 3 5 local (1,024) per global, Mistral 7B window 4,096; Chinchilla ~20 tokens/param, Llama 3 8B >15T tokens; "3B-class" shape and phone ~50 GB/s; early vs late layers claim; PyTorch `nn.TransformerEncoderLayer` defaults; "over 80%" attention share at 128k (calc gives 84%).
- inference-optimization: RTX 4090 165 TFLOPS bf16 dense; "~3 GiB" activations/graphs and framework overhead (labelled assumptions); vLLM `gpu_memory_utilization` default (0.9 vs newer docs); vLLM torch.compile + CUDA graphs by default; "Flash-Decoding" name and FA-2/3 one-liners; engine table qualitative claims; S-LoRA "thousands of adapters", Punica SGMV; `PYTORCH_ALLOC_CONF` name; GenAI-Perf; Llama 3.2 3B shape (28 layers, 24 q / 8 kv heads); idealised 400 Gb/s KV transfer arithmetic.
- fine-tuning: activations 34·s·b·h per layer on Llama shapes ("~9 GB" 7B at 2k), checkpointing "~30%" extra compute; QLoRA ~4.127 bits/param, "4–5 GB" for 7B; PEFT table sizes (adapters 1–4%, prefix ≈5.2M, IA³ 614,400); LR ranges and β≈0.1; GRPO in DeepSeekMath, R1 distillation ~800k samples, R1-Zero rule-based rewards; IPO/KTO/ORPO/SimPO attributions; LIMA 1,000; QLoRA 9k vs 450k; InstructGPT 1.3B > 175B; Qi et al. 2023; Houlsby 2019; "LoRA Learns Less and Forgets Less"; ZeRO-3 ~1.5× DDP comms, FSDP ↔ ZeRO mapping; H100 989 TFLOPS, 39 GPU-hours ≈ \$120; "chosen log-probs often fall in DPO", "DPO favours length".
- diffusion: SD 1.x U-Net ~860M, 4 levels, attention at several levels, CLIP ViT-L/14 77×768; diffusers guidance 7.5, CFG dropout 10–20%, (1+w)ε_c − wε_u form; VAE scale 0.18215, "newer models use 16-channel latents"; SD 2.x 768 v-prediction, Min-SNR (Hang 2023); Lin 2023 zero-terminal-SNR + CFG rescale, "t = 981 vs 999" leading spacing; Imagen dynamic thresholding, 64→256→1024 cascade, T5-XXL finding; progressive distillation "4–8 steps", Meng 2023 guidance distillation, SDXL Turbo = ADD, SDXL-Lightning progressive adversarial; sampler step ranges (practice); SD safety checker CLIP-based; "newer models use CLIP + T5", "SD3 and FLUX trained with rectified flow"; GenEval, PickScore/ImageReward/HPSv2; 4-bit diffusion needs special methods, "kernels/compile several tens of percent".
- dit-flow-matching: Wan LCM 4-step 10–20× (base model or streaming extension?); Wan uses full attention; FLUX.1 QK-norm; SD3 MM-DiT vs cross-attention comparison, SD3 4/8/16 latent channels; DiT-XL 28 blocks × 1152, adaLN ≈ a third of 675M; SD3 4.7B T5-XXL; DiT adds timestep + class embeddings; cost assumptions (400 TFLOP/s effective, \$3/GPU-h, 30/50 steps, 24 fps); curation list details; toy numbers are from the toy (seed 11).
- gen-fine-tuning: ControlNet SD1.5 ~361M; SD1.5 U-Net layout (16 attention blocks, widths) and LoRA count 199,296·r; ControlNet adds to 12 skips + middle; SDXL buckets, SDXL U-Net 2.6B, SD3 logit-normal best; licences (SD1.5 OpenRAIL-M, SDXL RAIL++-M, FLUX schnell Apache-2.0, SD3.5 community); SDXL invisible watermark, SD1.x safety checker, EU AI Act marking; SDXL-Lightning LoRAs, DDPO (Black 2023); hosted Flux LoRA ~\$5; rough training ranges; DreamBooth fp16 1.7 GB (U-Net only); CogVideoX memory table (8×H100 ZeRO-2).
