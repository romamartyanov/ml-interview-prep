# How new topics are added

This is the required process for every new topic (concept page, system-design case, or a large rewrite). A topic is **not done** until step 4 (the independent fact-check) has passed and its fixes are merged.

## 1. Plan
- Pick the slug, track, order, title, related topics, question id prefix and drill slug.
- Write a short topic outline for Mid → Senior → Lead, the visualisation ideas and the drill spec.
- Set the topic's **level** (Mid, Senior or Lead). A topic does not have to start at Mid: hard topics that matter only for Senior or Lead roles are written in full and clearly marked with their level. Such a page may skip the basics and link to the pages that cover them; its questions start at its level.
  - Concept pages have no page-level `level` field yet (only Senior/Lead depth-gated blocks and per-question levels). Before the first Senior- or Lead-only page, add one to the concept schema in `src/content.config.ts` and show it as a badge on the page and in the menu; until then, state the level in the page's opening text.
- Ask the owner only when a choice is really theirs (for example, which topics come next).
- **Quality over speed (owner's rule, 2026-12-30).** The owner prepares for real interviews with these pages. Never give writers or fact-checkers tight time limits, and never publish a topic whose fact-check relied on memory instead of sources. If time runs out, keep the work merged locally and publish after a proper fact-check.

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
| 2026-12-15/17 | transformer, quantization, inference-optimization, fine-tuning, diffusion, dit-flow-matching, gen-fine-tuning, attention intro rework, crash course | done: 1 misleading number + ~13 imprecisions fixed |
| 2026-12-17 | optimizers | done: 1 caption contradicting its chart + 2 imprecisions (attribution, μP scope) fixed |
| 2026-12-26 | new-optimizers-fp8 | done: 2 errors (Newton–Schulz baseline slope, page + caption) + 6 imprecisions fixed |
| 2026-12-26 | metrics | done: 2 errors (VOC AP dates, many-slices odds) + 7 imprecisions (sample sizes give ~50% power, McNemar continuity, reliability-diagram wording, fairness "unless perfect") fixed |
| 2026-12-30 | tokenization | done: 2 errors (tie-break rule contradicted the stepper and drill; cl100k digit-token count) + 1 imprecision (end-of-word marker) fixed |
| 2026-12-30 | loss-functions | done: 0 errors + 2 imprecisions (½ factor on the MSE gradient, "no longer calibrated" too absolute) fixed; paper claims checked from memory, numbers recomputed |
| 2026-12-30 | sourced re-check: loss-functions + tokenization | done: 1 error (BERT keeps "playing" whole; example now tokenization → token ##ization) + 16 imprecisions/incomplete answers fixed (focal α_t and prior init, InfoNCE denominator, SentencePiece NFKC + UNK in BERT/T5, strawberry split, glitch-token detection, calibration notes), all with source URLs |
| 2026-12-30 | contrastive-clip | done (sourced): 1 error (all-gather must carry gradients when each GPU computes only its rows) + 15 imprecisions/incomplete answers fixed (released models sit at the 1/τ=100 cap, SigLIP wins below ~16k batch, cosine ranges qualified, WiSE-FT, false-negative mitigations) |
| 2026-12-30 | object-detection | done (sourced): 3 errors (playground step 5 contradicted its own logic; RF-DETR licence split; ru ≠ en in det-task) + 8 imprecisions (AGPL network clause, ONNX vs TensorRT NMS outputs, RT-DETR exports deformable attention via grid_sample, SimOTA candidate region, mosaic origin, tiling overlap condition, INT8 and open-vocabulary practice claims softened) |
| 2026-12-30 | classic-ml | done (sourced): 1 error (ridge was introduced for ill-conditioned X'X with correlated features, not for d > n) + 11 imprecisions (scikit-learn 1.10 deprecates LogisticRegression C for alpha = 1/C, SVC probability deprecated; Gauss–Markov wording; double descent in deep nets is Nakkiran et al.; prior-correction shift exact only asymptotically and only for the intercept; ECOA principal reasons; AUC-difference SE; two caption numbers matched to the seeded toy). Lead re-checked the scikit-learn deprecations against the official docs |
| 2026-12-30 | gradient-boosting | done (sourced): 1 error (XGBoost's code computes the split gain without the paper's ½, so at γ = 1 the library does split — verified by running XGBoost 3.5.0) + 9 imprecisions (Extra-Trees: K random cut-points and no bootstrap by default; original AdaBoost weights; min_child_weight is a Hessian sum; 2^{k−1} − 1 partitions; CatBoost Plain is the CPU default; XGBoost gain importance is a per-split average; LightGBM num_leaves advice; Treelite compiler moved to TL2cgen; node-size estimate) + Russian plural wording fixed |
| 2026-12-30 | llm-evaluation | done (sourced): 0 errors + 8 imprecisions (GPT-3 contamination n-gram is 8–13 by dataset; BT-recovery claim matched to 300-seed simulation; Zheng names four judge limits; RAGAS context precision is rank-aware; ~4,600 votes = 50% power, ~9,500 for 80%; Arena prompts ~77% English; significance vs power in the CI-gate answer; FastChat rating offset/anchor) |

## Resume here

**Priority queue set 2026-12-30** (the owner asked me to pick the most important topics and write them one by one; this counts as the go-ahead for the "New idea" rows below). One writer at a time; each topic is fact-checked with sources and published before the next one is called done. **Owner's rule (2026-12-30): finish each topic completely (written, reviewed, fact-checked, published) and ask the owner before starting the next one.** Do not overlap the next writer with a fact-check any more.

| # | slug | track/order | level | q prefix | drill | status |
|---|---|---|---|---|---|---|
| 1 | object-detection | cv/25 | mid | det- | anchors-numpy | done (fact-checked and published 2026-12-30) |
| 2 | classic-ml | core/5 | mid | cml- | linreg-logreg-numpy | done (fact-checked and published 2026-12-30) |
| 3 | gradient-boosting | core/6 | mid | gb- | gbdt-numpy | done (fact-checked and published 2026-12-30) |
| 4 | llm-evaluation | llm/85 | senior | eval- | eval-metrics-numpy | done (fact-checked and published 2026-12-30) |
| 4a | training-eval | core/46 | senior | teval- | (optional) | next (owner chose 2026-12-30: own page, right after llm-evaluation) |
| 5 | debugging-training | core/45 | senior | dbg- | (optional) | queued |
| 6 | distributed-training | llm/70 | senior | dist- | (optional) | queued |
| 7 | agents | llm/90 | senior | agent- | (optional) | queued |
| 8 | moe | llm/55 | senior | moe- | moe-router-numpy | queued |
| 9 | vector-search | llm/80 | mid | vs- | ann-numpy | queued |
| 10 | cnn-architectures | cv/15 | mid | cnn- | (optional) | queued |
| 11 | segmentation | cv/35 | mid | seg- | (optional) | queued |

**Owner's note for `training-eval` (2026-12-30):** the owner asked how to check, during pretraining / fine-tuning / post-training, that a model is actually learning — easy for classification and segmentation, hard for LLMs and image generation. `llm-evaluation` covers finished models only, so this gets its own Senior page (not merged into `debugging-training`, which stays about failures). Cover: why training loss says little for generative models; a short classification/segmentation baseline; LLM pretraining (held-out loss/perplexity per domain, small fast benchmarks at checkpoints, which benchmarks give signal early, log-likelihood vs generation evals, scaling-law extrapolation); SFT (validation loss can mislead, overfitting after a few epochs, judge win rate vs the base model on held-out prompts, format compliance, forgetting checks on general benchmarks); RLHF / DPO / GRPO (rising reward ≠ learning: reward hacking, KL to the reference, chosen/rejected log-probs and margins, response-length drift, held-out verifiable pass rate, reward-model accuracy on held-out pairs); diffusion / image generation (flat, uninformative loss; fixed-seed fixed-prompt sample grids; periodic FID / CLIP score on small sets; EMA weights; overfitting/memorisation checks); checkpoint selection and early stopping. Link `llm-evaluation`, `fine-tuning`, `diffusion`, `metrics` instead of repeating them.

**Owner's note for `segmentation` (2026-12-30), must be covered in depth:** high-resolution segmentation of highly detailed objects. The owner was once asked in an interview how to segment a very detailed object, for example a tree with its leaves, from a high-resolution image, and could not answer well. The page needs a full section (Senior level, with a Lead angle) and at least one interview question on it: why a normal segmentation model fails here (it runs at low resolution, so thin structures and holes are lost; the mask is upsampled and blurry), and the ways to solve it, for example: tiling or sliding windows with overlap and stitching; coarse-to-fine / cascade refinement of the boundary at full resolution; point-based refinement of uncertain pixels (PointRend style); high-resolution networks and dichotomous image segmentation models; promptable models with a high-quality refinement head; and matting (a soft alpha mask instead of a hard 0/1 mask, trimap-free matting) for leaves, hair and see-through regions. Also cover memory and latency at, say, 4K or larger, how to label such data, and how to measure quality (boundary metrics, not only mask IoU). Every method and model named must be checked against its paper by the fact-checker.

**Vault index (checked 2026-12-30):** the vault on the Mac is the sync-7 knowledge graph and matches the latest Telegram backup (`uv run tgkg backup status` → vault unchanged). The index committed from the Linux machine came from an older vault layout (33 notes have since moved into family hubs), so it was rebuilt from the Mac vault (4,660 notes; every page's vault picks still resolve). Before rebuilding the index on any machine, run `uv run tgkg backup status` / `backup pull` in `ml_knowledge_graph_sync/` so the vault is the newest one.

`tokenization` (llm/5, Mid, `tok-`, `bpe-numpy`) and `loss-functions` (core/25, Mid, `loss-`, `losses-numpy`, from TOPIC_MAP Batch 5) were written and fact-checked on 2026-12-30. To save time, each topic was written by four parallel agents in one worktree (text, viz, questions, drill; each touching only its own files), then merged and fact-checked by a separate agent as usual. `contrastive-clip` (cv/40, Senior, `clip-`, `infonce-numpy`) followed the same day with a fully sourced fact-check; both earlier topics got a sourced re-check. Next: the rest of the Batch 4 queue (object-detection first), then Batch 5 from TOPIC_MAP.

`new-optimizers-fp8` (core/35, Lead, q prefix `nopt-`, drill `muon-fp8-numpy`) and `metrics` (core/40, Mid, q prefix `met-`, drill `metrics-numpy`, owner asked for wider coverage: 18 questions, 3 labs) are fact-checked and published (2026-12-26). Next: the Batch 4 queue below (contrastive-clip).

Batch 3 is merged, fact-checked and published (2026-12-17). The owner asked to keep adding interview-useful topics of my choice, **one agent at a time**, each through this workflow (fact-check before publishing). Keep the crash course in mind: new topics may get a crash-course entry (`src/i18n/crash.yaml` + `ORDER` in `src/pages/[lang]/crash.astro`).

**Full topic map:** `docs/TOPIC_MAP.md` lists every topic worth covering (110 rows) with its level, status and a suggested order for Batches 5–10. Pick the next topics from it after Batch 4, with the owner's go-ahead for "New idea" rows, and update its Status column when a topic is queued or published.

**Batch 4 queue (my choice, owner approved "topics useful in interviews"), one agent at a time, fact-check in pairs, publish after each fact-check:**

| # | slug | track/order | q prefix | drill | status |
|---|---|---|---|---|---|
| 1 | optimizers | core/30 | opt- | optimizers-numpy | done (fact-checked 2026-12-17) |
| 2 | contrastive-clip | cv/40 | clip- | infonce-numpy | done (fact-checked 2026-12-30) |
| 3 | object-detection | cv/25 | det- | anchors-numpy | queued |
| 4 | distributed-training | llm/70 | dist- | (optional) | queued |
| 5 | moe | llm/55 | moe- | moe-router-numpy | queued |
| 6 | vector-search | llm/80 | vs- | ann-numpy | queued |
| 7 | metrics | core/40 | met- | metrics-numpy | done (fact-checked 2026-12-26) |
| 8 | segmentation | cv/35 | seg- | (optional) | queued |
| 9 | tokenization | llm/5 | tok- | bpe-numpy | done (fact-checked 2026-12-30) |

**For the fact-check: writers' "unsure" lists**
- gradient-boosting (writer checked against docs/source: XGBoost, LightGBM, CatBoost and scikit-learn 1.10 HistGradientBoosting defaults; XGBoost importance defaults and early-stopping rules; Grinsztajn et al. abstract): CART = Breiman et al. 1984, C4.5 gain ratio, sklearn tree default Gini, optimal tree NP-hard (Hyafil & Rivest 1976); `RandomForestRegressor` default `max_features=1.0`, textbook √d / d/3; Breiman bagging 1996, RF 2001, permutation importance 2001; Geurts et al. 2006; Freund & Schapire 1997; Friedman, Hastie & Tibshirani 2000 (AdaBoost = stagewise exponential loss); Friedman 2001/2002 and "small shrinkage clearly better"; "halving η ≈ twice the trees" and the tuning ranges (rules of thumb); absolute-error leaf = median residual, log-loss Newton leaf Σ(y−p)/Σp(1−p); XGBoost paper details (γT + ½λΣw², α, sparsity-aware default directions, weighted quantile sketch, out-of-core), `enable_categorical`, `grow_policy="lossguide"`, rank:ndcg position debiasing; LightGBM GOSS (1−a)/b, EFB, `device_type` gpu/cuda, `linear_tree`, `interaction_constraints`, `min_gain_to_split`, `bagging_freq` > 0; CatBoost ordered TS formula (prior P, strength a), ordered boosting / prediction shift, small-data benefit, greedy categorical combinations, `min_data_in_leaf` only for non-symmetric trees, `rsm`, `bootstrap_type`, `YetiRank`, `early_stopping_rounds`; Strobl et al. 2007; SHAP (Lundberg & Lee 2017), TreeSHAP (Lundberg et al. 2020), `pred_contribs` / `pred_contrib`, path-dependent vs interventional TreeSHAP; Niculescu-Mizil & Caruana 2005 (boosted trees and RF need calibration, RF squeezed to the middle); TabPFN v2 (Nature 2025) up to ~10k rows; inference "µs to tens of µs per row" for 1,000 depth-8 trees, ~10 ns per node visit (assumption), 10–20 bytes per node; Burges 2010 LambdaMART (RankNet gradient × |ΔNDCG|); onnxmltools, Treelite, NVIDIA FIL + Triton, InterpretML EBM; US adverse-action wording kept general; ru "{leaves} листа(ев)" wording is awkward.
- quantization: Blackwell FP6 at the FP8 rate; MI300 E4M3FNUZ max 240 (derived); H100 ~1,000/2,000 TFLOPS (datasheet 989/1,979); L40S 733 TFLOPS FP8 dense; NVFP4 10 PF (B200 SKUs ~9 PF) / Ultra 15 PF; B200 ~180 GB usable; LLM.int8 threshold 6 and "above ~6B"; vLLM `quantization="fp8"`, `kv_cache_dtype="fp8"`; Marlin, QuaRot/SpinQuant, QuIP#, llm-compressor, imatrix named from memory; "weight-only INT4 often 2–3×", "4 bits hurts 1–3B models more"; Hopper has no INT4 tensor cores; RTX 40 FP8.
- transformer: Llama 2 7B ~184k A100 GPU-hours and ~40% MFU; H100 ~1,000 TFLOPS BF16, "typical" MFU 30–50%; PI "32k with ~1,000 steps", YaRN/NTK claims; Llama 3 RoPE base 500,000; tuned post-norm slightly better, DeepNorm; PaLM no biases for stability, z-loss, skipping batches at spikes; QK-norm in ViT-22B; ALiBi in BLOOM/MPT, Jamba hybrid, SSMs weaker at copying; Mixtral 46.7B/12.9B, DeepSeek-V3 671B/37B; Gemma 3 5 local (1,024) per global, Mistral 7B window 4,096; Chinchilla ~20 tokens/param, Llama 3 8B >15T tokens; "3B-class" shape and phone ~50 GB/s; early vs late layers claim; PyTorch `nn.TransformerEncoderLayer` defaults; "over 80%" attention share at 128k (calc gives 84%).
- inference-optimization: RTX 4090 165 TFLOPS bf16 dense; "~3 GiB" activations/graphs and framework overhead (labelled assumptions); vLLM `gpu_memory_utilization` default (0.9 vs newer docs); vLLM torch.compile + CUDA graphs by default; "Flash-Decoding" name and FA-2/3 one-liners; engine table qualitative claims; S-LoRA "thousands of adapters", Punica SGMV; `PYTORCH_ALLOC_CONF` name; GenAI-Perf; Llama 3.2 3B shape (28 layers, 24 q / 8 kv heads); idealised 400 Gb/s KV transfer arithmetic.
- fine-tuning: activations 34·s·b·h per layer on Llama shapes ("~9 GB" 7B at 2k), checkpointing "~30%" extra compute; QLoRA ~4.127 bits/param, "4–5 GB" for 7B; PEFT table sizes (adapters 1–4%, prefix ≈5.2M, IA³ 614,400); LR ranges and β≈0.1; GRPO in DeepSeekMath, R1 distillation ~800k samples, R1-Zero rule-based rewards; IPO/KTO/ORPO/SimPO attributions; LIMA 1,000; QLoRA 9k vs 450k; InstructGPT 1.3B > 175B; Qi et al. 2023; Houlsby 2019; "LoRA Learns Less and Forgets Less"; ZeRO-3 ~1.5× DDP comms, FSDP ↔ ZeRO mapping; H100 989 TFLOPS, 39 GPU-hours ≈ \$120; "chosen log-probs often fall in DPO", "DPO favours length".
- diffusion: SD 1.x U-Net ~860M, 4 levels, attention at several levels, CLIP ViT-L/14 77×768; diffusers guidance 7.5, CFG dropout 10–20%, (1+w)ε_c − wε_u form; VAE scale 0.18215, "newer models use 16-channel latents"; SD 2.x 768 v-prediction, Min-SNR (Hang 2023); Lin 2023 zero-terminal-SNR + CFG rescale, "t = 981 vs 999" leading spacing; Imagen dynamic thresholding, 64→256→1024 cascade, T5-XXL finding; progressive distillation "4–8 steps", Meng 2023 guidance distillation, SDXL Turbo = ADD, SDXL-Lightning progressive adversarial; sampler step ranges (practice); SD safety checker CLIP-based; "newer models use CLIP + T5", "SD3 and FLUX trained with rectified flow"; GenEval, PickScore/ImageReward/HPSv2; 4-bit diffusion needs special methods, "kernels/compile several tens of percent".
- dit-flow-matching: Wan LCM 4-step 10–20× (base model or streaming extension?); Wan uses full attention; FLUX.1 QK-norm; SD3 MM-DiT vs cross-attention comparison, SD3 4/8/16 latent channels; DiT-XL 28 blocks × 1152, adaLN ≈ a third of 675M; SD3 4.7B T5-XXL; DiT adds timestep + class embeddings; cost assumptions (400 TFLOP/s effective, \$3/GPU-h, 30/50 steps, 24 fps); curation list details; toy numbers are from the toy (seed 11).
- gen-fine-tuning: ControlNet SD1.5 ~361M; SD1.5 U-Net layout (16 attention blocks, widths) and LoRA count 199,296·r; ControlNet adds to 12 skips + middle; SDXL buckets, SDXL U-Net 2.6B, SD3 logit-normal best; licences (SD1.5 OpenRAIL-M, SDXL RAIL++-M, FLUX schnell Apache-2.0, SD3.5 community); SDXL invisible watermark, SD1.x safety checker, EU AI Act marking; SDXL-Lightning LoRAs, DDPO (Black 2023); hosted Flux LoRA ~\$5; rough training ranges; DreamBooth fp16 1.7 GB (U-Net only); CogVideoX memory table (8×H100 ZeRO-2).
- new-optimizers-fp8 (all confirmed 2026-12-26; OCP MX rounding, LayerNorm* FP8 cast fusion and FSDP FP8 all-gather confirmed only indirectly): AlgoPerf Distributed Shampoo "≈28% faster than NadamW"; Distributed Shampoo details (grafting, blocking, FP32 inverse roots every k steps); Shampoo/SOAP memory estimates; Keller Jordan's Muon gives whole matrices to ranks then all-gathers; Moonshot's SFT mismatch note, "~2×" (Moonshot) vs "~1.1× at scale" (Wen et al.); OCP MX scale rounding clips the largest values; Amdahl numbers (illustrative); Transformer Engine `te.autocast(recipe=…)` vs `fp8_autocast`, LayerNormLinear/LayerNormMLP fuse the FP8 cast; FP8 all-gather in FSDP stacks, ~1 byte/param for cached FP8 weights; Kimi K2 QK-Clip because MLA keys are not materialised; Fishman et al. 34% throughput, divergence ~200B tokens, Smooth-SwiGLU; NVFP4 1–1.5% loss gap, ~16% of layers in BF16, MXFP4 ~36% more tokens; DeepSeek-V3 ~14-bit accumulation, FP32 promotion every 128, <0.25% loss error; 7B embeddings + head ~0.26B. Lead already confirmed: Newton–Schulz (3.4445, −4.7750, 2.0315) band ~0.68–1.13; E4M3 448 / 2^-9, E5M2 57344 / 2^-16, E2M1 6; MX 32 + E8M0; NVFP4 16 + E4M3 + FP32 tensor scale.
