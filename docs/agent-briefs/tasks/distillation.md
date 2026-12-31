Read the brief first and follow it exactly: `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/docs/agent-briefs/concept.md`. Also read `docs/STYLE.md` and `docs/CONTENT_WORKFLOW.md` (especially the "Branches" section). The owner's rule is **quality over speed**: there is no deadline, so take the time you need. Today is 2026-12-31.

## Your task
- **Worktree:** `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/.worktrees/distillation` (branch `concept/distillation`).
- **Preview port:** 4369.
- **Build:** run `npx astro check` and then `VAULT_DIR=/nonexistent npx astro build --force`. Do not use `npm run build`; it regenerates the vault index. Do not change `src/data/vault-index.json`.
- **Commit as you go:** after each big piece (page text, visualisations, questions, drill, verification fixes), so little is lost if you are cut off by a usage limit. Do not push; the lead pushes.
- **Page settings:**
  - slug `distillation`, track `llm`, `order: 52`, page `level: senior` (Senior page: cover the basics quickly, then go deep; see `src/content/concepts/llm/moe.yaml` and `core/debugging-training.yaml` for Senior pages);
  - title "Distillation and small models";
  - prereqs: `fine-tuning`;
  - related: `fine-tuning`, `quantization`, `inference-optimization`, `loss-functions`, `decoding`, `lora`, `llm-evaluation`, and `reasoning-models` **only if** `src/content/concepts/llm/reasoning-models.yaml` exists in your worktree (it is written on the other machine; if it is not there, mention reasoning distillation without the link);
  - question id prefix `kd-` (`dist-` is taken); drill slug `distill-numpy`.
- **Link to these instead of repeating them** (one-sentence summary plus a relative link; same track `../x/`, other tracks `../../core/x/`, `../../gen/x/`, `../../cv/x/`; confirm every link resolves in `dist/`):
  - `src/i18n/concepts/fine-tuning.yaml`: SFT, and its "Synthetic data and distillation" bullet. Agree with it, and report disagreements; do not edit it.
  - `src/i18n/concepts/loss-functions.yaml`: cross-entropy, KL, and label smoothing (label smoothing vs soft targets).
  - `src/i18n/concepts/quantization.yaml`: compression by fewer bits, and its 2:4 structured sparsity section. Your pruning section must agree with it.
  - `src/i18n/concepts/inference-optimization.yaml`: speculative decoding (draft models are often distilled) and the cost-per-token section.
  - `src/i18n/concepts/diffusion.yaml`: step distillation (progressive, guidance, ADD). One sentence and a link; this page is about model-size distillation.
  - `src/i18n/concepts/cnn-architectures.yaml` and `vit-patching.yaml` (cv) if they mention the DeiT distillation token; otherwise cite DeiT yourself.
- **Another session writes other pages in parallel on another machine.** Touch only your own files and the shared files listed in the brief.

## Outline (Senior page)
- **Idea in one minute:**
  - A big **teacher** trains a small **student**, so you get most of the quality at a fraction of the serving cost and latency.
  - The three families:
    - matching the teacher's output distribution (logit / soft-label distillation);
    - training on the teacher's generated outputs (sequence-level distillation = SFT on synthetic data);
    - matching intermediate features.
  - Siblings: pruning (remove weights) and quantization (fewer bits, a link). In practice they are combined.
- **Logit distillation, the math:**
  - Hinton, Vinyals & Dean 2015: the softmax with temperature T; the loss α·CE(y, p_S) + (1 − α)·T²·KL(p_T^{(T)} ‖ p_S^{(T)}). Check the paper's exact form and which term gets which weight.
  - Why T² is needed: the soft-target gradients scale as 1/T². Derive the gradient (p_S − p_T)/T in one line.
  - "Dark knowledge": the relative probabilities of the wrong classes.
  - A worked numeric example: 4 classes, show the distributions at T = 1 vs 4, the KL value and the gradient.
  - The difference from label smoothing (a link).
- **Distilling LLMs:**
  - **Token-level KD:** a KL per position over the vocabulary. It needs a shared tokenizer and vocabulary, or a cross-tokenizer method; mention one only if sure.
  - **Storage cost of teacher logits,** worked out: vocab 128k × fp16 per token is about 256 KB per token, so storing top-k logits is common. Check what a real recipe does, e.g. a paper or report that stores the top-k.
  - **Sequence-level KD** (Kim & Rush 2016): train on the teacher's beam or sampled outputs. For LLMs this is SFT on teacher generations. State the real examples only from sources: e.g. the DeepSeek-R1 distilled Qwen/Llama models (how many samples, from the R1 paper), and Alpaca-style self-instruct data (Taori et al. 2023 / Wang et al. Self-Instruct).
  - **Forward vs reverse KL:** mode-covering vs mode-seeking. MiniLLM (Gu et al. 2023, reverse KL) and on-policy / generalized KD (GKD, Agarwal et al. 2024): the student generates and the teacher scores, which fixes the train/inference mismatch (exposure bias). State what each paper shows, from the papers.
  - **Real small models trained with distillation:**
    - Gemma 2 2B/9B trained with KD from a larger model (check the Gemma 2 report);
    - Llama 3.2 1B/3B with pruning plus logits from Llama 3.1 8B/70B (check Meta's post or model card);
    - NVIDIA Minitron, pruning + distillation (Muralidharan et al. 2024; Sreenivas et al. 2024);
    - DistilBERT (Sanh et al. 2019): 40% smaller, 60% faster, 97% of the quality. Check the exact claims and the benchmark.
    Only include what you open.
  - **Licence / terms of service:** many model licences and API terms restrict using outputs to train competing models. Say "check the licence" generally; name a specific term only if you open it.
- **Feature distillation:** FitNets (Romero et al. 2015) hint layers; TinyBERT-style attention and hidden-state matching (Jiao et al. 2020); DeiT's distillation token (Touvron et al. 2021), hard vs soft distillation, and the CNN teacher result from the paper. When feature matching needs a projection layer.
- **Pruning (Senior):**
  - unstructured magnitude pruning (Han et al. 2015); the lottery ticket hypothesis (Frankle & Carbin 2019, ICLR), stated as the paper does;
  - structured pruning (heads, channels, layers, width) vs unstructured: only structured or 2:4 sparsity gives real speed on GPUs (a link to quantization's 2:4 section);
  - LLM pruning in one shot: SparseGPT (Frantar & Alistarh 2023) and Wanda (Sun et al. 2023), with what each claims at what sparsity;
  - depth pruning and layer redundancy, e.g. "The Unreasonable Ineffectiveness of the Deeper Layers" (Gromov et al. 2024), if sure;
  - prune, then distill to recover (Minitron).
- **Senior blocks:**
  - **When a small tuned model beats a big prompted one:** a narrow, stable task; enough examples (or teacher-generated ones); latency or cost limits; privacy and on-prem. Plus when it does not: broad open-ended tasks, fast-changing requirements.
  - **The capacity gap:** a too-large teacher can hurt (Mirzadeh et al. 2020, teacher-assistant KD; Cho & Hariharan 2019). State what they show.
  - **What students inherit:** teacher errors and biases; hallucination copying; why to filter or verify synthetic data (rejection sampling, unit tests, a verifier).
  - **Distilling reasoning:** long chain-of-thought traces from R1-style teachers; the R1 paper's finding that distillation beat RL on small models (check the exact claim); link reasoning-models if it exists.
  - **Draft models for speculative decoding:** distilled to match the target, which raises acceptance (DistillSpec, Zhou et al. 2023, if sure); link inference-optimization.
  - **Evaluation:** agreement with the teacher vs task metrics; slices where the student is much worse; a link to llm-evaluation.
- **Lead blocks:**
  - **The decision and the cost model:**
    - a worked break-even between calling a large model's API and serving a fine-tuned or distilled small model;
    - inputs: queries per day, tokens per query, assumed API price per 1M tokens, GPU-hour price and throughput, the one-off data-generation cost (teacher tokens), training cost and engineering time;
    - every number labelled as an assumption; show the break-even volume.
  - **Pipeline:** teacher → data generation → filtering and verification → student training (SFT, then optionally logit KD or on-policy KD) → eval gates → quantize → deploy; refreshing when the teacher improves.
  - **Risks:** licence and ToS, data leakage of private prompts into the teacher API, silent quality drift on rare inputs, owning a model vs an API dependency.
- **Traps:** 5–7. For example:
  - "distillation is just fine-tuning on outputs" (only one family);
  - "forgetting T²";
  - "any teacher/student pair works with token-level KD" (tokenizer mismatch);
  - "a bigger teacher is always better";
  - "unstructured sparsity makes it faster on a GPU";
  - "the student can't beat the teacher" (it can on narrow tasks or with filtering; cite if you claim it);
  - "using API outputs is always allowed".

## Visualisations (`src/viz/distillation/`)
Two, with honest toy data and the maths tested in `logic.ts`.

**1. Temperature and soft targets**
- A teacher's logits over ~8–10 classes, from presets (e.g. "cat image": cat high, dog and fox medium, truck tiny).
- A temperature slider shows the softened distribution at T, its entropy, and what the student sees: hard label vs soft target.
- A student logits vector you can nudge (or a preset "student after a few steps"). It shows:
  - KL(teacher‖student) at T;
  - the per-class gradient (p_S − p_T)/T;
  - the T²-scaled gradient, with a toggle showing why it is needed (the gradient magnitude vs T, with and without T²).
- Part B, a small real experiment: a 2D toy classification task (e.g. a few Gaussian blobs or two moons) with a larger teacher MLP and a small student MLP, trained in the browser on a small labelled set. Compare a student trained on hard labels alone vs one with the teacher's soft labels (+ unlabelled points labelled by the teacher). Show the decision regions and test accuracy.
  - It must be real and seeded.
  - If soft labels do not help on your toy for honest reasons, change the toy, e.g. fewer labels and more unlabelled transfer points. Never fake a result, and report what you tried.
  - Keep it responsive (chunked training).
  - `?step=N` presets.

**2. Forward vs reverse KL**
- A 1D discrete "teacher" distribution with two or three modes (e.g. over 40 token ids), and a student family that can only make one mode (e.g. a discretised Gaussian with mean and width).
- Fit the student by minimising forward KL vs reverse KL (grid search or gradient descent in `logic.ts`) and show both fits. Forward covers both modes, so mass goes on the valley between them; reverse picks one mode.
- Show the KL values. One caption links to MiniLLM / GKD with what those papers claim.
- Tests:
  - softmax with T against hand values;
  - KL ≥ 0 and = 0 iff equal;
  - the gradient of T²·KL against finite differences;
  - the forward-KL optimum over the Gaussian family matches the moments (mean and variance of the teacher, for a continuous approximation);
  - reverse KL picks one mode for well-separated modes;
  - the toy experiment's determinism by seed;
  - the claimed student accuracies reproduce.

## Drill `distill-numpy` (Senior, 30 min)
- `softmax_t(logits, T)`: stable.
- `kd_loss(student_logits, teacher_logits, labels, T, alpha)`: the Hinton loss with T²; state the α convention exactly and match the page.
- `kd_grad(student_logits, teacher_logits, labels, T, alpha)`: the gradient with respect to the student logits (batch-mean).
- `forward_kl(p, q)` and `reverse_kl(p, q)`, with a clipping eps stated.
- `magnitude_prune(w, sparsity)`: global unstructured; the ties rule stated.
- `prune_2_4(w)`: keep the 2 largest |w| in every group of 4 along the last axis; tie rule stated.
- Hidden tests:
  - hand examples;
  - the gradient vs finite differences;
  - T = 1 with α = 1 reduces to CE;
  - the KL properties;
  - exact sparsity counts;
  - the 2:4 pattern validity;
  - shapes.

## Crash course
- Add a `distillation` entry to `src/i18n/crash.yaml` (same format as the existing entries, en + ru).
- Append `"distillation"` to `ORDER` in `src/pages/[lang]/crash.astro`.
- These are shared files: touch only your entry and that one line.

## Report back
- Report as the brief says.
- Include a full list of every fact or number you are not fully sure about. A separate fact-checker will verify each against primary sources later.
- Paper claims (Hinton, Kim & Rush, MiniLLM, GKD, DistilBERT, TinyBERT, FitNets, DeiT, Han et al., lottery ticket, SparseGPT, Wanda, Minitron, Gromov, Mirzadeh, Cho & Hariharan, DeepSeek-R1, DistillSpec, Self-Instruct/Alpaca) and model facts (Gemma 2, Llama 3.2) must come from papers, reports, model cards or code you actually opened. List each with its URL.
