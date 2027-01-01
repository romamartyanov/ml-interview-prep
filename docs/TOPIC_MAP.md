# ML interview prep: full topic map

As of 21 Dec 2026. Every topic still goes through `docs/CONTENT_WORKFLOW.md`, including the independent fact-check. Update the Status column when a topic is queued or published.

## How to read this list

This is the full set of topics an ML engineer interview at Mid, Senior or Lead level can touch, for both CV and LLM roles, matched against what the site already has. It is my proposal, not a fixed plan: rows marked “New idea” need your go-ahead before they are queued.

Each row has a status:

- **Published:** has its own page on the site.
- **Part of a page:** covered as a section of another page; may deserve its own page later.
- **Queued:** in the Batch 4 queue.
- **Taken (Linux / Mac):** claimed by one of the two machines; see "Who works on what" in `docs/CONTENT_WORKFLOW.md`. Do not start a taken topic on the other machine.
- **Later:** in the original site plan but not queued yet.
- **New idea:** proposed here for the first time.

**Level** is the level a topic is written for: Mid, Senior or Lead. Topics do not have to start at Mid. Hard topics that matter only for Senior or Lead roles are included on purpose and written in full; they are just marked with their level, so you know when to study them. A Senior or Lead page can skip the basics and link to the pages that cover them. Mid topics are still asked at Senior and Lead, with harder follow-ups.

Rows in each table are sorted by level, Mid first.

## Core ML and deep learning

The biggest gaps are classic ML, loss functions and training debugging, which come up in almost every interview, CV or LLM.

| Topic | What it covers | Level | Status |
| --- | --- | --- | --- |
| Classic ML basics | Bias–variance, linear and logistic regression, regularisation (L1/L2), k-NN, SVM in one paragraph each | Mid | Published (`classic-ml`, 2026-12-30) |
| Trees and gradient boosting | Decision trees, random forest, XGBoost/LightGBM, when boosting beats a neural net on tables | Mid | Published (`gradient-boosting`, 2026-12-30) |
| Backprop | Computational graph, chain rule, gradient checkpointing | Mid | Published |
| Normalization | BatchNorm, LayerNorm, RMSNorm, which axes, train vs eval | Mid | Published |
| Optimizers | SGD, momentum, Adam/AdamW, LR schedules, warmup | Mid | Published |
| Loss functions | Cross-entropy, label smoothing, focal loss, regression losses, contrastive and ranking losses, which loss for which task | Mid | Published (`loss-functions`, 2026-12-30) |
| Initialisation, activations, residuals | Xavier/He init, ReLU/GELU/SwiGLU, why residual connections fix deep nets, vanishing and exploding gradients | Mid | New idea |
| Regularisation in deep learning | Dropout, weight decay, data augmentation, early stopping, double descent | Mid | Published |
| Metrics | Precision/recall/F1, ROC-AUC vs PR-AUC, calibration, mAP, ranking metrics | Mid | Published (`metrics`, 2026-12-26) |
| Data splits and leakage | Train/val/test, cross-validation, time-based splits, leakage, offline vs online metrics | Senior | Published (`data-splits-leakage`, 2026-12-31) |
| Imbalanced and noisy data | Resampling, class weights, hard-negative mining, label noise, active learning | Senior | New idea |
| Mixed precision and numerics | fp32/fp16/bf16/fp8 ranges, loss scaling, where NaNs come from | Senior | Part of a page |
| Debugging training | Loss spikes and NaNs, overfit-one-batch check, gradient norms, dead units, reading loss curves | Senior | Published |
| Evaluating during training | Is the model actually learning? Held-out loss and checkpoint evals in pretraining, SFT win rate and forgetting checks, KL / reward hacking / log-prob margins in RLHF and DPO, sample grids and FID for diffusion, checkpoint selection | Senior | Published (`training-eval`, 2026-12-30) |
| Scaling laws | Kaplan vs Chinchilla, compute-optimal size vs data, when to stop scaling | Lead | Part of a page |
| Training stability at scale | Loss spikes in large runs, QK-norm, z-loss, logit soft-capping, μP and hyperparameter transfer, rollback and restart policy | Lead | Part of a page |
| New optimizers and low-precision training | Shampoo/SOAP, Muon, Lion vs AdamW; FP8 and MXFP4 training, what breaks and how it is checked | Lead | Published (`new-optimizers-fp8`, 2026-12-26) |

Scaling laws, mixed precision and parts of training stability are already explained inside the transformer, optimizers, quantization and fine-tuning pages.

## LLMs

The model internals are well covered. The gaps are on the product side: evaluation, agents, RAG as a topic, multimodal models and reasoning models.

| Topic | What it covers | Level | Status |
| --- | --- | --- | --- |
| Tokenization | BPE, WordPiece, SentencePiece, vocabulary size, byte fallback, cost per language | Mid | Published (`tokenization`, 2026-12-30) |
| Self-attention | QK^T, softmax, masks, multi-head, cost | Mid | Published |
| Transformer | Block layout, pre/post-norm, FFN, parameter and FLOP counts | Mid | Published |
| KV cache | Memory maths, paging, prefix caching | Mid | Published |
| Decoding | Greedy, beam, temperature, top-k/top-p, speculative decoding | Mid | Published |
| LoRA | Low-rank adapters, QLoRA, rank choice | Mid | Published |
| Prompting and structured output | In-context learning, few-shot, JSON/grammar-constrained output, prompt versioning | Mid | New idea |
| Vector search | Embeddings, IVF, HNSW, PQ, recall vs latency | Mid | Published |
| RAG | Chunking, hybrid search, reranking, query rewriting, when RAG beats fine-tuning | Mid | Published |
| Positions and long context | RoPE, ALiBi, context extension (PI, YaRN), sliding window, lost-in-the-middle | Senior | Part of a page |
| Efficient attention and new architectures | FlashAttention, MQA/GQA/MLA, linear attention, state-space models (Mamba), hybrids | Senior | Published (`efficient-attention`, 2027-01-01; also RWKV, xLSTM, Hyena) |
| Mixture of experts | Routing, load balancing, total vs active parameters | Senior | Published |
| Looped and recurrent-depth transformers | Reusing one block many times: Universal Transformers, ALBERT layer sharing, recurrent-depth models that loop more at inference to think longer (Huginn), looped transformers for latent reasoning (Saunshi et al. 2025), Mixture-of-Recursions; depth vs compute vs latency trade-offs; links efficient-attention and reasoning-models | Senior | New idea (owner asked for it as a future topic, 2026-12-31) |
| Pretraining data | Web crawl filtering, deduplication, data mixtures, synthetic data, contamination | Senior | New idea |
| Distributed training | Data, tensor and pipeline parallelism, FSDP/ZeRO | Senior | Published |
| Fine-tuning and alignment | SFT, PEFT, RLHF, DPO, GRPO | Senior | Published |
| Reasoning models | Chain of thought, RL with verifiable rewards, test-time compute, distilling reasoning | Senior | Published (`reasoning-models`, 2026-12-31) |
| Distillation and small models | Logit vs sequence distillation, pruning, when a small tuned model beats a big prompted one | Senior | Published |
| Model merging and continual learning | Weight averaging, task arithmetic, catastrophic forgetting, continued pretraining on new domains | Senior | New idea |
| Quantization | Number formats, GPTQ/AWQ, fp8, what breaks | Senior | Published |
| Inference optimization | Batching, paged attention, serving engines, latency vs throughput | Senior | Published |
| RAG evaluation | Retrieval recall@k and MRR, faithfulness, LLM-as-judge, test sets | Senior | Part of a page (`llm-evaluation`) |
| LLM evaluation | Benchmarks and their limits, contamination, LLM-as-judge biases, eval harnesses, human eval | Senior | Published (`llm-evaluation`, 2026-12-30) |
| Agents and tool use | Function calling, ReAct, planning, memory, MCP, failure modes, cost control | Senior | Published |
| Safety and robustness | Hallucination, prompt injection, jailbreaks, guardrails, red-teaming | Senior | New idea |
| Multimodal LLMs | Vision encoder + projector + LLM (LLaVA style), image tokens, audio, VLM fine-tuning | Senior | Published |
| Long context at scale | Context and sequence parallelism, ring attention, memory and cost for 1M-token contexts | Lead | New idea |
| Disaggregated and multi-model serving | Separate prefill and decode pools, KV transfer, multi-LoRA serving, routing between models | Lead | Part of a page |
| RL infrastructure for LLMs | Rollout generation vs training, async RL, reward models vs verifiers, reward hacking at scale | Lead | New idea |
| Interpretability | Probing, limits of attention maps, sparse autoencoders, circuits, what it can and cannot tell you | Lead | New idea |
| Building a foundation model end to end | Compute budget, data mix, ablation plan, eval suite, go/no-go checkpoints, team shape | Lead | New idea |

Positions, efficient attention and RAG are explained inside existing pages (transformer, inference optimization, the RAG case), but each is asked often enough to deserve a page of its own.

## Computer vision

CV is the thinnest track: 3 pages published against 19 topics. CNN architectures, augmentation and self-supervised learning are the most-asked gaps after the queued detection and segmentation pages.

| Topic | What it covers | Level | Status |
| --- | --- | --- | --- |
| Convolution and receptive field | Kernels, stride, padding, dilation, receptive field growth | Mid | Published |
| CNN architectures | ResNet, depthwise separable convs, MobileNet, EfficientNet, ConvNeXt; CNN vs ViT trade-offs | Mid | Published (`cnn-architectures`, 2026-12-31) |
| ViT patching | Patches to tokens, position embeddings, CLS token | Mid | Published |
| Data augmentation | Flips and crops, colour jitter, mixup, CutMix, mosaic, RandAugment, test-time augmentation | Mid | New idea |
| IoU and NMS | IoU variants, NMS, Soft-NMS | Mid | Published |
| Object detection | Two-stage, one-stage, anchors vs anchor-free, DETR | Mid | Published (`object-detection`, 2026-12-30) |
| Segmentation | Semantic, instance, panoptic; U-Net, Mask R-CNN, SAM; **high-resolution segmentation of very detailed objects (e.g. a tree with its leaves): tiling, boundary refinement, matting — owner's request** | Mid | Published (`segmentation`, 2026-12-31) |
| Keypoints and pose | Heatmap vs regression, top-down vs bottom-up, OKS metric | Mid | New idea |
| Contrastive learning and CLIP | InfoNCE, zero-shot classification, SigLIP | Senior | Published (`contrastive-clip`, 2026-12-30) |
| Self-supervised vision | SimCLR, MoCo, MAE, DINO/DINOv2/DINOv3, when pretrained features are enough | Senior | Published (`self-supervised-vision`, 2027-01-01; DINOv3 in depth) |
| Open-vocabulary and foundation models | Grounding DINO, OWL-ViT, SAM, using VLMs as detectors | Senior | New idea |
| Depth estimation | Monocular relative vs metric depth, stereo basics, Depth Anything | Senior | Later |
| Tracking | Tracking by detection, SORT/ByteTrack, re-identification, MOTA/HOTA | Senior | Later |
| Video understanding | Frame sampling, 3D convs, video transformers, temporal attention, cost of long video | Senior | New idea |
| OCR and document understanding | Text detection and recognition, layout models, OCR-free VLMs | Senior | New idea |
| 3D vision | Camera models and geometry, point clouds, NeRF, Gaussian splatting | Senior | New idea |
| CV on the edge | ONNX/TensorRT, INT8, pruning, latency budgets on phones and cameras | Senior | New idea |
| Multi-camera BEV perception | Bird’s-eye-view fusion, lifting 2D features to 3D, camera–lidar fusion, driving and robotics stacks | Lead | New idea |
| Vision foundation models at scale | Curating billion-image datasets, self-supervised pretraining at scale, evaluation suites, adapting one backbone to many products | Lead | New idea |

## Generative image and video models

The three published pages cover the core. What remains is mostly older model families that interviewers still use as warm-ups, plus evaluation.

| Topic | What it covers | Level | Status |
| --- | --- | --- | --- |
| Diffusion | DDPM, noise schedules, samplers, classifier-free guidance, latent diffusion | Mid | Published |
| Autoencoders and VAEs | Autoencoder vs VAE, ELBO, VQ-VAE, latent channels, reconstruction vs compression | Mid | Part of a page |
| GANs | Generator vs discriminator, mode collapse, StyleGAN, adversarial losses in distillation | Mid | New idea |
| DiT and flow matching | Transformer denoisers, rectified flow, MM-DiT | Senior | Published |
| Generative fine-tuning | LoRA, DreamBooth, ControlNet, adapters | Senior | Published |
| Autoregressive image generation | Image tokens, MaskGIT, unified text-and-image models | Senior | New idea |
| Fast sampling | Distillation, consistency models, LCM, adversarial diffusion distillation | Senior | Part of a page |
| Video generation | Temporal attention, video VAEs, consistency over time, compute cost | Senior | Published (`video-generation`, 2026-12-31) |
| Evaluating generative models | FID, CLIP score, GenEval, human preference models | Senior | Part of a page |
| Preference tuning for diffusion | Diffusion-DPO, DDPO, image reward models, reward hacking in images | Senior | Part of a page |
| Speech and audio | ASR (Whisper), TTS, audio tokens; only if roles you target need it | Senior | New idea |
| Training a text-to-image model at scale | Caption and re-caption pipelines, resolution stages, data filtering, compute budget, release evals | Lead | New idea |
| World models | Action-conditioned video prediction for robotics, driving and games; how they are trained and evaluated | Lead | New idea |

## ML systems and MLOps

This is the area with the least coverage and the one Senior and Lead interviews lean on most: almost everything here is a new idea.

| Topic | What it covers | Level | Status |
| --- | --- | --- | --- |
| GPU performance basics | Memory hierarchy, FLOPs vs bandwidth, roofline, MFU, why decode is memory-bound | Senior | Part of a page |
| Profiling and speed-ups | PyTorch profiler, data-loader bottlenecks, torch.compile, CUDA graphs, kernel fusion | Senior | New idea |
| Data pipelines and labelling | Data versioning, labelling workflows and QA, weak supervision, synthetic data, dataset cards | Senior | New idea |
| Training infrastructure | Experiment tracking, checkpointing and resuming, reproducibility, hyperparameter search | Senior | New idea |
| Model serving patterns | Batch vs online, latency budgets, autoscaling, model registry, canary and shadow deploys | Senior | Published (`model-serving`, 2026-12-31) |
| Monitoring and drift | Data and concept drift, feedback loops, alerts, when to retrain | Senior | Taken (Mac, 2026-12-31; one page with A/B testing: `monitoring-drift`) |
| A/B testing | Experiment design, sample size, guardrail metrics, novelty effects, offline-online gaps | Senior | Taken (Mac, 2026-12-31; a section of `monitoring-drift`) |
| Cost estimation | GPU-hours, cost per token or per image, VRAM sizing, build vs buy vs API | Lead | Part of a page |
| Privacy, licensing and responsible AI | PII handling, data and model licences, fairness checks, EU AI Act basics | Lead | New idea |
| Custom GPU kernels | Triton and CUDA basics, tiling and memory access, when writing a kernel pays off | Lead | New idea |
| Large-cluster operations | NVLink and InfiniBand, node failures, checkpointing at scale, goodput, job scheduling | Lead | New idea |
| GPU capacity planning | Reserved vs on-demand vs API, utilisation targets, NVIDIA vs AMD vs TPU, multi-region | Lead | New idea |

GPU basics and cost estimation already appear in the inference optimization page and the calculators.

## System design cases

Only one case exists. These eleven are the designs most often asked for CV and LLM roles. Each would follow the existing format: requirements, data, model, evaluation, serving, monitoring, iteration, with Mid/Senior/Lead notes at every stage. “All” means the case is asked at every level; “Lead” marks cases that are mostly asked of Lead candidates.

| Case | What it tests | Track | Level | Status |
| --- | --- | --- | --- | --- |
| RAG assistant over internal documents | Retrieval, chunking, evaluation, access control | LLM | All | Published |
| Customer-support agent with tools | Tool calling, guardrails, hand-off to humans, cost per conversation, evals | LLM | All | New idea |
| Code assistant / autocomplete | Latency budgets, context building, small vs large model, acceptance-rate metrics | LLM | All | New idea |
| Visual search (search by image) | Embeddings, ANN index, re-ranking, index updates, cold start | CV | All | New idea |
| Video analytics on edge cameras | Detection + tracking, edge vs cloud split, bandwidth, model updates in the field | CV | All | New idea |
| Document processing (invoices, forms) | OCR vs VLM, layout, field extraction, human review loop, accuracy targets | CV + LLM | All | New idea |
| Content moderation (images and text) | Multi-stage classifiers, precision/recall trade-off, appeals, adversarial users | CV + LLM | All | New idea |
| Text-to-image service | Serving diffusion at scale, GPU cost per image, safety filters, personalisation | Gen | All | New idea |
| Feed or product recommendations | Candidate generation + ranking, two-tower models, feedback loops, A/B tests | Core | All | New idea |
| Company-wide LLM gateway | Routing between vendors and in-house models, cost tracking, rate limits, safety, shared evals | LLM | Lead | New idea |
| Internal ML platform | Shared data, training, serving and monitoring for many teams; what to centralise and what to leave to teams | Core | Lead | New idea |

## Other interview rounds and Lead-level topics

Most interview loops include a maths or coding round and a behavioural round, and Lead loops add leadership questions. The site currently covers none of these directly.

| Topic | What it covers | Level | Status |
| --- | --- | --- | --- |
| Maths refresher | Probability, Bayes, common distributions, MLE vs MAP, linear algebra (eigenvectors, SVD), gradients of common functions | Mid | New idea |
| ML coding round | Write from scratch: k-means, logistic regression, a PyTorch training loop, a data loader, top-k sampling | Mid | Part of a page |
| Algorithms round | Arrays, hashing, heaps, graphs, two pointers; the LeetCode-style round many companies still run | Mid | New idea |
| Behavioural stories | STAR answers: a project you led, a failure, a conflict, a hard trade-off; adapted per level | Mid | New idea |
| Paper discussion and trends | How to read and present a paper, what changed in the last 18 months per area | Senior | Part of a page |
| Problem framing | Turning a business ask into an ML task, baselines first, success metrics, when not to use ML | Senior | New idea |
| Technical leadership | Roadmaps, build vs buy vs API, prioritising experiments, ML tech debt, risk | Lead | New idea |
| Leading people | Hiring and interviewing, mentoring, running an ML team, working with product and research | Lead | New idea |
| ML strategy and org design | Platform vs embedded teams, research vs product balance, measuring an ML team’s impact, betting on in-house vs vendor models | Lead | New idea |

The per-concept numpy drills cover part of the ML coding round, and each concept’s “recent trends” box covers part of the paper discussion. The `/mock-interview` skill could also run behavioural and leadership rounds.

## Suggested order after Batch 4

The map has 110 rows: 18 published, 16 part of a page, 8 queued, 3 later and 65 new ideas. 22 of them are Lead-level topics. My suggested order puts the most-asked gaps first, then the Senior/Lead systems material, then niche topics.

1. **Batch 5, most-asked gaps (Mid and Senior):** loss functions; classic ML and gradient boosting; debugging training; CNN architectures; LLM evaluation together with RAG evaluation; agents and tool use.
2. **Batch 6, systems (Senior):** model serving patterns; monitoring and drift; GPU performance basics; data splits, leakage and A/B testing; two cases: customer-support agent and visual search.
3. **Batch 7, deeper model topics (Senior):** RAG as its own page; positions and long context; efficient attention and new architectures; reasoning models; multimodal LLMs; self-supervised vision.
4. **Batch 8, Lead deep-dives:** building a foundation model end to end; training stability at scale; large-cluster operations; disaggregated and multi-model serving; RL infrastructure for LLMs; long context at scale; the LLM gateway case.
5. **Batch 9, CV breadth (Mid to Lead):** data augmentation; tracking; depth estimation; video understanding; open-vocabulary models; multi-camera BEV perception; video analytics case.
6. **Batch 10, beyond ML topics (Mid to Lead):** problem framing; technical leadership; leading people; ML strategy and org design; behavioural stories; maths refresher; ML coding round; internal ML platform case.
7. **As time allows:** every other New idea row. Start with regularisation, initialisation and imbalanced data (often asked at Mid), then the training and data infrastructure rows, then the remaining cases and niche topics such as GANs, OCR, 3D vision, interpretability and speech.

If you are targeting mainly CV or mainly LLM roles, swap Batch 7 and Batch 9 to match. If Lead roles are the main target, move Batch 8 up to follow Batch 5.
