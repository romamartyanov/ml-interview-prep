Read the brief first and follow it exactly: `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/docs/agent-briefs/concept.md`. Also read `docs/STYLE.md` and `docs/CONTENT_WORKFLOW.md` (especially the "Branches" section). The owner's rule is **quality over speed**: there is no deadline, so take the time you need. Today is 2026-12-31.

## Your task
- **Worktree:** `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/.worktrees/self-supervised-vision` (branch `concept/self-supervised-vision`).
- **Preview port:** 4373.
- **Build:** run `npx astro check` and then `VAULT_DIR=/nonexistent npx astro build --force`. Do not use `npm run build`; it regenerates the vault index. Do not change `src/data/vault-index.json`.
- **Commit as you go:** after each big piece (page text, visualisations, questions, drill, verification fixes), so little is lost if you are cut off by a usage limit. Do not push; the lead pushes.
- **Page settings:**
  - slug `self-supervised-vision`, track `cv`, `order: 42`, page `level: senior` (Senior page: cover the basics quickly, then go deep; see `src/content/concepts/llm/moe.yaml`);
  - title "Self-supervised vision: from SimCLR to DINOv3";
  - prereqs: `vit-patching`, `contrastive-clip`;
  - related: `vit-patching`, `contrastive-clip`, `cnn-architectures`, `segmentation`, `object-detection`, `distillation`, `multimodal-llms`;
  - question id prefix `ssl-`; drill slug `ssl-numpy`.
- **Owner's request: DINOv3 must be covered in depth** (Siméoni et al., Meta, 2025; paper on arXiv and the official Meta AI blog / GitHub `facebookresearch/dinov3`). Cover:
  - what changed vs DINOv2;
  - the scale (model size, dataset size and how it was curated);
  - **Gram anchoring**: the problem it fixes, the degradation of dense, patch-level features during long training, and how it works;
  - the high-resolution adaptation step;
  - the distilled model family (sizes, ConvNeXt variants);
  - the satellite / remote-sensing model;
  - text alignment (dino.txt) if the paper describes it;
  - the licence, from the official repo or model card: what it allows;
  - which benchmarks it reports, and against what (state the comparisons exactly as the paper gives them; no "beats everything").
  - At least two questions must be about DINOv3 (one Senior, one Lead).
- **The basics already exist. Do not repeat them; build on them and link them.** One-sentence summary plus a relative link; same track `../x/`, other tracks `../../llm/x/`; confirm links resolve in `dist/`. **Read all of these first.** Your numbers must agree with them; report any disagreement, and do not edit those pages.
  - `src/i18n/concepts/vit-patching.yaml`:
    - `pretrain.body`: MAE (75% masking), DINO/DINOv2 (self-distillation, EMA teacher, iBOT objective, curated data, 14-px patches), CLIP vs DINOv2 rule of thumb;
    - `registers.body`: register tokens;
    - `dense.body`, `backbone.body`.
  - `src/i18n/concepts/contrastive-clip.yaml`:
    - InfoNCE;
    - `family.body`: SimCLR / MoCo / CLIP / LiT / CoCa / FILIP table;
    - `batch.body`: the MoCo queue;
    - `adapt.body`: frozen / linear probe / fine-tune.
  - `src/i18n/concepts/cnn-architectures.yaml`: ConvNeXt V2 / FCMAE mention and the adaptation advice.
  - `src/i18n/concepts/segmentation.yaml`: SAM's MAE-pretrained encoder.
  - `src/i18n/concepts/distillation.yaml`: knowledge distillation; DINO is self-distillation, and DINOv2/v3 distil big into small.
- The `infonce-numpy` drill exists; **do not duplicate InfoNCE** in your drill. Check `src/viz/contrastive-clip/` and `src/viz/vit-patching/` and build different viz.
- **Another session writes other pages in parallel on another machine.** Touch only your own files and the shared files listed in the brief.

## Outline (Senior page)
- **Idea in one minute:**
  - Labels are expensive, images are cheap.
  - Learn features by a pretext task, then reuse them frozen or fine-tuned.
  - The families on one map:
    - contrastive (link);
    - negative-free / self-distillation;
    - redundancy reduction;
    - masked image modelling;
    - latent prediction (JEPA).
  - What each is good at: global vs dense features, frozen vs fine-tuned.
  - When you would use self-supervised features in a product.
- **Collapse, the central problem:**
  - Complete collapse (every image gives the same vector) and dimensional collapse (features span few dimensions).
  - How each family avoids it:
    - negatives (link);
    - predictor + stop-gradient + EMA (BYOL, Grill et al. 2020; SimSiam, Chen & He 2021, which showed stop-gradient is the key);
    - variance / covariance terms (Barlow Twins, Zbontar et al. 2021; VICReg, Bardes et al. 2022);
    - centering + sharpening (DINO);
    - reconstruction targets (MAE).
  - How to detect it in training: per-dimension std of the embeddings, effective rank (e.g. RankMe, Garrido et al. 2023, if you open it), k-NN accuracy on a small labelled set.
- **Self-distillation in depth: DINO → iBOT → DINOv2** (from the papers):
  - DINO: student/teacher with the same architecture, EMA teacher, multi-crop (2 global + several local crops), teacher centering and sharpening (temperatures), the cross-entropy between distributions over K prototypes; emergent attention maps that segment objects.
  - iBOT: masked patch tokens predicted with a self-distillation target.
  - DINOv2:
    - LVD-142M curation by retrieval against curated sets;
    - the KoLeo regulariser;
    - Sinkhorn-Knopp centering;
    - high-resolution phase at the end;
    - the ViT-g model distilled into smaller ones.
    - Give numbers as the paper does.
- **DINOv3 in depth:** the owner's request above, as a full section. Cover the scale-up problems and the fixes in the paper's own terms. Close with a short "what DINOv3 changes for a practitioner" paragraph: which checkpoint for which task, frozen backbone + light heads, high-res dense features.
- **Masked image modelling:**
  - BEiT (discrete tokens), MAE (pixels, high mask ratio, asymmetric encoder; link, do not repeat), SimMIM, data2vec (latent targets);
  - why MIM features need fine-tuning or a better probe, while self-distillation features work frozen.
- **Latent prediction:** I-JEPA (Assran et al. 2023) and V-JEPA / V-JEPA 2 (Meta) in a paragraph. Predicting representations, not pixels. Only what the papers say.
- **Language-free vs language-supervised at scale:**
  - Web-SSL ("Scaling Language-Free Visual Representation Learning", Fan et al. 2025), if you open it;
  - CLIP/SigLIP vs DINO features for VLMs, OCR and dense tasks (link multimodal-llms and contrastive-clip);
  - state the findings with their settings.
- **Evaluation:**
  - linear probe, k-NN (the DINO weighted k-NN with temperature), full fine-tuning, low-shot;
  - dense probes: linear segmentation on ADE20K, depth on NYUv2, keypoint correspondence, video tracking (DAVIS);
  - why protocols differ between papers (resolution, crops, head type), so numbers are not comparable across papers.
- **Using it in production (Senior):**
  - frozen backbone + small heads for many tasks;
  - patch features for retrieval, anomaly detection, few-shot segmentation;
  - continued self-supervised pretraining on your own unlabelled domain images (medical, satellite, industrial): when it pays, rough compute, risks;
  - feature caching;
  - resolution and patch size (link vit-patching);
  - registers (link).
- **Lead blocks:**
  - **Build vs reuse:** use DINOv3 / DINOv2 / SigLIP as is; continue pretraining; train from scratch. Cost, data, licence, and team.
  - **Data curation at scale:** the DINOv2 and DINOv3 curation pipelines, as the papers give them. Deduplication against eval sets (link data-splits-leakage if useful).
  - **An eval suite before choosing a backbone.**
- **Code:**
  - loading a DINOv2/DINOv3 backbone and extracting CLS and patch features (only the official repo's or Hugging Face's documented API, with model ids as officially published);
  - a linear-probe sketch.
- **Traps:** 6–8. For example:
  - "self-supervised means no labels anywhere" (evaluation and heads need them);
  - "bigger batch always helps BYOL/DINO like SimCLR";
  - "MAE features are good frozen";
  - "low training loss means good features" (collapse);
  - "DINO is knowledge distillation from a bigger pretrained teacher" (the teacher is an EMA of the student; distillation into smaller models is a separate step);
  - "linear-probe numbers from two papers are comparable";
  - "CLIP features are always better because they know language".

## Visualisations (`src/viz/self-supervised-vision/`)
Two, with the maths in `logic.ts` and unit-tested. Toy, seeded, clearly labelled as illustrations.

**1. Collapse lab (`CollapseLab`)**
- A small toy dataset, e.g. points from a few clusters in a higher-dimensional space with "augmentations" as small noise.
- A tiny linear or two-layer encoder trained by plain gradient descent in `logic.ts` with different objectives:
  - positives only (it collapses);
  - positives + VICReg-style variance/covariance terms;
  - BYOL/SimSiam-style predictor + stop-gradient;
  - optionally contrastive with negatives.
- Show a 2-D projection of the embeddings over steps, plus two collapse meters: mean per-dimension std, and effective rank (exp of the entropy of the normalised singular values).
- `?step=N` steps through: no regulariser → collapse; add variance → spread; add covariance → decorrelated; stop-grad + predictor.
- Captions must not claim more than the toy shows. Note that BYOL's non-collapse is empirical, and that the theory is partial (cite what you open).

**2. DINO centering and sharpening lab (`DinoHeadLab`)**
- A toy teacher output over K prototypes (e.g. K = 16) for a batch of seeded "images" over many steps.
- Sliders: teacher temperature, student temperature, center momentum, centering on/off, sharpening on/off.
- Shows:
  - the teacher's mean output distribution;
  - the per-sample entropy and the batch-mean entropy;
  - the failure modes: without centering, one prototype dominates; without sharpening, the output goes uniform.
- State which formulas follow the DINO paper (center c ← m·c + (1 − m)·mean(teacher logits), teacher softmax((t − c)/τ_t)) and their default values as the paper or official code gives them.
- Tests check the formulas and the failure-mode metrics.

## Drill `ssl-numpy` (Senior, 30 min)
- `dino_loss(student_logits, teacher_logits, center, tau_s, tau_t)`: cross-entropy H(teacher, student) averaged over pairs of different views. State the exact view-pairing rule (as in the DINO code: skip the same view).
- `update_center(center, teacher_logits, m)` and `ema_update(teacher, student, m)` (dicts or arrays).
- `vicreg_loss(z_a, z_b, lam, mu, nu, eps, gamma)`: invariance + variance (hinge on std, with ε) + covariance (off-diagonal squared / d). Use the paper's definitions and default coefficients; state them.
- `random_masking(n_patches, ratio, rng)`: MAE-style keep/mask indices and the restore order (the `ids_restore` argsort trick).
- `effective_rank(Z)`: exp of the entropy of the normalised singular values (state it, with ε).
- `knn_predict(train_feats, train_labels, test_feats, k, T, n_classes)`: cosine similarity, top-k, weights exp(sim / T), as in DINO's k-NN eval; state the tie rule.
- Hidden tests:
  - hand examples;
  - DINO loss on identical distributions vs entropy;
  - a VICReg variance term of 0 when std ≥ γ;
  - masking keeps exactly round or floor(n(1 − ratio)) (state which);
  - restoring the order is the inverse;
  - effective rank of an identity matrix = d, of a rank-1 matrix ≈ 1;
  - k-NN on separable clusters.

## Crash course
- Add a `self-supervised-vision` entry to `src/i18n/crash.yaml` (same format as the existing entries, en + ru).
- Append `"self-supervised-vision"` to `ORDER` in `src/pages/[lang]/crash.astro`.
- These are shared files: touch only your entry and that one line.

## Report back
- Report as the brief says.
- Include a full list of every fact or number you are not fully sure about. A separate fact-checker will verify each against primary sources later.
- All paper claims (SimCLR, MoCo, BYOL, SimSiam, Barlow Twins, VICReg, DINO, iBOT, DINOv2, DINOv3, BEiT, MAE, SimMIM, data2vec, I-JEPA, V-JEPA, Web-SSL, RankMe, registers) and product / licence facts must come from papers, official repos, model cards or official blog posts you actually opened. List each with its URL.
