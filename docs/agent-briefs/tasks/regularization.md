Read the brief first and follow it exactly: `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/docs/agent-briefs/concept.md`. Also read `docs/STYLE.md` and `docs/CONTENT_WORKFLOW.md` (especially the "Branches" section). The owner's rule is **quality over speed**: there is no deadline, so take the time you need. Today is 2026-12-31.

## Your task
- **Worktree:** `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/.worktrees/regularization` (branch `concept/regularization`).
- **Preview port:** 4367.
- **Build:** run `npx astro check` and then `VAULT_DIR=/nonexistent npx astro build --force`. Do not use `npm run build`; it regenerates the vault index. Do not change `src/data/vault-index.json`.
- **Commit as you go:** after each big piece (page text, visualisations, questions, drill, verification fixes), so little is lost if you are cut off by a usage limit. Do not push; the lead pushes.
- **Page settings:**
  - slug `regularization`, track `core`, `order: 22`, page `level: mid` (Mid page with Senior and Lead depth-gated blocks, like `normalization`; see how `level` is set in `src/content/concepts/core/debugging-training.yaml`);
  - title "Regularisation in deep learning" (British spelling in the text, as on the classic-ml page);
  - prereqs: `classic-ml`;
  - related: `classic-ml`, `optimizers`, `normalization`, `loss-functions`, `training-eval`, `debugging-training`;
  - question id prefix `reg-`; drill slug `regularization-numpy`.
- **Link to these instead of repeating them** (one-sentence summary plus a relative link; same track `../x/`, other tracks `../../llm/x/`, `../../cv/x/`; confirm every link resolves in `dist/`):
  - `src/i18n/concepts/classic-ml.yaml`: bias–variance, overfitting, L2/L1/elastic net for linear models, and its note on double descent. Your double-descent section must agree with that note. If you find it wrong, report it; do not edit it.
  - `src/i18n/concepts/optimizers.yaml`: the AdamW section (L2 vs decoupled weight decay). Give the short version and link it; check that your numbers and wording agree.
  - `src/i18n/concepts/training-eval.yaml`: early stopping and checkpoint selection.
  - `src/i18n/concepts/loss-functions.yaml`: label smoothing.
  - `src/i18n/concepts/normalization.yaml`: BatchNorm's train/eval behaviour.
  - `src/i18n/concepts/debugging-training.yaml`: "validation loss below training loss" (dropout and augmentation) and the eval/train-mode bugs.
  - `src/i18n/concepts/lora.yaml` (llm) and `fine-tuning.yaml` (llm), where they mention LoRA dropout or fine-tuning regularisation.
- **Another session writes other pages in parallel on another machine.** Touch only your own files and the shared files listed in the brief.

## Outline (Mid basics in full, then Senior and Lead blocks)
- **Idea in one minute:**
  - Overfitting means the model learns noise and details of the training set that do not carry over. Link classic-ml for bias–variance.
  - Regularisation is anything that lowers the validation error without needing more real data:
    - constraints on the weights (weight decay);
    - noise during training (dropout, augmentation, mixup);
    - softer targets (label smoothing);
    - stopping early;
    - and, most of all, more and better data.
  - Each lever has a cost.
- **How to see overfitting:** the train/val gap, curves over epochs, and what each regulariser does to the two curves.
- **The math (Mid):**
  - **L2 penalty:** loss + (λ/2)‖w‖², gradient + λw. For plain SGD this equals multiplying the weights by (1 − ηλ) each step: show it in one line.
  - **Why it differs for Adam,** briefly with the link: Loshchilov & Hutter, "Decoupled Weight Decay Regularization".
  - **Dropout:** Bernoulli masks with keep probability 1 − p. Inverted dropout scales by 1/(1 − p) at training time, so inference needs no change; show why the expectation is preserved. Cover the ensemble view and the noise view (Srivastava et al. 2014, JMLR; check the paper's wording and its p values, e.g. 0.5 for hidden units and lower for inputs). Note that PyTorch's `p` is the drop probability.
  - **Label smoothing:** a one-line formula with ε, and the link to loss-functions.
  - **Mixup** (Zhang et al., ICLR 2018): λ ~ Beta(α, α) mixes both the inputs and the labels. **CutMix** (Yun et al., ICCV 2019). Check the formulas and the typical α from the papers.
  - **Early stopping:** with patience; link training-eval.
- **Data augmentation (Mid core, Senior depth):**
  - label-preserving transforms;
  - what breaks labels (a flipped "6"/"9", flipped text, colour jitter when colour is the label, crops that cut the object);
  - test-time augmentation in one sentence;
  - the CV recipes: RandAugment (Cubuk et al. 2020), TrivialAugment, AutoAugment. One line each, from the papers;
  - text: back-translation, token masking. Only sure facts.
- **Senior blocks:**
  - **Weight decay in practice:**
    - which parameters to exclude (biases, norm gains, often embeddings); give a real code example, e.g. param groups in PyTorch, and cite a real codebase you opened, such as nanoGPT's `configure_optimizers` or timm's `param_groups_weight_decay`;
    - typical values for AdamW (e.g. 0.01–0.1), only with a source such as a paper's hyperparameter table;
    - the interaction with normalization: scale-invariant weights, so weight decay acts on the effective learning rate (van Laarhoven 2017, "L2 Regularization versus Batch and Weight Normalization"; check what it says).
  - **Dropout in modern architectures:**
    - stochastic depth / DropPath (Huang et al. 2016), used in ViT/DeiT/ConvNeXt training recipes; check a recipe you open;
    - many large LLM pretraining runs use little or no dropout. State this only for models where a paper or config says so, e.g. a config with `attention_dropout: 0.0` / `hidden_dropout`, or a paper's statement;
    - dropout in fine-tuning (LoRA dropout, a link);
    - the dropout × BatchNorm "variance shift" (Li et al., CVPR 2019) and where to put dropout.
  - **Implicit regularisation:** SGD noise and batch size, and early stopping as a constraint on the distance from the initial weights. Keep it careful and only state what the sources say.
  - **Double descent and grokking:**
    - Belkin et al. 2019 (PNAS); Nakkiran et al. 2019, "Deep Double Descent": model-wise, epoch-wise and sample-wise;
    - why the peak sits near the interpolation threshold, and how tuned regularisation can reduce the peak (check what Nakkiran et al. show about optimal regularisation, e.g. a follow-up "Optimal Regularization Can Mitigate Double Descent", Nakkiran et al. 2020);
    - grokking (Power et al. 2022) in two sentences, only what the paper says (weight decay's role).
  - **EMA of weights / SWA** as a regulariser-like averaging. One paragraph; link training-eval if it covers EMA.
  - **Debugging:** "regularisation does not help", e.g. train and val are both bad (underfitting, so remove regularisation), or the gap comes from distribution shift, not overfitting.
- **Lead blocks:**
  - **Strategy by data regime:**
    - pretraining on huge data, about one epoch: little explicit regularisation, data dedup and quality matter most;
    - fine-tuning on small data: strong augmentation, early stopping, parameter-efficient methods as a constraint, lower LR;
    - small tabular-like data: a link to gradient boosting is fine.
  - **Tuning budget:** which regularisation knobs matter most and how to sweep them (log-scale weight decay, joint with the LR); keep it sourced or labelled as a rule of thumb.
  - **Data vs regularisers:** when to spend money on labels instead, with a worked cost comparison clearly labelled as an assumption.
  - **Distribution shift:** regularisation is not a fix for shift; monitoring.
- **Traps:** 5–7. For example:
  - "dropout is on at inference";
  - "L2 and weight decay are the same in Adam";
  - "more regularisation is always safer";
  - "an augmentation that changes the label";
  - "early stopping on the test set";
  - "validation loss below training loss means leakage" (link debugging-training);
  - "weight decay on LayerNorm gains and biases is harmless".

## Visualisations (`src/viz/regularization/`)
Two, with honest toy data and the maths tested in `logic.ts`.

**1. Overfitting lab**
- Real training in the browser: a small MLP (e.g. 1 → 32 → 32 → 1, tanh or ReLU) on ~15–30 seeded noisy points from a smooth 1D function, with a held-out validation set.
- Controls: training-set size, noise, weight decay (L2 or decoupled; your choice, stated), dropout p, Gaussian input-noise augmentation, and an early-stopping toggle with patience.
- Shows:
  - the fitted curve over the data;
  - train and validation loss over epochs, with the early-stopping point marked;
  - a stat row with the final train/val loss and the gap.
- Must stay responsive: train in small chunks per animation frame or precompute on change, with a deterministic seed.
- Step-through or presets ("overfit", "weight decay", "dropout", "early stopping", "more data") that support `?step=N`.

**2. Double descent**
- Random-features regression: n ≈ 30–60 training points, p random ReLU or Fourier features swept from 1 to about 5n, fitted by minimum-norm least squares (for p > n use the n × n system, or ridge with a tiny λ) and by ridge with a tuned λ.
- Plot test error against p, averaged over a few seeds: the peak near p = n with min-norm, and how ridge flattens it. Mark the interpolation threshold.
- Say clearly that this is a toy linear model, following Belkin et al. / Nakkiran et al.; check that the shape is what the papers describe.
- Tests:
  - inverted-dropout expectation (Monte Carlo average ≈ input);
  - L2 gradient vs decoupled-decay equivalence for SGD (same update for η·λ);
  - the MLP gradient against finite differences;
  - early stopping picks the epoch with minimum validation loss under patience;
  - min-norm solution interpolates the training data when p ≥ n (train error ≈ 0);
  - test error at p ≈ n is higher than at p = n/2 and at p = 5n on the averaged seeds;
  - ridge lowers the peak.

## Drill `regularization-numpy` (Mid, 25–30 min)
- `dropout_forward(x, p, rng, train=True)`: returns `(out, mask)`, inverted dropout, identity when `train=False`, with `p` the drop probability.
- `dropout_backward(dout, mask, p)`.
- `sgd_step_l2(w, grad, lr, lam)` and `adamw_step(...)`, or simpler: `sgd_step_l2` vs `sgd_step_decoupled`, showing they match for SGD. Your choice; make it teachable and state it.
- `label_smoothing_targets(y, n_classes, eps)` and the smoothed cross-entropy. Check the convention against PyTorch's `label_smoothing` (ε/K spread over all classes, including the true one) and state it.
- `mixup_batch(x, y_onehot, lam, perm)`.
- `early_stopping_epoch(val_losses, patience)`: returns the best epoch and the stop epoch. State the convention exactly.
- Hidden tests:
  - hand examples;
  - the dropout expectation and mask reuse in backward;
  - train=False is the identity;
  - label smoothing rows sum to 1 and match PyTorch's convention (state the numbers);
  - mixup with lam = 1 is the identity;
  - early-stopping edge cases (ties go to the earliest; never improves).

## Crash course
- Add a `regularization` entry to `src/i18n/crash.yaml` (same format as the existing entries, en + ru).
- Append `"regularization"` to `ORDER` in `src/pages/[lang]/crash.astro`.
- These are shared files: touch only your entry and that one line.

## Report back
- Report as the brief says.
- Include a full list of every fact or number you are not fully sure about. A separate fact-checker will verify each against primary sources later.
- Paper claims (Srivastava, Loshchilov & Hutter, mixup, CutMix, RandAugment, TrivialAugment, stochastic depth, Li et al. variance shift, van Laarhoven, Belkin, Nakkiran, grokking), library behaviour (PyTorch dropout and label_smoothing, AdamW defaults) and model configs must come from papers, docs or code you actually opened or ran. List each with its URL.
