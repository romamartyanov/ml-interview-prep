Read the brief first and follow it exactly: `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/docs/agent-briefs/concept.md`. Also read `docs/STYLE.md` and `docs/CONTENT_WORKFLOW.md` (especially the "Branches" section). The owner's rule is **quality over speed**: there is no deadline, so take the time you need. Today is 2026-12-31.

## Your task
- **Worktree:** `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/.worktrees/efficient-attention` (branch `concept/efficient-attention`).
- **Preview port:** 4372.
- **Build:** run `npx astro check` and then `VAULT_DIR=/nonexistent npx astro build --force`. Do not use `npm run build`; it regenerates the vault index. Do not change `src/data/vault-index.json`.
- **Commit as you go:** after each big piece (page text, visualisations, questions, drill, verification fixes), so little is lost if you are cut off by a usage limit. Do not push; the lead pushes.
- **Page settings:**
  - slug `efficient-attention`, track `llm`, `order: 17`, page `level: senior` (Senior page: cover the basics quickly, then go deep; see `src/content/concepts/llm/moe.yaml`);
  - title "Efficient attention and new architectures" (subtitle or summary may name FlashAttention, MLA, sparse and linear attention, Mamba, hybrids);
  - prereqs: `self-attention`, `transformer`;
  - related: `self-attention`, `transformer`, `kv-cache`, `inference-optimization`, `distributed-training`, `moe`, `quantization`;
  - question id prefix `ea-`; drill slug `flash-attention-numpy`.
- **The basics already exist. Do not repeat them; build on them and link them.** One-sentence summary plus a relative link; same track `../x/`; confirm every link resolves in `dist/`. **Read all of these first.** Your numbers must agree with them; report any disagreement in your report, and do not edit those pages.
  - `src/i18n/concepts/self-attention.yaml`:
    - `variants.body`: the MHA → MQA → GQA → MLA table with KV-cache sizes per token;
    - `cost.body`: O(n²) cost and memory;
    - `longctx.body`: the "we need 128k context" options list.
  - `src/i18n/concepts/inference-optimization.yaml` `kernels.body`: FlashAttention in one paragraph (tiles in SRAM, online softmax, exact, same FLOPs, FA-2/FA-3 one line each, Flash-Decoding / split-KV).
  - `src/i18n/concepts/transformer.yaml`:
    - `faster.intro` and `faster.body`: the "what each change saves" table, sliding window (Mistral W = 4,096; Gemma 3 5:1 local:global, window 1,024), and the long-context options from safest to most radical, which name SSMs, Mamba, hybrids and Jamba;
    - `position.body` and the RoPE section.
  - `src/i18n/concepts/kv-cache.yaml` `shrink.body` (MQA/GQA/MLA numbers for the 8B shape) and `src/i18n/concepts/distributed-training.yaml` (context / sequence parallelism, ring attention, Ulysses).
  - **Positions and long-context extension (RoPE scaling, PI, YaRN, ALiBi) are a separate future page. Do not cover them here;** link the transformer page's RoPE section in one sentence.
- Check the existing viz in `src/viz/self-attention/`, `src/viz/kv-cache/`, `src/viz/transformer/` and `src/viz/inference-optimization/` first. **Build something different**; do not duplicate a calculator that exists.
- **Another session writes other pages in parallel on another machine.** Touch only your own files and the shared files listed in the brief.

## Outline (Senior page; depth beyond the linked sections)
- **Idea in one minute:**
  - Two different problems: (1) the n × n attention matrix costs time and memory in training and prefill; (2) the KV cache grows with context and is read on every decode step.
  - The fixes split into:
    - "same maths, cheaper" (FlashAttention);
    - "smaller cache" (GQA/MLA, linked);
    - "attend to fewer tokens" (sliding window, sparse);
    - "no growing cache at all" (linear attention, SSMs);
    - mixes of these (hybrids).
  - A map of the page and a table: method → exact or not → what it saves (FLOPs, HBM traffic, cache) → main risk.
- **FlashAttention in depth** (from the papers):
  - **The online-softmax derivation:**
    - running max m and sum ℓ;
    - rescaling the partial output when the max changes;
    - why the result is exact.
  - **Tiling:**
    - which loop is outer in FA-1 vs FA-2;
    - block sizes vs SRAM size.
  - **IO complexity**, the paper's Θ(N²d²/M) HBM accesses vs Θ(Nd + N²) for standard attention, explained in plain words.
  - **The backward pass** recomputes attention from Q, K, V and the saved softmax statistics instead of storing the n × n matrix (a trade of FLOPs for memory).
  - **FlashAttention-2:**
    - fewer non-matmul FLOPs;
    - parallelism over the sequence;
    - work split between warps.
  - **FlashAttention-3** (Hopper):
    - asynchrony / warp specialisation;
    - interleaving matmul and softmax;
    - FP8 with incoherent processing.
    - Give the claimed utilisation or TFLOPs only with the paper's setting.
  - If an official source for a Blackwell version (FlashAttention-4) or cuDNN attention exists and you open it, one sentence; otherwise skip.
  - Masks and variable lengths: causal block skipping, which halves the work; packed sequences (varlen); sliding-window support.
  - What FlashAttention does **not** fix: quadratic FLOPs, and the KV cache at decode.
- **MLA in depth** (DeepSeek-V2 report, and V3 for the shapes):
  - low-rank joint KV compression into a latent c_KV;
  - absorbing W_UK into the query and W_UV into the output at inference, so attention runs on the latent;
  - why RoPE breaks absorption, and the decoupled RoPE key (d_R);
  - cache per token per layer, (d_c + d_R) elements, compared with GQA for a stated shape: use the reports' numbers (DeepSeek-V2/V3: d_c = 512, d_R = 64; check them) and agree with the self-attention table;
  - compute vs memory trade at decode (more FLOPs per cached byte, which suits memory-bound decode);
  - training-time view (no absorption).
  - One sentence on converting GQA models to MLA (e.g. TransMLA, or "Towards Economical Inference" / MHA2MLA) only if you open the paper.
- **Sparse and local attention:**
  - sliding window (linked) and what limits it: the receptive field grows with depth, and information must hop;
  - attention sinks (StreamingLLM, Xiao et al. 2023): why the first tokens soak up attention, and keeping them in the cache;
  - fixed patterns (Longformer, BigBird: local + global + random);
  - learned / dynamic sparsity in recent LLMs: Native Sparse Attention (NSA, DeepSeek 2025: compression + selection + sliding branches, hardware-aligned), MoBA (Moonshot 2025), and DeepSeek Sparse Attention in DeepSeek-V3.2 (lightning indexer + top-k selection). Only what the papers or official reports say; give settings for any speed-up.
  - Training vs inference sparsity; why sparse kernels need block structure to be fast on GPUs.
- **Linear attention:**
  - the kernel trick: softmax(QKᵀ)V → φ(Q)(φ(K)ᵀV), with cost O(n d²) instead of O(n² d) (Katharopoulos et al. 2020, "Transformers are RNNs");
  - the causal recurrent form: state S_t = S_{t−1} + φ(k_t)v_tᵀ, output o_t = φ(q_t)ᵀS_t (with a normaliser if used);
  - constant memory at decode;
  - why quality lags: a fixed-size d × d state, no sharp softmax selection;
  - the fixes, each from its paper:
    - decay / gating (RetNet; Gated Linear Attention, Yang et al. 2023);
    - the delta rule (DeltaNet; Gated DeltaNet, Yang et al. 2024/2025), which overwrites instead of only adding;
  - chunkwise-parallel training (intra-chunk quadratic, inter-chunk recurrent).
- **State-space models:**
  - S4 in two sentences;
  - Mamba (Gu & Dao 2023): selective SSM where Δ, B, C depend on the input; a hardware-aware parallel scan; constant-size state at decode;
  - Mamba-2 (Dao & Gu 2024): structured state-space duality, the link to linear attention, bigger state;
  - what "recurrent state" means for serving: no KV cache, but a state per sequence; prefix caching and branching are harder.
- **RWKV, xLSTM, Hyena** (owner's addition, 2026-12-31, sent to the writer mid-run):
  - RWKV: time-mixing / channel-mixing, its relation to linear attention with decay; RWKV-6 "Finch" (data-dependent decay) and RWKV-7 "Goose" (generalised delta rule), as the papers state them;
  - xLSTM (Beck et al. 2024): sLSTM vs mLSTM (matrix memory, covariance update, exponential gating), mLSTM vs linear attention;
  - Hyena (Poli et al. 2023): implicit long convolutions + data-controlled gating, O(n log n) via FFT;
  - fold them into the page's method table; one or two questions; a paragraph or two each;
  - looped / recurrent-depth transformers are a separate future page (TOPIC_MAP): at most one sentence here.
- **The recall problem and hybrids:**
  - Evidence that fixed-state models are weaker at associative recall and copying: Zoology (Arora et al. 2023, MQAR) and "Repeat After Me" (Jelassi et al. 2024). State the findings as the papers do.
  - Hybrids, each with the ratio of attention to other layers as its report gives it:
    - Jamba (AI21);
    - Samba (Microsoft);
    - Nemotron-H (NVIDIA);
    - MiniMax-01 (lightning attention);
    - Qwen3-Next (Gated DeltaNet + gated attention);
    - Kimi Linear;
    - any others only if you open the report.
  - **Lead:** when a hybrid is worth it (long contexts, high concurrency, own pretraining), and its costs: kernel and engine support (vLLM / SGLang support for hybrid state, only if official docs say so), quantization and speculative-decoding support lag, and long-context evals that stress exact recall (RULER, needle tests are not enough; link `llm-evaluation` if it covers these).
- **Choosing (Lead decision block):**
  - for a given product (context length, concurrency, latency target, own model vs open weights), which levers to pull and in what order;
  - a worked memory example: KV cache vs SSM state for a stated model shape at 128k context and N users, with every assumption stated;
  - agree with the kv-cache page's formulas.
- **Code:**
  - a short, readable online-softmax / tiled attention in numpy or PyTorch, plus `F.scaled_dot_product_attention` backend selection in PyTorch (only what the official docs say: `torch.nn.attention.sdpa_kernel`, `SDPBackend`);
  - a linear-attention recurrence in a few lines.
- **Traps:** 6–8. For example:
  - "FlashAttention is approximate" / "FlashAttention reduces FLOPs" (linked pages say this; add a new angle rather than repeat);
  - "FlashAttention shrinks the KV cache";
  - "linear attention is just faster attention with the same quality";
  - "Mamba has no memory cost";
  - "MLA stores less, so decode does fewer FLOPs";
  - "sliding window means the model cannot use tokens beyond W";
  - "a sparse pattern always speeds up wall-clock time";
  - "needle-in-a-haystack passing proves long-context recall".

## Visualisations (`src/viz/efficient-attention/`)
Two, with the maths in `logic.ts` and unit-tested.

**1. FlashAttention tile stepper (`FlashTiles`)**
- A small example (e.g. 8 queries × 8 keys, d = 4, seeded) with block size Br/Bc selectable (2 or 4).
- Step through the tiles: show which Q block and K/V block are in "SRAM", and the running max m, sum ℓ and partial output O for one highlighted query row, with the rescaling when m changes.
- Counters for HBM reads/writes, naive vs tiled, using the paper's model or a stated simple model.
- A causal toggle that skips fully masked tiles.
- At the end, show that the tiled output equals naive softmax attention (max abs difference ≈ 1e-16).
- `?step=N` for screenshots and the fact-checker.

**2. Architecture memory and compute planner (`ArchPlanner`)**
- Inputs: model shape presets (stated, e.g. a Llama-3-8B-like GQA shape, a DeepSeek-V3 MLA shape, a hybrid with a 1-in-k attention ratio), context length, concurrent sequences, dtype.
- Output:
  - per-sequence and total memory for the KV cache vs the recurrent state;
  - prefill attention FLOPs (quadratic part) vs linear-layer FLOPs;
  - decode bytes read per token;
  - for MHA, GQA, MLA, sliding window (W), linear/SSM, and hybrid.
- A chart vs context length (log axis) showing where each one crosses a GPU memory line.
- Captions must state assumptions and must not claim quality.
- Tests: GQA cache matches the kv-cache page's numbers for the same shape; MLA = (d_c + d_R) × layers × bytes; sliding window caps at W; SSM state is constant in n; hybrid = weighted mix; FLOP formulas against hand values.

## Drill `flash-attention-numpy` (Senior, 30 min)
- `online_softmax(x_blocks)`: streaming max and sum over a list of 1-D blocks; returns the softmax of their concatenation. State the exact contract.
- `flash_attention(Q, K, V, block, causal)`: tiled forward with running m, ℓ, O. Must equal naive attention to 1e-10. Explain the scaling 1/√d, and state how a fully masked row is handled (not possible with causal and square shapes; say so).
- `sliding_window_mask(n, w)`: boolean mask, causal, window w including the token itself; state it exactly.
- `linear_attention_parallel(Q, K, V, causal)` and `linear_attention_recurrent(Q, K, V)` with φ(x) = elu(x) + 1 and the normaliser; the two must agree.
- `kv_bytes_per_token(kind, ...)`: for "mha", "gqa", "mla" (d_c + d_R), with numbers matching the self-attention table.
- Hidden tests:
  - hand examples;
  - flash vs naive for random shapes, block sizes that do not divide n, and causal;
  - online softmax with very large logits (no overflow);
  - parallel vs recurrent linear attention;
  - cache numbers.
- The starter must fail all tests; the solution must pass under Pyodide.

## Crash course
- Add an `efficient-attention` entry to `src/i18n/crash.yaml` (same format as the existing entries, en + ru).
- Append `"efficient-attention"` to `ORDER` in `src/pages/[lang]/crash.astro`.
- These are shared files: touch only your entry and that one line.

## Report back
- Report as the brief says.
- Include a full list of every fact or number you are not fully sure about. A separate fact-checker will verify each against primary sources later.
- All paper and report claims (FlashAttention 1/2/3, DeepSeek-V2/V3/V3.2, NSA, MoBA, StreamingLLM, Longformer, BigBird, Katharopoulos et al., RetNet, GLA, DeltaNet / Gated DeltaNet, S4, Mamba, Mamba-2, Zoology, Repeat After Me, Jamba, Samba, Nemotron-H, MiniMax-01, Qwen3-Next, Kimi Linear) and library facts (PyTorch SDPA, vLLM/SGLang) must come from papers, reports, official model cards or official docs you actually opened. List each with its URL.
