Read the brief first and follow it exactly: `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/docs/agent-briefs/concept.md`. Also read `docs/STYLE.md` and `docs/CONTENT_WORKFLOW.md` (especially the "Branches" section). The owner's rule is **quality over speed**: there is no deadline, so take the time you need. Today is 2026-12-31.

## Your task
- **Worktree:** `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/.worktrees/monitoring-drift` (branch `concept/monitoring-drift`).
- **Preview port:** 4374.
- **Build:** run `npx astro check` and then `VAULT_DIR=/nonexistent npx astro build --force`. Do not use `npm run build`; it regenerates the vault index. Do not change `src/data/vault-index.json`.
- **Commit as you go:** after each big piece (page text, visualisations, questions, drill, verification fixes), so little is lost if you are cut off by a usage limit. Do not push; the lead pushes.
- **Page settings:**
  - slug `monitoring-drift`, track `core`, `order: 62`, page `level: senior` (Senior page: cover the basics quickly, then go deep; see `src/content/concepts/llm/moe.yaml`);
  - title "Monitoring, drift and A/B tests";
  - prereqs: `model-serving`, `metrics`;
  - related: `model-serving`, `metrics`, `data-splits-leakage`, `llm-evaluation`, `training-eval`, `rag`;
  - question id prefix `mon-`; drill slug `drift-ab-numpy`.
- **Scope:**
  - monitoring models in production;
  - kinds of shift and drift, and detecting them;
  - estimating quality without labels;
  - alerting;
  - retraining policy;
  - **online controlled experiments (A/B tests) as a full Senior section**: design, sample size, the main pitfalls, variance reduction.
  - Both `model-serving` ("A separate page on monitoring and drift is planned") and `data-splits-leakage` ("a page on online experiments is planned") point to this page. The lead will replace those sentences with links after publishing; do not edit those pages.
- **The basics already exist. Do not repeat them; build on them and link them.** One-sentence summary plus a relative link; same track `../x/`, other tracks `../../llm/x/`; confirm links resolve in `dist/`. **Read all of these first.** Your numbers must agree with them; report any disagreement, and do not edit those pages.
  - `src/i18n/concepts/model-serving.yaml`:
    - `monitor.body`: system vs model metrics, golden signals, logging;
    - `skew.body`: training-serving skew, feature stores, logging features at serving time;
    - `deploy.body` / `deploy.after`: shadow, canary, blue-green;
    - `canary.body`: canary sample size and time to detect;
    - `release.body`.
    - Its canary calculator is in `src/viz/model-serving/`; **do not duplicate it**.
  - `src/i18n/concepts/metrics.yaml`:
    - `prod.body`: PSI / KS mentioned in one line, prediction rate, delayed labels, honest dashboards, metric SLAs;
    - `design.body`: offline vs online, the launch log.
  - `src/i18n/concepts/data-splits-leakage.yaml` `online.body`: why offline and online disagree (feedback loops, position bias, shift, metric mismatch, skew), the staged path backtest → shadow → A/B, off-policy IPW.
  - `src/i18n/concepts/llm-evaluation.yaml` `online.body`: A/B for LLM products (split users, guardrails, implicit feedback); also `program.body`.
  - `src/i18n/concepts/training-eval.yaml`, where relevant.
- **Another session writes other pages in parallel on another machine.** Touch only your own files and the shared files listed in the brief.

## Outline (Senior page)
- **Idea in one minute:**
  - A model can be up, fast and wrong.
  - Three questions in order:
    1. Is the data still the data we trained on?
    2. Is the model still good?
    3. Did our change help?
  - The first two are monitoring; the third is an experiment.
  - Most "drift" alerts are broken pipelines, not a changed world.
- **Kinds of shift** (precise definitions, with p(x), p(y), p(y|x)):
  - covariate shift, label (prior) shift, concept drift;
  - sudden / gradual / recurring (seasonal);
  - upstream breakage (schema change, unit change, a stale feature, a new client) vs real change;
  - an example of each for a CV model (new camera, night images), an LLM app (new user topics, a new product launch) and a tabular model (fraud).
  - Which kinds the model can survive, and which need retraining or recalibration.
- **Data-quality checks first:** schema, null rate, ranges, category sets, volume, freshness, and training-serving skew (link). Cheap, deterministic, catch most incidents.
- **Drift statistics in depth:**
  - **PSI:**
    - the formula;
    - binning by reference quantiles;
    - the ε for empty bins;
    - the common 0.1 / 0.25 thresholds, labelled as an industry rule of thumb with where it comes from if you can source it;
    - its sensitivity to the bin count and the sample size.
  - **KS, chi-square, Jensen–Shannon, Wasserstein:** what each sees and misses.
  - **The large-n problem:** with a million rows every test is "significant", so use effect sizes and thresholds learned from history.
  - **Many features:** multiple testing, and ranking by importance-weighted drift.
  - **Multivariate and unstructured data (images, text, embeddings):**
    - drift on embeddings;
    - MMD;
    - a domain classifier (train to tell reference from current; AUC ≈ 0.5 means no drift; link adversarial validation in data-splits-leakage if it is there);
    - "Failing Loudly" (Rabanser et al. 2019): what it compared, and what worked best in its setting.
  - **Label shift estimation:** BBSE (Lipton et al. 2018) in a paragraph: estimate the new class priors from the confusion matrix and the prediction rates, then reweight.
- **Quality without labels:**
  - proxy metrics;
  - delayed labels with backfill (link metrics);
  - confidence-based performance estimation, and why it fails under concept drift: ATC (Garg et al. 2022), and NannyML's CBPE only from its official docs;
  - human review samples.
  - LLM apps: sampled traffic graded by an LLM judge or human (link llm-evaluation), topic clustering of prompts, refusal and fallback rates.
- **Alerting that people trust:**
  - thresholds from historical variation, with seasonality;
  - window sizes (detection delay vs false alarms);
  - severity levels, owners and runbooks;
  - alert fatigue;
  - dashboards vs pages.
  - One sentence on sequential change detection (CUSUM / Page–Hinkley) if you source it.
- **Retraining policy:**
  - scheduled vs triggered vs continuous;
  - measuring how fast a model goes stale (a backtest of retrain frequency, i.e. train on period t and test on t + k for several k);
  - champion–challenger gates (link model-serving release);
  - what to do under label shift (recalibrate or re-threshold) vs concept drift (retrain);
  - feedback loops: the model changes the data it is later trained on; holdout traffic that the model does not act on, exploration.
- **A/B tests (full Senior section;** sources: Kohavi, Tang & Xu, "Trustworthy Online Controlled Experiments" (2020), and the papers below; quote only what you open):
  - Randomisation unit (user vs session vs request); the analysis unit must match, or use the delta method for ratio metrics (Deng et al. 2018, if you open it).
  - Primary metric, guardrails, an OEC in one sentence.
  - **Sample size:**
    - n per arm ≈ 2(z₁₋α/₂ + z₁₋β)² σ² / δ² for means;
    - the binary-metric version;
    - a worked example with numbers;
    - MDE; power; days of traffic.
    - Agree with model-serving's canary arithmetic and say how this differs (two arms, a fixed horizon).
  - **Sample-ratio mismatch (SRM):** the chi-square check, and common causes (Fabijan et al. 2019, if you open it).
  - **Peeking:** why checking every day and stopping at p < 0.05 inflates false positives. Fixes: fixed horizon, group-sequential designs, always-valid inference / mSPRT (Johari et al.), each in a sentence or two, from sources.
  - **Variance reduction with CUPED** (Deng, Xu, Kohavi & Walker 2013): θ = cov(Y, X)/var(X), and variance × (1 − ρ²). Worked numbers.
  - Novelty and primacy effects, long-term holdouts.
  - Interference between units (marketplaces, social networks): cluster or switchback designs, briefly.
  - Multiple metrics and multiple variants.
  - Interleaving for ranking (data-splits-leakage mentions Chapelle et al.; link, do not repeat).
  - When you cannot A/B test: shadow, before/after with controls, off-policy evaluation (link).
- **Code:**
  - a compact PSI + KS monitor over daily windows (numpy/scipy, documented APIs only: `scipy.stats.ks_2samp`, `scipy.stats.chisquare`);
  - a sample-size function and a CUPED adjustment.
- **Lead blocks:**
  - **Monitoring platform:** what to centralise; build vs buy (name tools only if their official docs say what you claim, e.g. Evidently, NannyML, WhyLabs, Arize, or cloud model-monitoring services); cost of logging; privacy and retention (link model-serving logging).
  - **Experimentation culture:** a decision policy written before the test, who can ship on a guardrail regression, the launch log of offline vs online results (link metrics), and the experiment platform as shared infrastructure.
  - **Incident review:** a worked scenario, e.g. "conversion fell 3% the day after the model update; is it the model?", with the order of checks.
- **Traps:** 6–8. For example:
  - "drift alert → retrain";
  - "PSI < 0.1 means the model is fine";
  - "a significant KS test on 1M rows means real drift";
  - "the A/B test hit p < 0.05 on day 3, ship it";
  - "the randomisation unit does not matter";
  - "CUPED changes the effect estimate's meaning";
  - "accuracy on recent labelled data is enough" (delayed and biased labels);
  - "monitoring the input features is enough" (concept drift leaves p(x) unchanged).

## Visualisations (`src/viz/monitoring-drift/`)
Two, with the maths in `logic.ts` and unit-tested. Seeded toy data, clearly labelled.

**1. Drift monitor lab (`DriftMonitorLab`)**
- A simulated 60–90-day stream of one feature, plus a model score.
- Selectable events:
  - a weekly seasonal pattern only (should not alert);
  - gradual covariate drift;
  - a sudden upstream bug (e.g. a unit change or a default value flood);
  - pure concept drift, where p(x) is unchanged but accuracy drops.
- Per-day PSI and KS statistic against a reference window, a threshold line, and alert markers.
- Accuracy is computed with delayed labels: it appears k days later.
- Sliders: window length, bin count, threshold, label delay.
- Shows detection delay and false alarms. The concept-drift case must show that the input monitors stay silent while accuracy falls.
- `?step=N` steps through the four scenarios.

**2. A/B test planner and peeking simulator (`AbTestLab`)**
- Inputs: baseline conversion rate (or mean and σ), MDE (relative or absolute), α, power, daily users per arm, CUPED correlation ρ.
- Outputs: n per arm, days needed, n with CUPED (× (1 − ρ²)).
- A seeded simulation of many A/A tests:
  - false-positive rate with a fixed horizon (≈ α);
  - false-positive rate when peeking daily and stopping at the first p < α (inflated), with a chart over the number of looks.
- An SRM check on user-entered counts.
- Tests:
  - the sample-size formula against hand values;
  - CUPED shrinkage;
  - an A/A fixed-horizon FPR within a binomial band of α for the seed;
  - peeking FPR above the fixed-horizon value;
  - the SRM p-value against a hand computation.

## Drill `drift-ab-numpy` (Senior, 30 min)
- `psi(ref, cur, n_bins, eps)`: quantile bin edges from `ref`, open-ended outer bins, ε for empty bins; state the exact conventions (edges via `np.quantile`, inclusive/exclusive sides, and what happens with ties or duplicate edges).
- `ks_statistic(a, b)`: the two-sample KS D, computed with numpy on the merged sorted values; must match `scipy.stats.ks_2samp(...).statistic` in the hidden tests if scipy is available in Pyodide, otherwise against hand values.
- `srm_pvalue(n_a, n_b, expected_ratio)`: chi-square with 1 degree of freedom, p = erfc(√(χ²/2)) (math.erfc is fine).
- `sample_size_proportions(p, mde_abs, alpha, power)`: two-sided, normal approximation; state the variance used (pooled vs unpooled) and the rounding (ceil). Provide the z-quantiles via a small inverse-normal function or allow `statistics.NormalDist` (state which).
- `cuped(y, x)`: returns the adjusted y and θ; the mean is unchanged and the variance is reduced.
- Hidden tests:
  - PSI = 0 for identical samples and symmetric under the stated conventions (or state that it is not symmetric);
  - a known shift gives a hand-computed PSI;
  - KS on hand examples;
  - the SRM p-value for 50,500 / 49,500;
  - sample sizes for a textbook example;
  - CUPED variance ≈ (1 − ρ²) × var(y) on seeded data.

## Crash course
- Add a `monitoring-drift` entry to `src/i18n/crash.yaml` (same format as the existing entries, en + ru).
- Append `"monitoring-drift"` to `ORDER` in `src/pages/[lang]/crash.astro`.
- These are shared files: touch only your entry and that one line.

## Report back
- Report as the brief says.
- Include a full list of every fact or number you are not fully sure about. A separate fact-checker will verify each against primary sources later.
- All paper and book claims (Kohavi et al. 2020, Deng et al. 2013 CUPED, Deng et al. delta method, Fabijan et al. SRM, Johari et al. always-valid inference, Rabanser et al. 2019, Lipton et al. 2018 BBSE, Garg et al. 2022 ATC, PSI origin) and tool facts (scipy, Evidently, NannyML and others) must come from papers, books, official docs or official pages you actually opened. List each with its URL.
