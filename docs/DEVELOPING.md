# Developing ML Interview Prep

How to run, check and extend the site. For what the site is, see the [README](../README.md).

## Run

```sh
npm install
npm run dev        # http://localhost:4321 (rebuilds the vault index first)
npm test           # unit tests: viz maths, SRS, progress store, every i18n key translated
npm run i18n       # translation coverage per namespace and language
npm run i18n:export  # whole text table → i18n-export.csv (open in a spreadsheet)
npm run build      # type check + static build + search index → dist/
npx astro preview  # serve dist/ (search works only here, not in dev)
```

Check a drill's reference solution and starter against its hidden tests:

```sh
uv run --with numpy python scripts/check_drill.py src/content/drills/attention-numpy
```

Screenshots for visual checks (needs `npx astro preview --port 4329` running; finds Chrome on macOS or Linux, `PORT=` and `CHROME=` override):

```sh
preview/shot.sh attn "/ru/c/llm/self-attention/?depth=lead&theme=dark&step=6" 1360 3000
```

`?depth=mid|senior|lead`, `?theme=light|dark` and `?step=N` (attention stepper) work on any page, without saving anything.

## Where things live

| Path | What |
|---|---|
| `src/i18n/**/*.yaml` | **The localization table: every human-readable string**, as `key: { en: …, ru: … }`. One file per namespace: `ui`, `levels`, `viz/<name>`, `concepts/<slug>`, `questions/<slug>`, `drills/<slug>`. Writing rules: [`STYLE.md`](STYLE.md). |
| `src/i18n/index.ts` | Build-time lookup `t(lang, ns, key)`. A missing `en` key fails the build; a missing translation falls back to `en` with a warning. |
| `src/content/concepts/<track>/<slug>.yaml` | Concept page **structure**: metadata, vault picks, and the block layout that references text keys. Tracks: `core`, `llm`, `cv`. |
| `src/content/questions/<slug>.yaml` | Question ids with `level` and `type` (texts are in `src/i18n/questions/<slug>.yaml`). |
| `src/content/drills/<slug>/` | `drill.yaml` (concept, level, minutes), `starter.py`, `tests.py` (hidden), `solution.py`. |
| `src/viz/<name>/` | Visualisations: `logic.ts` (pure, unit-tested) + React components. |
| `src/components/` | `Level`, `QA`, `GoDeeper`, `TrendsBrief`, `Review`, `SkillMap`, `DrillRunner`. |
| `scripts/build-vault-index.ts` | Reads the vault (read-only) → `src/data/vault-index.json` (committed, so the site builds without the vault). |
| `.claude/skills/mock-interview/` | The `/mock-interview <topic> [level] [en|ru] [n]` Claude Code skill. |
| `sessions/` | Mock-interview logs (gitignored). Their `weak:` ids feed Review → *Mock weak spots* and the Skill map. |

The vault path defaults to `../ML_Knowledge_Graph_Obsidian/ML Knowledge Graph`. Override it with `VAULT_DIR`. The site never writes to the vault, and it builds without it: the committed `src/data/vault-index.json` is used as is.

**Vault links.** "Go deeper" and "What changed recently" can show `obsidian://` links that open a note in the vault. They only work on a machine that has the vault, so they are shown when the vault folder exists and hidden otherwise (for example on the public build). Force either way with `VAULT_LINKS=show` or `VAULT_LINKS=hide`, e.g. `VAULT_LINKS=hide npm run build`.

## Adding topics: the required process

Every new topic follows [`CONTENT_WORKFLOW.md`](CONTENT_WORKFLOW.md): write it with an agent in its own worktree (`docs/agent-briefs/concept.md`), review and merge, then **run an independent fact-check** (`docs/agent-briefs/factcheck.md`). A topic is not done until the fact-check has passed and its fixes are merged.

## Text and translations

All text lives in the localization table under `src/i18n/`. Content files hold only structure and refer to text by key. Rules:

- Every key has `en` and `ru`. Values are a string or a list of strings; concept, question, level and drill texts are markdown + KaTeX. `{name}` placeholders are filled by the code.
- **Russian style:** keep standard ML terms in English, or add them in brackets on first use, e.g. «запрос (query)», «каузальная маска (causal mask)». Terms everyone says in English (attention, softmax, KV cache, FlashAttention, fine-tuning, prefill, RAG) stay in English. Code stays the same; comments inside code may be translated.
- Vault notes ("Go deeper", trends) come from the knowledge graph and stay in English.
- Adding a language: add it to `LOCALES` in `src/i18n/locales.ts`, add that key to every table entry, and run `npm run i18n` until coverage is complete.

## Adding a concept

1. **Text:** `src/i18n/concepts/<slug>.yaml` with `title`, `summary`, the headings (`h.*`) and the body blocks, in both languages. Use self-attention as the template.
2. **Structure:** `src/content/concepts/<track>/<slug>.yaml`: `track`, `order`, `status`, `drill` (optional), `vault.picks` (exact vault note titles; the build fails if one is missing), `vault.trendTags`, and `body`, a list of blocks:
   - `{h2: key}` heading · `{md: key, class?}` markdown (`class: traps` for the traps list) · `{viz: Name}` visualisation · `{level: senior|lead, teaser: key, body: [...]}` depth-gated group.
   - Sections: *The idea in one minute* → *See it* (viz) → *The math* → *Code* → variants / costs → *Traps candidates fall into*. The page template adds *Interview questions*, *Practise*, *Go deeper* and *What changed recently* by itself.
   - Put `h2` headings **outside** level groups, so the heading still shows at lower depth and the teaser sits under it.
   - Visualisations: only where motion or interaction explains something text can't. Put the maths in `logic.ts` with tests, keep components theme-aware (CSS variables only), take all strings from a `t` prop (`src/i18n/viz/<name>.yaml`, one prefix per component), and register the component in `src/components/ConceptBody.astro` (VIZ REGISTRY) and in `VIZ` in `src/content.config.ts`.
3. **Questions:** ids in `src/content/questions/<slug>.yaml` (about 5–6 Mid, 4–5 Senior, 3–4 Lead; `type`: definition / tradeoff / debugging / design / numbers), texts in `src/i18n/questions/<slug>.yaml`: `<id>.q`, `<id>.key_points` (what the interviewer listens for), `<id>.answer`, `<id>.follow_ups`. Quote any string that contains `: `.
4. **Drill (optional):** copy `src/content/drills/attention-numpy/` and `src/i18n/drills/attention-numpy.yaml` (`title`, `body`, `test.<function>` labels). `check_drill.py` must report solution = all pass, starter = all fail.
5. Run `npm test && npm run i18n && npm run build`, then take screenshots in both languages, light and dark, at desktop and 375px width.

To find vault notes for `vault.picks`, search `src/data/vault-index.json` by title or summary.

## Deploying to GitHub Pages

`.github/workflows/deploy.yml` builds and publishes the site on every push to `main`. One-time setup: repo **Settings → Pages → Source: GitHub Actions**.

The workflow builds with `SITE_URL` and `SITE_BASE` (the site lives under `/ml-interview-prep/`) and `VAULT_LINKS=hide`. Locally both are unset and the site lives at `/`. To try the GitHub layout locally:

```sh
SITE_BASE=/ml-interview-prep npm run build
SITE_BASE=/ml-interview-prep npx astro preview   # http://localhost:4321/ml-interview-prep/
```

In code, build links with `href(lang, path)` or `withBase(path)` from `src/i18n/locales.ts`, never with a bare `/…` path.
