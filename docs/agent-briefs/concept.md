# Brief for a writing agent: add one concept page

<!-- Used by docs/CONTENT_WORKFLOW.md. Give the agent this file plus a short task block: worktree path, preview port, slug, track, order, title, related, question id prefix, drill slug, and a topic-specific outline (Mid → Senior → Lead), visualisation ideas and drill spec. -->

You are adding one concept to a public ML-engineer interview-prep website (GitHub Pages) (Astro + React islands, English + Russian). It prepares the owner for Mid, Senior and Lead ML interviews (LLMs and computer vision). The owner has reviewed earlier pages and confirmed the format, depth and plain-language style are right — match them. Your work goes on its own git branch in a worktree; the lead engineer reviews and merges it.

## Rules of the workspace
- Work ONLY inside your worktree (path given in your task). `node_modules` is a symlink there; do not run npm install. Never edit the main checkout or other worktrees, never touch the Obsidian vault, never push or merge.
- Other agents work in parallel in sibling worktrees. Touch shared files only as described below.

## Read first (paths relative to your worktree)
1. `README.md` and **`docs/STYLE.md` (mandatory)**: plain language in English and Russian, short sentences, explain each term once, say what each formula means in words, show arithmetic, no invented facts.
2. `src/i18n/levels.yaml`: what Mid / Senior / Lead answers must show.
3. Reference concepts, already approved by the owner (copy their structure and tone):
   - `kv-cache` (LLM): `src/content/concepts/llm/kv-cache.yaml`, `src/i18n/concepts/kv-cache.yaml`, `src/viz/kv-cache/*`, `src/i18n/viz/kv-cache.yaml`, questions in `src/content/questions/kv-cache.yaml` + `src/i18n/questions/kv-cache.yaml`.
   - `backprop` (core) with drill `micrograd`: `src/content/concepts/core/backprop.yaml`, `src/i18n/concepts/backprop.yaml`, `src/viz/backprop/*`, `src/content/drills/micrograd/*`, `src/i18n/drills/micrograd.yaml`.
   - `iou-nms` (CV) with drill `iou-nms-numpy`: same layout under `cv/iou-nms`, `src/viz/iou-nms/*`.
4. `src/components/ConceptBody.astro` (VIZ REGISTRY), `src/content.config.ts` (`VIZ` list, block schema), `src/styles/global.css` (classes .viz .card .controls .btn .seg .stat-row .stat; CSS variables --accent --accent-soft --pos --neg --surface --surface-2 --border --text --muted --ok --bad --warn --mid/--senior/--lead), `src/viz/shared/Heatmap.tsx`, `scripts/check_drill.py`.

## What to deliver
1. **Text** `src/i18n/concepts/<slug>.yaml` (en + ru): `title`, `summary`, headings `h.*`, body blocks, Senior/Lead blocks, `traps.list` (5–7 items).
2. **Structure** `src/content/concepts/<track>/<slug>.yaml`: `track`, `order`, `status: ready`, `prereqs`, `related`, `drill`, `vault.picks`, `vault.trendTags`, `body` (blocks: `{h2: key}`, `{md: key, class?}`, `{viz: Name}`, `{level: senior|lead, teaser: key, body: [...]}`; put `h2` outside level groups). Page shape: idea in one minute → see it (viz) → math → code → Senior/Lead blocks → traps.
3. **Questions**: 12–16 (5–6 Mid, 4–5 Senior, 3–4 Lead), all five types used (definition / tradeoff / debugging / design / numbers), unique id prefix given in your task, structure in `src/content/questions/<slug>.yaml`, texts in `src/i18n/questions/<slug>.yaml` (`<id>.q`, `<id>.key_points`, `<id>.answer`, `<id>.follow_ups`). Numbers questions show the arithmetic.
4. **Visualisations**: 1–2 React islands in `src/viz/<slug>/`, maths in `logic.ts` with `logic.test.ts` (vitest; check numbers against hand-computed values or a reference). All strings from a `t` prop loaded from your own `src/i18n/viz/<slug>.yaml` (`bundle(lang, "viz/<slug>", "<prefix>.")`). Theme-aware via CSS variables only (light + dark). `useReducedMotion`. No horizontal overflow at 375px (SVG with viewBox, wrap controls). Step-throughs support `?step=N`. Register: append names to `VIZ` in `src/content.config.ts`, and add imports + one line per component inside the VIZ REGISTRY markers in `src/components/ConceptBody.astro` (append at the end of each list — merges are resolved by the lead).
5. **Drill** in `src/content/drills/<drill>/` (`drill.yaml`, `starter.py`, `tests.py` with the same JSON report loop as the references, `solution.py`) + `src/i18n/drills/<drill>.yaml` (`title`, `body`, `test.<function>` labels, en + ru). numpy only. 20–30 min of work. `uv run --with numpy python scripts/check_drill.py src/content/drills/<drill>` must show solution all-pass and starter all-fail. Set `drill:` in the structure file.
6. **Vault picks**: 5–9 exact titles from `src/data/vault-index.json` (`{vault, notes:[{title, kind, date, tags, summary, hub}]}`, the owner's knowledge graph). Search titles/summaries with a small node script; prefer tutorials/courses/explainers. `trendTags`: existing tags that return relevant recent papers/releases/repos (check the results; drop tags that pull in unrelated notes; empty list is fine for fundamentals).

## Language
Every key has `en` and `ru`. Russian is a natural rewrite in simple language, keeping terms engineers say in English (attention, softmax, batch, fine-tuning, LoRA, ViT, CNN, stride, padding…), and giving English terms in brackets on first use for the rest, e.g. «шаг (stride)». The owner confirmed the current plain level is exactly right.

## Known pitfalls (learned on earlier pages)
- Links between pages inside text must be **relative** (the public site lives under `/ml-interview-prep/`): from a concept page, `[KV cache](../kv-cache/)` for the same track, `[diffusion](../../gen/diffusion/)` for another track. Never `/en/...` or `/c/...`.
- Don't put Cyrillic inside KaTeX (`$…$`) — it causes build warnings. Use Latin symbols or `\text{}` with Latin.
- Write money as `\$` (inside double-quoted YAML: `\\$`), never a bare `$`, and keep amounts outside `$…$` math. A bare `$3 … $4` pair silently renders the words between as math. After building, run `python3 scripts/check_math_prose.py` (it must report 0) as well as `grep -rl katex-error dist`.
- Escape dollar amounts as `\$` in markdown, or they become maths.
- YAML: quote any string containing `: `; use `|` blocks for multi-line markdown.
- `motion` cannot animate SVG `fill`/`stroke` given as CSS variables — use plain `style` with a CSS `transition` instead.
- Headless Chrome: `requestAnimationFrame` and scroll events may not fire, pages with `?step=` may open scrolled down, and windows narrower than ~500px don't render. Check 375px overflow with an iframe probe: put `dist/probe.html` with a 375px-wide iframe of your page, after ~3 s write `contentDocument.documentElement.scrollWidth` vs `clientWidth` into a `<pre>`, read it with `--dump-dom --virtual-time-budget=30000`, then delete the probe.

## Accuracy
Follow STYLE.md's accuracy rules. Name models/papers only when sure. If unsure about a fact or number, leave it out or say "roughly", and list it in your report.

## Verify before finishing (from your worktree)
- `npm test`, `npm run i18n` (full coverage), `npx astro check` (0 errors), `npm run build` (no `[i18n]` warnings), the drill check.
- `npx astro preview --port <your port>` in the background; headless screenshots of `/en/c/<track>/<slug>/` and `/ru/c/<track>/<slug>/` in light and dark (`?theme=dark`, `?depth=lead`, `?step=N`) and of `/en/drills/<drill>/`:
  `PORT=<port> preview/shot.sh <name> "/en/c/<track>/<slug>/?step=3" 1360 1700 2` (finds Chrome on macOS or Linux; writes `preview/<name>.png`) — crop with `uv run --with pillow python preview/crop.py in.png out.png <x> <y> <w> <h>` and LOOK at them (Read tool). Fix anything broken, cramped or ugly. Stop the preview server at the end.
- Commit on your branch: `git add` only your files and the two shared files (never blind `git add -A`), message ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Don't push or merge.

## Report back (concise)
Files added/changed; what each visualisation and the drill do; vault picks and trend tags; test/i18n/build/drill results; 2–4 screenshot paths; and **a list of every fact or number you are not fully sure about**. Don't paste the content.
