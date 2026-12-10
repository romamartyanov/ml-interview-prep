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
- Run `npm test`, `npm run i18n`, `npx astro check` and `npm run build`. Push. Remove the worktree.

## 4. Independent fact-check (required)
- A **separate** agent that did not write the content checks every new topic. Start it after the topics are merged, in its own worktree on `review/factcheck-<date>`, with `docs/agent-briefs/factcheck.md` and the list of slugs.
- It verifies facts against primary sources (papers, official docs), recomputes all numbers, runs the chart maths, checks the drills, and checks that the Russian matches the English. It fixes errors in both languages and reports a table of issues with sources.
- The lead reviews the table, merges and pushes. Then tell the owner what was wrong and what was confirmed.

## 5. Tell the owner
- Give links to the new pages, a short summary, and the fact-check result (errors found and fixed, claims left as "roughly").

## Batch history
| Date | Topics | Fact-check |
|---|---|---|
| 2026-12-10 | self-attention, kv-cache, backprop, iou-nms, rag-assistant case | done: 2 errors + 8 imprecisions fixed |
| 2026-12-10 | normalization, decoding, lora, convolution, vit-patching | **pending** (see "Resume here") |

## Resume here (state at the end of the 2026-12-10 session)

The session stopped on the user's usage limit. State of batch 2:

| Topic | State | Where |
|---|---|---|
| lora | merged into `main`, pushed | — |
| normalization | merged into `main`, pushed | — |
| vit-patching | **finished and committed by its agent, not merged yet** | branch `concept/vit-patching` (pushed to origin) |
| decoding | agent was still writing; **unfinished** | snapshot on origin `wip/decoding`; local worktree `.worktrees/decoding` (branch `concept/decoding`) may hold newer work |
| convolution | agent was still writing; **unfinished** | snapshot on origin `wip/convolution`; local worktree `.worktrees/convolution` (branch `concept/convolution`) may hold newer work |

Next steps:
1. **vit-patching:** review (its "unsure facts" list: DeiT recipe, ToMe speed-up, registers details, timm pos-embed resize, dataset sizes, SAM/LLaVA token counts, MAC estimates), then `git merge --no-ff concept/vit-patching`, resolve the additive registry conflicts (keep both sides), run all checks (`npx astro build --force`), Pyodide drill run, push.
2. **decoding, convolution:** first check whether the agents committed on their branches (`git log concept/decoding`, `git -C .worktrees/decoding status`). If not finished, start a new writing agent in the same worktree with `docs/agent-briefs/concept.md` and tell it to continue from the files already there (compare with `wip/<slug>`). Task blocks used: decoding = llm, order 30, prefix `dec-`, drill `sampling-numpy` (logits/temperature/top-k/top-p/min-p; viz: live distribution + speculative decoding step-through); convolution = cv, order 10, prefix `conv-`, drill `conv2d-numpy` (viz: sliding kernel + receptive-field explorer).
3. After all five are merged: **independent fact-check** of lora, normalization, decoding, convolution, vit-patching with `docs/agent-briefs/factcheck.md`. Then update this table and tell the owner.
4. Clean up: remove merged worktrees and the `wip/*` branches on origin.
