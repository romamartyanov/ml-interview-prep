<div align="center">

# 🧠 ML Interview Prep

**Prepare for ML engineer interviews in computer vision and LLMs at Mid, Senior and Lead depth.**

### [▶ Open the site](https://romamartyanov.github.io/ml-interview-prep/)

Interactive explainers · step-by-step visualisations · interview questions with model answers · numpy drills in the browser · spaced repetition · English and Russian

![Astro](https://img.shields.io/badge/Astro-5-BC52EE?logo=astro&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6?logo=typescript&logoColor=white)
![Pyodide](https://img.shields.io/badge/Pyodide-numpy_in_the_browser-3776AB?logo=python&logoColor=white)
![Languages](https://img.shields.io/badge/languages-EN_%7C_RU-2ea44f)
![Static](https://img.shields.io/badge/backend-none_(static)-555)
![License: MIT](https://img.shields.io/badge/license-MIT-yellow)

<img src="docs/screenshots/home.png" alt="Home page: concept cards grouped by track, with the Mid / Senior / Lead depth dial in the header" width="900">

</div>

---

## Why this exists

The same question sounds different at different levels. *"What is self-attention?"* is a Mid question. At Senior the interviewer asks what it costs and how it fails. At Lead they ask which attention variant you would pick for a product and why.

Most prep material stops at the first answer. This site is built around the follow-ups: every page has a **depth dial**, and turning it up shows what a Senior or Lead interviewer will push on next.

## What's inside

| | |
|---|---|
| 🎚️ **Depth dial** | Every concept page has Mid, Senior and Lead layers. Pick your target level; deeper sections show as one-line teasers you can open. |
| 🎞️ **Visualisations** | 19 interactive components: step through attention, drag boxes to see IoU, run NMS at different thresholds, move temperature and top-p sliders, watch a receptive field grow. |
| ❓ **Interview questions** | 134 questions (54 Mid, 45 Senior, 35 Lead), each with the key points an interviewer listens for, a model answer and follow-up probes. |
| 🔁 **Spaced repetition** | A review queue scheduled with [FSRS](https://github.com/open-spaced-repetition/ts-fsrs). Progress stays in your browser (IndexedDB) and can be exported as JSON. |
| 🐍 **Drills** | 8 "implement it from scratch in numpy" tasks with hidden tests, running in the browser through Pyodide. No server, no install. |
| 🧮 **Calculators** | Back-of-envelope numbers that Senior and Lead rounds expect: KV-cache memory, attention cost, LoRA parameters and training memory. |
| 🏗️ **System design** | A staged 45-minute walkthrough (RAG assistant for internal documents) with a clickable system diagram and what each level should say at each stage. |
| 🗺️ **Skill map** | A concept × level grid coloured by how your reviews went, so weak spots are easy to see. |
| 🎤 **Mock interviewer** | A [Claude Code](https://claude.com/claude-code) skill: `/mock-interview kv-cache senior` asks one question at a time, follows up, grades against the rubric and logs weak spots for the Review page. |
| 🌍 **Two languages** | Every string lives in a translation table. Russian keeps the standard ML terms in English, e.g. «запрос (query)». |

## Topics

| Track | Concepts | Drill |
|---|---|---|
| **Core DL** | Backpropagation on a computational graph | micrograd |
| | BatchNorm vs LayerNorm (and RMSNorm, GroupNorm) | norms in numpy |
| **LLMs** | Self-attention | attention in numpy |
| | KV cache | |
| | Decoding and sampling (temperature, top-k/p, min-p, beam, speculative decoding) | sampling in numpy |
| | LoRA and parameter-efficient fine-tuning | LoRA in numpy |
| **Computer vision** | Convolution and receptive field | conv2d in numpy |
| | IoU and NMS | IoU + NMS in numpy |
| | Vision Transformer: patches and tokens | patchify in numpy |
| **System design** | RAG assistant for internal documents | |

Each concept page follows the same path: *the idea in one minute → see it → the math → code → costs and variants → traps candidates fall into → interview questions → practise → go deeper*.

## A look around

<table>
<tr>
<td width="50%"><img src="docs/screenshots/iou-nms.png" alt="IoU playground with draggable boxes and a step-by-step NMS visualisation"><br><sub><b>IoU and NMS.</b> Drag boxes, then step through greedy NMS and move the threshold.</sub></td>
<td width="50%"><img src="docs/screenshots/decoding.png" alt="Next-token playground with temperature, top-k, top-p and min-p sliders over a live distribution"><br><sub><b>Decoding.</b> Temperature, top-k, top-p and min-p over a live next-token distribution.</sub></td>
</tr>
<tr>
<td><img src="docs/screenshots/rag-case.png" alt="RAG system design case with a stage-by-stage system diagram"><br><sub><b>System design.</b> Click a stage to see which parts of the system it covers.</sub></td>
<td><img src="docs/screenshots/drill.png" alt="Attention-in-numpy drill with an in-browser code editor"><br><sub><b>Drills.</b> Write numpy in the browser and run hidden tests.</sub></td>
</tr>
<tr>
<td colspan="2" align="center"><img src="docs/screenshots/russian.png" alt="KV cache page in Russian, dark theme" width="70%"><br><sub><b>Russian, dark theme.</b> Switch language and theme in the header; the depth dial carries over.</sub></td>
</tr>
</table>

## Quick start

```sh
git clone https://github.com/romamartyanov/ml-interview-prep.git
cd ml-interview-prep
npm install
npm run dev          # http://localhost:4321
```

For the full site with search:

```sh
npm run build        # type check + static build + search index → dist/
npx astro preview    # http://localhost:4321
```

Useful URL parameters on any page: `?depth=mid|senior|lead`, `?theme=light|dark`.

To practise with the mock interviewer, open the repo in [Claude Code](https://claude.com/claude-code) and run:

```text
/mock-interview self-attention senior
/mock-interview random lead ru
```

## How the content is made

The explanations, questions and visualisations are written with AI agents, and **every topic gets an independent fact-check** by a separate agent before it counts as done. The fact-checker verifies each claim against papers and official docs, recomputes every number, runs the maths behind the charts and the drills, and checks that the Russian says the same as the English.

```mermaid
flowchart LR
    A[Plan the topic] --> B[Write<br/>one agent per topic]
    B --> C[Review and merge<br/>tests, screenshots, drills]
    C --> D[Independent fact-check<br/>sources, numbers, both languages]
    D --> E[Fixes merged<br/>topic done]
```

So far the fact-checks found and fixed 5 errors and 32 imprecisions. Even so, mistakes can slip through. If you spot one, please [open an issue](https://github.com/romamartyanov/ml-interview-prep/issues) with a source.

Writing rules are in [`docs/STYLE.md`](docs/STYLE.md): plain language, short sentences, every term explained, every formula also said in words.

"Go deeper" and "What changed recently" sections link to hand-picked posts from the [Average AI Enjoyer](https://t.me/average_ai_enjoyer) Telegram channel, through an ML knowledge graph built from it.

## Tech

- **[Astro](https://astro.build)** static site with **React** islands; no backend.
- **KaTeX** for formulas, **Shiki** for code, **Pagefind** for search.
- Visualisations in SVG with **motion** and **d3-scale**; every chart's maths sits in a unit-tested `logic.ts`.
- **Pyodide** (loaded on drill pages only) runs numpy drills in the browser.
- **ts-fsrs** for scheduling; progress in IndexedDB.
- All text in YAML translation tables (`key: { en, ru }`); the build fails on a missing English key, and a test checks that every key is translated.

## Repository layout

```text
src/
  i18n/          all text, English + Russian (concepts, questions, visualisations, drills, cases, UI)
  content/       page structure only: block layout, question ids, drill files
  viz/<name>/    visualisations: pure logic.ts + tests + React components
  components/    depth-gated blocks, Q&A, review, skill map, drill runner
  pages/         /en/… and /ru/… routes
scripts/         vault index, drill checker, translation coverage
docs/            style guide, content workflow, agent briefs, developer notes
.claude/skills/  the /mock-interview skill
```

Developer notes (checks, adding a concept, translations): [`docs/DEVELOPING.md`](docs/DEVELOPING.md). The required process for new topics: [`docs/CONTENT_WORKFLOW.md`](docs/CONTENT_WORKFLOW.md).

## License

[MIT](LICENSE)
