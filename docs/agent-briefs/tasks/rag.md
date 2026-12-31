Read the brief first and follow it exactly: `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/docs/agent-briefs/concept.md`. Also read `docs/STYLE.md` and `docs/CONTENT_WORKFLOW.md` (especially the "Branches" section). The owner's rule is **quality over speed**: there is no deadline, so take the time you need. Today is 2026-12-31.

## Your task
- **Worktree:** `/Users/roman/Documents/projects/ML_Knowledge_Graph/ml-interview-prep/.worktrees/rag` (branch `concept/rag`).
- **Preview port:** 4368.
- **Build:** run `npx astro check` and then `VAULT_DIR=/nonexistent npx astro build --force`. Do not use `npm run build`; it regenerates the vault index. Do not change `src/data/vault-index.json`.
- **Commit as you go:** after each big piece (page text, visualisations, questions, drill, verification fixes), so little is lost if you are cut off by a usage limit. Do not push; the lead pushes.
- **Page settings:**
  - slug `rag`, track `llm`, `order: 82`, page `level: mid` (Mid page with Senior and Lead depth-gated blocks; see how `level` is set in `src/content/concepts/core/debugging-training.yaml`);
  - title "Retrieval-augmented generation (RAG)";
  - prereqs: `vector-search`;
  - related: `vector-search`, `llm-evaluation`, `agents`, `fine-tuning`, `tokenization`, `kv-cache`, `contrastive-clip`;
  - question id prefix `rag-`; drill slug `rag-retrieval-numpy`.
- **This page sits between three existing pages. Link to them; do not repeat them.** Give a one-sentence summary plus a relative link; same track `../x/`, other tracks `../../core/x/`, `../../cv/x/`, the case at `../../../cases/rag-assistant/`. Check the route and confirm every link resolves in `dist/`.
  - `src/i18n/concepts/vector-search.yaml` (just published): embeddings, the metrics, ANN indexes, filtered search, hybrid search with RRF, reranking, the debugging checklist, re-embedding. Your page covers the **RAG pipeline around retrieval**; for index internals, link vector-search.
  - `src/i18n/cases/rag-assistant.yaml`: the system-design walkthrough (requirements, sizing, ingestion, serving, monitoring, permissions). Your page is the concept page: how each stage works and why. Agree with its numbers, and report disagreements; do not edit it.
  - `src/i18n/concepts/llm-evaluation.yaml`, the `rag` section: RAG evaluation (RAGAS-style metrics, faithfulness, judges). Summarise in a few lines, link it, and do not duplicate it.
  - `src/i18n/concepts/agents.yaml`: memory and context, tool use. Agentic RAG (the model decides when and what to retrieve) gets a short section that links there.
  - `src/i18n/concepts/fine-tuning.yaml`: for "RAG vs fine-tuning".
- **Another session writes other pages in parallel on another machine.** Touch only your own files and the shared files listed in the brief.

## Outline (Mid basics in full, then Senior and Lead blocks)
- **Idea in one minute:**
  - An LLM knows only its training data, with a cutoff, no private docs, and it hallucinates.
  - RAG retrieves relevant passages at question time and puts them in the prompt, so the model answers from them and cites them.
  - The pipeline: ingest → chunk → embed/index → (rewrite) → retrieve → rerank → build the prompt → generate with citations.
  - Name the original paper (Lewis et al. 2020, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks") and what it actually did: a trained retriever plus a seq2seq generator, RAG-Sequence vs RAG-Token. Then say that "RAG" today mostly means the prompt-stuffing pipeline.
- **Chunking (Mid core, with Senior depth):**
  - why to chunk at all (embedding-model input limits, precision, the context budget);
  - fixed-size with overlap, recursive by structure (headings and paragraphs), sentence-based, semantic chunking;
  - worked numbers: tokens per chunk, overlap cost, chunks per document;
  - the trade-off: small chunks give precise retrieval but little context, large chunks the opposite;
  - parent–child ("small-to-big") retrieval;
  - adding the title and section headings to the chunk text;
  - tables, code and PDFs: parsing quality dominates;
  - late chunking (Jina, Günther et al. 2024) and contextual retrieval (Anthropic, Sept 2024): one or two sentences each, only what their posts or papers say, with the numbers they report and their setting.
- **Retrieval:**
  - dense, sparse (BM25: give the formula with k1 and b and explain each term; Robertson & Zaragoza), hybrid; link vector-search for RRF and ANN details;
  - why BM25 still matters (exact terms, ids, codes);
  - learned sparse (SPLADE) in one sentence if sure;
  - bi-encoder vs cross-encoder rerankers: cost, the top-k funnel (e.g. 100 → 10 → 5), and ColBERT late interaction (Khattab & Zaharia 2020) in one paragraph from the paper.
- **Query side:**
  - query rewriting (multi-query; HyDE, Gao et al. 2022, from the paper);
  - conversational rewriting (resolving "it" from chat history);
  - routing.
  - Keep it practical.
- **Prompt building and generation:**
  - put the context first or last; cite by chunk id;
  - instruct the model to answer only from the context and to say "not found";
  - lost-in-the-middle (Liu et al. 2023, TACL 2024): state exactly what they found. The agents page already has a version; agree with it.
  - context budget arithmetic: k chunks × tokens per chunk + question + answer against the context window; cost per query worked out with explicitly assumed prices;
  - prompt caching for the fixed parts, with a link.
- **Senior blocks:**
  - **Failure analysis:** retrieval miss vs ranking miss vs generation ignores context vs the context contradicts the model's prior. How to tell them apart: log retrieved ids, check recall@k on a labelled set, faithfulness. Link llm-evaluation.
  - **Evaluation in brief:** a labelled question set with gold passages; recall@k, MRR, nDCG for retrieval (define MRR and nDCG exactly, with a worked example); faithfulness and answer relevance for generation; link llm-evaluation for judges and RAGAS.
  - **Freshness and updates:** incremental ingestion, deletes (the right to be forgotten), re-embedding on a model change (link vector-search).
  - **Permissions:** filter at retrieval time, never trust the LLM to hide text; link the case.
  - **Prompt injection through documents:** retrieved text is untrusted; link agents security.
  - **Long context vs RAG:**
    - when to stuff the whole corpus (small, static corpus; caching);
    - cost, latency and lost-in-the-middle;
    - state only sourced claims about specific context lengths or benchmarks, e.g. RULER (Hsieh et al. 2024) or "needle in a haystack", from the papers.
  - **Structured and graph RAG:** GraphRAG (Microsoft, Edge et al. 2024) for "global" questions over a corpus, one paragraph from the paper; text-to-SQL for tables in one sentence.
  - **Agentic / iterative RAG:** multi-hop questions; the model calls search as a tool; Self-RAG (Asai et al. 2023) in one or two sentences if sure; link agents.
- **Lead blocks:**
  - **RAG vs fine-tuning vs long context:** a decision table. Knowledge that changes means RAG; style or format or a skill means fine-tuning; both is common. Include cost and latency. Cite a paper if you use one, e.g. Ovadia et al. 2023, "Fine-Tuning or Retrieval?", from the paper.
  - **Build vs buy:** managed RAG services vs your own pipeline; keep it vendor-neutral.
  - **Cost model at scale:** a worked monthly cost for N queries/day with assumed prices (embedding, reranker, LLM tokens), labelled as assumptions; where the money goes (usually LLM input tokens, so k and chunk size are cost levers).
  - **Quality programme:** a golden set, regression gates, an online feedback loop, and slices (per source and per question type).
  - **Data governance:** PII, retention, deletes across index and caches.
- **Traps:** 5–7. For example:
  - "more chunks = better answers";
  - "RAG removes hallucinations";
  - "embedding similarity = relevance";
  - "the LLM will respect permissions";
  - "evaluate only the final answer";
  - "bigger context window makes RAG obsolete";
  - "chunk size doesn't matter".

## Visualisations (`src/viz/rag/`)
Two, with honest toy data and the maths tested in `logic.ts`.

**1. RAG pipeline lab**
- A small built-in corpus: about 30–60 short paragraphs on a made-up product (an internal-wiki style, invented and labelled as such), plus 8–12 questions with gold passages.
- Controls:
  - chunk size and overlap (re-chunks the corpus live);
  - retriever: BM25, a toy dense retriever, or hybrid with RRF;
  - top-k.
- The toy dense retriever must be honest. For example, a fixed small embedding table built from word co-occurrence or a hashed bag of words with a few synonym groups, precomputed deterministically in `logic.ts`. Say clearly it is a toy, not a neural model.
- Shows, per question:
  - the retrieved chunks with scores, gold hits highlighted;
  - recall@k and MRR over the question set;
  - the token count of the assembled prompt against a context budget.
- Steps with `?step=N`:
  - a fixed chunk size;
  - chunks too small, so the answer is split across chunks;
  - chunks too large, so precision falls and tokens grow;
  - BM25 wins on an exact error code;
  - dense wins on a paraphrase;
  - hybrid gets both.
  Each caption is computed live, and must not claim more than the toy shows.

**2. Context budget and cost calculator**
- Inputs:
  - chunk tokens, k, system prompt, question, answer, history tokens;
  - the context window;
  - prices per 1M input and output tokens (defaults clearly marked as example values, not real price lists);
  - queries per day;
  - cache hit rate on the fixed prefix.
- Output:
  - the token breakdown as a stacked bar against the window;
  - cost per query and per month;
  - "what if k = 3 vs 10";
  - a lost-in-the-middle note when many chunks are used. Do not invent a curve; just note it with a link.
- Tests:
  - BM25 against a hand-computed example (k1 = 1.2, b = 0.75 or whatever you choose, stated);
  - chunker coverage (every token is in some chunk; the overlap is right);
  - recall@k / MRR / nDCG against hand examples;
  - RRF;
  - the cost formula.

## Drill `rag-retrieval-numpy` (Mid, 25–35 min)
- `chunk_tokens(tokens, size, overlap)`: a list of (start, end); the last chunk is shorter. State the rules and the edge cases exactly.
- `bm25_scores(query_terms, docs_terms, k1=1.2, b=0.75)`: state the IDF variant exactly (e.g. the Lucene-style log(1 + (N − n + 0.5)/(n + 0.5))).
- `rrf(rankings, k=60)`: fused ranking; tie-break stated.
- `recall_at_k(retrieved, relevant, k)`, `mrr(list_of_retrieved, list_of_relevant)`, `ndcg_at_k(retrieved, gains, k)` with log2(rank + 1) discount, binary or graded; state it.
- Hidden tests:
  - hand examples;
  - BM25 with b = 0 has no length normalisation;
  - a term in all docs gives a small positive IDF with the +1 variant;
  - RRF on identical rankings preserves the order;
  - MRR when nothing is relevant is 0;
  - nDCG of an ideal ranking is 1;
  - chunk edge cases (overlap ≥ size raises ValueError).

## Crash course
- Add a `rag` entry to `src/i18n/crash.yaml` (same format as the existing entries, en + ru).
- Append `"rag"` to `ORDER` in `src/pages/[lang]/crash.astro`.
- These are shared files: touch only your entry and that one line.

## Report back
- Report as the brief says.
- Include a full list of every fact or number you are not fully sure about. A separate fact-checker will verify each against primary sources later.
- Paper claims (Lewis et al., BM25, ColBERT, SPLADE, HyDE, lost-in-the-middle, RULER, GraphRAG, Self-RAG, Ovadia et al., late chunking, Anthropic contextual retrieval) and any library or product behaviour must come from papers, docs or code you actually opened or ran. List each with its URL.
