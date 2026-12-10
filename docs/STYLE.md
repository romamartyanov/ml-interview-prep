# Writing style

The reader is an ML engineer preparing for an interview, often tired, sometimes reading in a second language. Every text on the site (English and Russian) follows these rules. **Plain language first; the technical depth stays, the hard wording goes.**

## Plain language rules

1. **Short sentences.** Aim for 10–20 words. One idea per sentence. Split long sentences instead of joining them with semicolons or dashes.
2. **Common words.** Use the everyday word when one exists: "use", not "leverage"; "send to", not "dispatch"; "reduce the risk", not "de-risk"; "exactly", not "precisely".
3. **Explain a term the first time** in plain words, then use the term. Example: "The step is limited by how fast the GPU can read memory (it is *memory-bandwidth-bound*)."
4. **Say what a formula means in words**, before or right after it. Never leave a formula alone.
5. **Concrete before abstract.** Give a small example with real numbers, then the general rule.
6. **Active voice, direct address.** "Divide by √d_k", not "a division by √d_k is performed".
7. **No stacked jargon.** At most one or two technical terms per sentence. If a sentence needs four terms, split it.
8. **No filler.** Cut "it is important to note that", "in order to", "basically", "essentially".
9. **Lists for options and steps.** Keep each bullet to one or two short sentences.
10. **Interview answers stay at the level.** A Senior model answer still has the Senior content (trade-offs, numbers, failure modes). Only the wording gets simpler. Start with the main point.

### Before / after

| Before | After |
|---|---|
| It dispatches to a FlashAttention or memory-efficient kernel when shapes and dtypes allow. | PyTorch picks a fast kernel for you, such as FlashAttention, when the shapes and data types allow it. |
| Decoding is memory-bandwidth-bound, so this directly determines throughput. | When generating, the GPU spends most of its time reading the cache from memory. So a smaller cache means more tokens per second. |
| Frame it as cost against quality risk. | Compare two things: how much money it saves and how much quality you might lose. |

## Russian (ru)

- Same rules: short sentences, simple words, no bureaucratic style (канцелярит): "осуществляется", "производится", "является" → plain verbs.
- Avoid long participle phrases ("причастные обороты"). Split them into two sentences.
- **Keep ML terms in English** where Russian-speaking engineers say them in English: attention, softmax, KV cache, embedding, fine-tuning, prefill, batch, RAG, FlashAttention. For other terms give the Russian word with the English term in brackets on first use: «запрос (query)», «каузальная маска (causal mask)», «режим отказа (failure mode)».
- The Russian text is a natural rewrite of the English one, not a word-for-word translation. Same content, same level of detail.

## Page shape (concept pages)

1. **The idea in one minute**: what it is and why it exists, with one everyday example. No formulas.
2. **See it**: the animation, right after the idea.
3. **The math**: the formula, a shapes table, and the key points in words.
4. **Code**: a short from-scratch version.
5. **Senior / Lead blocks**: trade-offs, failure modes, numbers, decisions. Each block opens with one sentence saying why it matters.
6. **Traps**: 5–7 common wrong answers, each with the correct version in one sentence.

## Accuracy

- Do not invent numbers, papers, model names or benchmark results. If unsure, leave it out or say "roughly".
- Show the arithmetic for every number ("32 layers × 8 heads × 128 × 2 × 2 bytes = 128 KiB").
- Name a model or paper only when you are sure it uses the technique.
