// Byte-pair encoding (BPE) training on a toy word-frequency corpus, Sennrich-style.
// Each word is split into characters plus an end-of-word marker EOW ("</w>"), so a token
// that ends a word ("est</w>") is different from the same letters inside a word ("est").
// Tie-break: when several pairs share the top count, pick the first pair in lexicographic
// order, comparing the left symbol first and then the right one (plain JS string order,
// so "</w>" sorts before letters). This keeps every run deterministic.

export const EOW = "</w>";

export type Corpus = Record<string, number>;
export type Pair = [string, string];
export type PairCount = { pair: Pair; count: number };
export type WordState = { word: string; freq: number; symbols: string[] };

export type BpeStep = {
  /** number of merges applied so far (0 = start) */
  index: number;
  words: WordState[];
  /** pair counts for the current symbols, sorted by count desc, then lexicographic */
  pairs: PairCount[];
  /** the merge applied to reach this step (null at step 0) */
  merged: Pair | null;
  /** the pair that the next merge would join (null if no pairs are left) */
  next: PairCount | null;
  /** all merges learned so far, in order */
  merges: Pair[];
  /** base symbols followed by merged tokens, in order of creation */
  vocab: string[];
};

export const DEFAULT_CORPUS: Corpus = { low: 5, lower: 2, newest: 6, widest: 3 };

export function splitWord(word: string): string[] {
  return [...Array.from(word), EOW];
}

function cmpPair(a: Pair, b: Pair): number {
  if (a[0] !== b[0]) return a[0] < b[0] ? -1 : 1;
  if (a[1] !== b[1]) return a[1] < b[1] ? -1 : 1;
  return 0;
}

const key = (p: Pair) => `${p[0]}\u0000${p[1]}`;

/** Count adjacent symbol pairs, weighting each word by its frequency. */
export function countPairs(words: WordState[]): PairCount[] {
  const m = new Map<string, PairCount>();
  for (const w of words) {
    for (let i = 0; i + 1 < w.symbols.length; i++) {
      const pair: Pair = [w.symbols[i], w.symbols[i + 1]];
      const k = key(pair);
      const e = m.get(k);
      if (e) e.count += w.freq;
      else m.set(k, { pair, count: w.freq });
    }
  }
  return [...m.values()].sort((a, b) => b.count - a.count || cmpPair(a.pair, b.pair));
}

/** Most frequent pair; ties go to the lexicographically first pair. Null if there are no pairs. */
export function bestPair(pairs: PairCount[]): PairCount | null {
  let best: PairCount | null = null;
  for (const p of pairs) {
    if (!best || p.count > best.count || (p.count === best.count && cmpPair(p.pair, best.pair) < 0)) best = p;
  }
  return best;
}

/** Replace every non-overlapping occurrence of the pair (left to right) with the joined symbol. */
export function applyMerge(symbols: string[], pair: Pair): string[] {
  const out: string[] = [];
  let i = 0;
  while (i < symbols.length) {
    if (i + 1 < symbols.length && symbols[i] === pair[0] && symbols[i + 1] === pair[1]) {
      out.push(pair[0] + pair[1]);
      i += 2;
    } else {
      out.push(symbols[i]);
      i += 1;
    }
  }
  return out;
}

export function initialWords(corpus: Corpus): WordState[] {
  return Object.entries(corpus).map(([word, freq]) => ({ word, freq, symbols: splitWord(word) }));
}

/** Base vocabulary: every distinct symbol of the split corpus, in order of first appearance. */
export function baseVocab(words: WordState[]): string[] {
  const seen: string[] = [];
  for (const w of words) for (const s of w.symbols) if (!seen.includes(s)) seen.push(s);
  return seen;
}

/** Run BPE for up to numMerges merges. Returns numMerges + 1 states (fewer if pairs run out). */
export function bpeSteps(corpus: Corpus, numMerges: number): BpeStep[] {
  let words = initialWords(corpus);
  let vocab = baseVocab(words);
  let merges: Pair[] = [];
  let merged: Pair | null = null;
  const steps: BpeStep[] = [];
  for (let index = 0; ; index++) {
    const pairs = countPairs(words);
    const next = bestPair(pairs);
    steps.push({ index, words, pairs, merged, next, merges, vocab });
    if (index >= numMerges || !next) break;
    const p = next.pair;
    words = words.map((w) => ({ ...w, symbols: applyMerge(w.symbols, p) }));
    merges = [...merges, p];
    vocab = [...vocab, p[0] + p[1]];
    merged = p;
  }
  return steps;
}

/** Tokenize a new word: split into characters + EOW, then apply the merges in learned order. */
export function encode(word: string, merges: Pair[]): string[] {
  let symbols = splitWord(word);
  for (const m of merges) symbols = applyMerge(symbols, m);
  return symbols;
}
