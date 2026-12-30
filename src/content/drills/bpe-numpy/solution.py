from collections import Counter


def get_pair_counts(words):
    counts = Counter()
    for symbols, freq in words.items():
        for a, b in zip(symbols, symbols[1:]):
            counts[(a, b)] += freq
    return dict(counts)


def _merge_symbols(symbols, pair):
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def merge_pair(words, pair):
    new = {}
    for symbols, freq in words.items():
        key = _merge_symbols(symbols, pair)
        new[key] = new.get(key, 0) + freq
    return new


def train_bpe(corpus, num_merges):
    words = {}
    for w, f in corpus.items():
        words[tuple(w)] = words.get(tuple(w), 0) + f
    merges = []
    for _ in range(num_merges):
        counts = get_pair_counts(words)
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))  # most frequent, then smallest pair
        merges.append(best)
        words = merge_pair(words, best)
    return merges


def encode(word, merges):
    symbols = tuple(word)
    for pair in merges:  # learned order, not longest match
        symbols = _merge_symbols(symbols, pair)
    return list(symbols)
