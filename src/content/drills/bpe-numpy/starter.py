def get_pair_counts(words):
    # words: {("l", "o", "w"): 5, ...} -> {("l", "o"): count, ...}, weighted by word frequency
    raise NotImplementedError


def merge_pair(words, pair):
    # replace each (a, b) with "ab", left to right, no overlaps; return a new dict
    raise NotImplementedError


def train_bpe(corpus, num_merges):
    # corpus: {"low": 5, ...} -> list of learned merges [("l", "o"), ...]
    # ties: pick the lexicographically smallest pair; stop early if no pairs remain
    raise NotImplementedError


def encode(word, merges):
    # start from characters, apply merges in learned order
    raise NotImplementedError
