import numpy as np

# logits: 1-D float array of shape (V,), one score per vocabulary token.
# Filters return a NEW array of the same shape: kept logits unchanged, removed ones set to -np.inf.
# Do not modify the input array.


def softmax_t(logits, temperature=1.0):
    # softmax(logits / temperature), numerically stable; -inf -> probability 0
    # temperature <= 0 means greedy: probability 1 on the argmax
    raise NotImplementedError


def top_k_filter(logits, k):
    # keep the k largest logits; k >= V keeps everything
    raise NotImplementedError


def top_p_filter(logits, p):
    # probabilities = softmax(logits); keep the smallest set of most likely tokens whose total is >= p
    # always keep the top token; p >= 1 keeps everything
    raise NotImplementedError


def min_p_filter(logits, min_p):
    # keep tokens whose probability is >= min_p * (probability of the top token); min_p <= 0 keeps everything
    raise NotImplementedError


def sample(logits, rng, temperature=1.0, top_k=None, top_p=None):
    # one token id (int). Order: temperature -> top-k -> top-p -> softmax -> draw with rng (np.random.Generator)
    # temperature close to 0 (<= 1e-5): return the argmax
    raise NotImplementedError
