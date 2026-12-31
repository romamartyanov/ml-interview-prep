import numpy as np
from collections import Counter


def chunk_tokens(tokens, size, overlap):
    if not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError("size must be a positive integer")
    if not isinstance(overlap, (int, np.integer)) or overlap < 0 or overlap >= size:
        raise ValueError("need 0 <= overlap < size")
    n, step = len(tokens), size - overlap
    out, s = [], 0
    while s < n:
        out.append((s, min(s + size, n)))
        if s + size >= n:              # this chunk reached the end: no tiny tail that only repeats the overlap
            break
        s += step
    return out


def bm25_scores(query_terms, docs_terms, k1=1.2, b=0.75):
    N = len(docs_terms)
    scores = np.zeros(N)
    if N == 0:
        return scores
    lens = np.array([len(d) for d in docs_terms], dtype=float)
    avgdl = lens.mean()
    if avgdl == 0:
        return scores
    df = Counter(t for d in docs_terms for t in set(d))
    tfs = [Counter(d) for d in docs_terms]
    norm = k1 * (1 - b + b * lens / avgdl)          # the length part of the denominator, one value per document
    for t in query_terms:
        idf = np.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
        f = np.array([tf[t] for tf in tfs], dtype=float)
        hit = f > 0                                   # documents without the term add 0 (and avoid 0 / 0 when k1 = 0)
        scores[hit] += idf * f[hit] * (k1 + 1) / (f[hit] + norm[hit])
    return scores


def rrf(rankings, k=60):
    s = {}
    for r in rankings:
        for rank, d in enumerate(r, start=1):
            s[d] = s.get(d, 0.0) + 1.0 / (k + rank)
    return sorted(s, key=lambda d: (-s[d], d))


def recall_at_k(retrieved, relevant, k):
    rel = set(relevant)
    if not rel:
        return 0.0
    return len(set(list(retrieved)[:k]) & rel) / len(rel)


def _rr(retrieved, relevant):
    rel = set(relevant)
    for i, d in enumerate(retrieved, start=1):
        if d in rel:
            return 1.0 / i
    return 0.0


def mrr(list_of_retrieved, list_of_relevant):
    if len(list_of_retrieved) == 0:
        return 0.0
    return float(np.mean([_rr(r, g) for r, g in zip(list_of_retrieved, list_of_relevant)]))


def ndcg_at_k(retrieved, gains, k):
    top = list(retrieved)[:k]
    dcg = sum(gains.get(d, 0) / np.log2(i + 1) for i, d in enumerate(top, start=1))
    ideal = sorted((g for g in gains.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return 0.0 if idcg == 0 else float(dcg / idcg)
