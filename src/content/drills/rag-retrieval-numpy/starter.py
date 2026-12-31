import numpy as np

# Inputs may be Python lists or numpy arrays. Do not modify them.


def chunk_tokens(tokens, size, overlap):
    # Fixed-size chunks with overlap over a token list. Return a list of (start, end) tuples, end exclusive.
    # Chunks start at 0, size - overlap, 2 * (size - overlap), ...; each ends at min(start + size, len(tokens)).
    # Stop right after the first chunk that reaches the end. Empty input -> [].
    # Raise ValueError unless size >= 1 and 0 <= overlap < size.
    raise NotImplementedError


def bm25_scores(query_terms, docs_terms, k1=1.2, b=0.75):
    # BM25 score of every document (a list of terms) for the query terms. Return a float array of length N.
    # IDF(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5)), n_t = number of documents containing t.
    # score(D) = sum over query terms (repeats count) of IDF * f * (k1 + 1) / (f + k1 * (1 - b + b * |D| / avgdl)).
    # If every document is empty, return zeros.
    raise NotImplementedError


def rrf(rankings, k=60):
    # Reciprocal rank fusion. rankings: lists of ids, best first. score(d) = sum of 1 / (k + rank), ranks from 1.
    # Return all ids that appear anywhere, highest fused score first; equal scores: smaller id first.
    raise NotImplementedError


def recall_at_k(retrieved, relevant, k):
    # |first k of retrieved ∩ relevant| / |relevant|. 0.0 if relevant is empty.
    raise NotImplementedError


def mrr(list_of_retrieved, list_of_relevant):
    # Mean over questions of 1 / (rank of the first relevant id), ranks from 1; 0 for a question with no relevant id
    # in its list. 0.0 for an empty input.
    raise NotImplementedError


def ndcg_at_k(retrieved, gains, k):
    # gains: dict id -> relevance grade (missing ids have grade 0). Gain = the grade itself.
    # DCG@k = sum over the first k ranks i = 1..k of grade / log2(i + 1).
    # IDCG@k = DCG@k of the best possible order (the k largest grades in gains). Return DCG / IDCG, or 0.0 if IDCG = 0.
    raise NotImplementedError
