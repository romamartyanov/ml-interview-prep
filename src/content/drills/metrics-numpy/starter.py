import numpy as np

# y_true: 0/1 labels. y_score / prob: model scores or probabilities. Inputs may be lists or arrays; do not modify them.


def confusion(y_true, y_score, threshold):
    # score >= threshold means "positive"; return Python ints (tp, fp, fn, tn)
    raise NotImplementedError


def precision_recall_f1(tp, fp, fn):
    # return floats (precision, recall, f1); any 0/0 gives 0.0
    raise NotImplementedError


def roc_auc(y_true, y_score):
    # rank-based (Mann–Whitney), ties count half, O(n log n); nan if only one class is present
    raise NotImplementedError


def average_precision(y_true, y_score):
    # sum over thresholds (high to low) of (R_n - R_{n-1}) * P_n; equal scores form one threshold
    # 0.0 if there are no positives
    raise NotImplementedError


def ece(y_true, prob, n_bins=10):
    # equal-width bins on [0, 1]: bin = floor(p * n_bins), p = 1 goes into the last bin
    # sum over non-empty bins of (bin size / N) * |mean(y) - mean(p)|
    raise NotImplementedError


def ndcg_at_k(relevance, k):
    # relevance grades in ranked order; gain 2**rel - 1, discount 1 / log2(rank + 1); 0.0 if ideal DCG is 0
    raise NotImplementedError


def mrr(rankings):
    # rankings: list of ranked relevance lists (any grade > 0 is relevant); mean of 1 / rank of the first hit
    raise NotImplementedError
