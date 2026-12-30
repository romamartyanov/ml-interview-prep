import numpy as np


def accuracy_ci(correct, z=1.96):
    c = np.asarray(correct, dtype=float)
    acc = c.mean()
    half = z * np.sqrt(acc * (1 - acc) / len(c))      # z times the standard error of a proportion
    return float(acc), float(acc - half), float(acc + half)


def paired_bootstrap(a, b, n_boot=2000, seed=0):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)   # one difference per question
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))          # same indices for both models
    boot = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def cohen_kappa(x, y):
    x, y = np.asarray(x), np.asarray(y)
    labels = np.union1d(x, y)                                     # labels used by either rater
    p_o = np.mean(x == y)
    p_e = sum(np.mean(x == k) * np.mean(y == k) for k in labels)
    if p_e >= 1.0 - 1e-12:                                        # both raters gave one same label to everything
        return 1.0
    return float((p_o - p_e) / (1 - p_e))


def debias_pairwise(v_ab, v_ba):
    v_ab = np.asarray(v_ab, dtype=float)
    v_ba = np.asarray(v_ba, dtype=float)
    a_wins_ab = v_ab                  # A shown first: picking the first answer means picking A
    a_wins_ba = 1 - v_ba              # B shown first: A wins when the judge picks the second answer
    scores = (a_wins_ab + a_wins_ba) / 2
    bias_rate = float(np.mean((v_ab == 1) & (v_ba == 1)))
    return scores, bias_rate


def bradley_terry(wins, n_iter=200):
    w = np.array(wins, dtype=float)                               # copy: never edit the caller's matrix
    np.fill_diagonal(w, 0.0)                                      # a model never plays itself
    n = w + w.T                                                   # games played between i and j
    total_wins = w.sum(axis=1)
    p = np.ones(len(w))
    for _ in range(n_iter):
        p = total_wins / (n / (p[:, None] + p[None, :])).sum(axis=1)
        p = p / np.exp(np.mean(np.log(p)))                        # geometric mean = 1
    return p


def elo_scale(p):
    return 400 * np.log10(p) + 1000


def faithfulness(claim_supported):
    per_answer = [np.mean(c) for c in claim_supported if len(c) > 0]
    if not per_answer:
        return float("nan")
    return float(np.mean(per_answer))
