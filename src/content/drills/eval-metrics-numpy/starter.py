import numpy as np

# 0/1 arrays: 1 = the answer was correct (or the claim was supported). Inputs may be lists or arrays; do not modify them.


def accuracy_ci(correct, z=1.96):
    # return floats (acc, low, high): normal-approximation interval acc ± z * sqrt(acc * (1 - acc) / N)
    raise NotImplementedError


def paired_bootstrap(a, b, n_boot=2000, seed=0):
    # a, b: two models on the SAME questions. rng = np.random.default_rng(seed)
    # resample question indices n_boot times (the same indices for a and b), take mean(a - b) each time
    # return floats (mean(a - b), 2.5th percentile, 97.5th percentile)
    raise NotImplementedError


def cohen_kappa(x, y):
    # integer labels from two raters (e.g. LLM judge vs human): (p_o - p_e) / (1 - p_e)
    # p_e uses each rater's own label frequencies; return 1.0 when p_e == 1 (both gave one same label to everything)
    raise NotImplementedError


def debias_pairwise(v_ab, v_ba):
    # v_ab[i] = 1 if the judge picked the first answer with A shown first; v_ba[i] = 1 if it picked the first answer with B shown first
    # return (scores, bias_rate): scores = float array, per pair score for A: 1 (A wins both orders), 0 (B wins both), 0.5 (orders disagree)
    # bias_rate = fraction of pairs where the judge picked the first-shown answer in both orders
    raise NotImplementedError


def bradley_terry(wins, n_iter=200):
    # wins[i, j] = times model i beat model j; ignore the diagonal; every model has at least one win and one loss
    # MM update: p_i <- W_i / sum_{j != i} n_ij / (p_i + p_j), with W_i = total wins of i, n_ij = wins[i, j] + wins[j, i]
    # after every update rescale p so its geometric mean is 1; return p (float array)
    raise NotImplementedError


def elo_scale(p):
    # Bradley–Terry strength -> Elo-style rating: 400 * log10(p) + 1000 (works on arrays)
    raise NotImplementedError


def faithfulness(claim_supported):
    # claim_supported: list of 0/1 sequences, one per answer, one entry per claim (1 = the context supports it)
    # mean over answers of (supported claims / claims); skip answers with no claims; nan if none are left
    raise NotImplementedError
