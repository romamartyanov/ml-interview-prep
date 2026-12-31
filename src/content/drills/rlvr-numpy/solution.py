import re
from collections import Counter
from fractions import Fraction

import numpy as np

_BOX = "\\boxed{"
_TEX_FRAC = re.compile(r"([+-]?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}")
_SLASH_FRAC = re.compile(r"([+-]?\d+)/([+-]?\d+)")
_DECIMAL = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)")


def extract_answer(text):
    start = text.rfind(_BOX)                 # the LAST box wins
    if start == -1:
        return None
    i = start + len(_BOX)
    depth = 1                                # we are inside the box's opening brace
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j].strip()
    return None                              # the last box is never closed: no answer


def normalize_answer(ans):
    if ans is None:
        return None
    s = re.sub(r"\s+", "", str(ans)).replace("$", "")
    if s.endswith("."):
        s = s[:-1]
    m = _TEX_FRAC.fullmatch(s)
    if m and int(m.group(3)) != 0:
        v = Fraction(int(m.group(2)), int(m.group(3)))
        return -v if m.group(1) == "-" else v
    m = _SLASH_FRAC.fullmatch(s)
    if m and int(m.group(2)) != 0:
        return Fraction(int(m.group(1)), int(m.group(2)))
    if _DECIMAL.fullmatch(s):
        return Fraction(s)                   # exact: Fraction("0.5") == Fraction(1, 2), Fraction("3.0") == 3
    return s


def _format_ok(text):
    if text.count("<think>") != 1 or text.count("</think>") != 1:
        return False
    close = text.index("</think>")
    if text.index("<think>") > close:
        return False
    last_box = text.rfind(_BOX)
    return last_box == -1 or last_box > close


def math_reward(text, gold, format_bonus=0.1):
    pred = extract_answer(text)
    correct = pred is not None and normalize_answer(pred) == normalize_answer(gold)
    return (1.0 if correct else 0.0) + (format_bonus if _format_ok(text) else 0.0)


def _groups(rewards, group_size):
    r = np.asarray(rewards, dtype=float)
    if r.ndim != 1 or r.size == 0 or group_size < 1 or r.size % group_size != 0:
        raise ValueError(f"need a non-empty 1-D array whose length is a multiple of group_size, got shape {r.shape}, group_size {group_size}")
    return r.reshape(-1, group_size)


def grpo_advantages(rewards, group_size, eps=1e-6, scale_by_std=True):
    g = _groups(rewards, group_size)         # (num_prompts, group_size)
    adv = g - g.mean(axis=1, keepdims=True)
    if scale_by_std:
        adv = adv / (g.std(axis=1, keepdims=True) + eps)   # population std, ddof = 0
    return adv.reshape(-1)


def zero_signal_fraction(rewards, group_size):
    g = _groups(rewards, group_size)
    return float(np.mean(np.all(g == g[:, :1], axis=1)))


def p_zero_signal(q, G):
    q = np.asarray(q, dtype=float)
    if G < 1 or np.any((q < 0) | (q > 1)):
        raise ValueError("need G >= 1 and 0 <= q <= 1")
    p = q ** G + (1 - q) ** G                # all G correct, or all G wrong
    return float(p) if p.ndim == 0 else p


def prompts_needed(batch_groups, qs, G):
    useful = 1.0 - float(np.mean(p_zero_signal(np.asarray(qs, dtype=float), G)))
    if useful <= 0:
        raise ValueError("every prompt gives an all-equal group: dynamic sampling would never fill the batch")
    return batch_groups / useful


def majority_vote(answers):
    keys = [normalize_answer(a) for a in answers if a is not None]
    if not keys:
        return None
    return Counter(keys).most_common(1)[0][0]   # equal counts keep first-seen order


def maj_at_k(answers_per_problem, gold, k, rng=None):
    if len(answers_per_problem) != len(gold) or len(gold) == 0 or k < 1:
        raise ValueError("need one gold answer per problem and k >= 1")
    hits = []
    for answers, g in zip(answers_per_problem, gold):
        if len(answers) < k:
            raise ValueError(f"k = {k}, but only {len(answers)} answers were sampled")
        if rng is None:
            chosen = list(answers[:k])
        else:
            idx = np.sort(rng.choice(len(answers), size=k, replace=False))
            chosen = [answers[i] for i in idx]
        vote = majority_vote(chosen)
        hits.append(vote is not None and vote == normalize_answer(g))
    return float(np.mean(hits))
