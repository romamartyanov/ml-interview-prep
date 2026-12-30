import numpy as np


def kl_estimates(logp_policy, logp_ref):
    log_r = np.asarray(logp_ref, dtype=float) - np.asarray(logp_policy, dtype=float)  # log(p_ref / p_policy)
    k1 = -log_r                                                   # unbiased, negative whenever the reference likes the token more
    k3 = np.expm1(log_r) - log_r                                  # (r - 1) - log r: unbiased and >= 0 (log x <= x - 1)
    return float(k1.mean()), float(k3.mean())


def dpo_monitor(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta):
    d_c = np.asarray(pol_chosen, dtype=float) - np.asarray(ref_chosen, dtype=float)      # change of log p(chosen)
    d_r = np.asarray(pol_rejected, dtype=float) - np.asarray(ref_rejected, dtype=float)  # change of log p(rejected)
    r_c, r_r = beta * d_c, beta * d_r                             # implicit rewards
    return {
        "reward_chosen": float(r_c.mean()),
        "reward_rejected": float(r_r.mean()),
        "margin": float((r_c - r_r).mean()),
        "accuracy": float((r_c > r_r).mean()),                    # a tie (policy == reference) is not a win
        "logp_change_chosen": float(d_c.mean()),
        "logp_change_rejected": float(d_r.mean()),
        "both_falling": bool(d_c.mean() < 0 and d_r.mean() < 0),
    }


def ema_update(ema, params, decay):
    return decay * np.asarray(ema, dtype=float) + (1.0 - decay) * np.asarray(params, dtype=float)  # a new array


def ema_bias_corrected(ema, decay, step):
    return np.asarray(ema, dtype=float) / (1.0 - decay ** step)   # step = number of updates since ema = 0


def mc_loglik_choice(option_logprobs, option_lengths, normalize):
    scores = np.asarray(option_logprobs, dtype=float)
    if normalize:
        scores = scores / np.asarray(option_lengths, dtype=float)  # average log-prob per token
    return int(np.argmax(scores))                                 # np.argmax keeps the first of equal scores


def mc_accuracy(list_of_logprobs, list_of_lengths, answers, normalize):
    hits = [mc_loglik_choice(lp, n, normalize) == a for lp, n, a in zip(list_of_logprobs, list_of_lengths, answers)]
    return float(np.mean(hits))


def best_checkpoint(metric, mode="max", patience=None, min_delta=0.0):
    if mode not in ("max", "min"):
        raise ValueError("mode must be 'max' or 'min'")
    s = np.asarray(metric, dtype=float) * (1.0 if mode == "max" else -1.0)  # now larger is always better
    stop = len(s) - 1
    if patience is not None:
        ref, wait = s[0], 0                                       # reference value of the last real improvement
        for i in range(1, len(s)):
            if s[i] - ref > min_delta:
                ref, wait = s[i], 0
            else:
                wait += 1
                if wait >= patience:
                    stop = i
                    break
    best = int(np.argmax(s[: stop + 1]))                          # evaluations after the stop never ran
    return best, stop
