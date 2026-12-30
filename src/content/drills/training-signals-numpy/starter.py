import numpy as np

# Inputs may be Python lists or numpy arrays. Do not modify them.


def kl_estimates(logp_policy, logp_ref):
    # logp_policy, logp_ref: log-probs of the SAMPLED tokens (sampled from the policy), same shape, any number of dims
    # log r = logp_ref - logp_policy;  k1 = -log r;  k3 = (r - 1) - log r
    # return floats (mean of k1, mean of k3) over all tokens
    raise NotImplementedError


def dpo_monitor(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta):
    # inputs: summed sequence log-probs per pair, shape (B,), under the policy (pol_*) and the frozen reference (ref_*)
    # implicit rewards: r_c = beta * (pol_chosen - ref_chosen), r_r = beta * (pol_rejected - ref_rejected)
    # return a dict of floats (means over the batch):
    #   "reward_chosen", "reward_rejected": mean r_c, mean r_r
    #   "margin": mean(r_c - r_r);  "accuracy": fraction of pairs with r_c > r_r (strictly)
    #   "logp_change_chosen", "logp_change_rejected": mean(pol - ref) for chosen and for rejected (no beta)
    #   "both_falling": bool, True when both mean log-prob changes are < 0
    raise NotImplementedError


def ema_update(ema, params, decay):
    # return a NEW array: decay * ema + (1 - decay) * params  (do not change ema in place)
    raise NotImplementedError


def ema_bias_corrected(ema, decay, step):
    # for an EMA that started at 0 and has had `step` updates (step >= 1): ema / (1 - decay ** step)
    raise NotImplementedError


def mc_loglik_choice(option_logprobs, option_lengths, normalize):
    # option_logprobs[k]: summed log-prob of option k's continuation; option_lengths[k]: its length in tokens
    # if normalize: score = logprob / length (per-token average), else score = logprob
    # return the index (int) of the highest score; on a tie, the first one
    raise NotImplementedError


def mc_accuracy(list_of_logprobs, list_of_lengths, answers, normalize):
    # one entry per question (questions may have different numbers of options); answers[q] = index of the right option
    # return the fraction (float) of questions where mc_loglik_choice picks the right option
    raise NotImplementedError


def best_checkpoint(metric, mode="max", patience=None, min_delta=0.0):
    # metric[i]: held-out score at evaluation i; mode "max" (accuracy) or "min" (loss)
    # patience None: stop_index = last index. Otherwise keep a reference = value at the last improvement (start: metric[0]);
    #   an evaluation improves if it beats the reference by MORE than min_delta (then it becomes the reference);
    #   stop_index = the first evaluation that makes `patience` evaluations in a row without improvement (else the last index)
    # best_index = best value among evaluations 0..stop_index (the first one on a tie)
    # return ints (best_index, stop_index)
    raise NotImplementedError
