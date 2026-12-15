import numpy as np

# Shapes:
#   logits: (B, T, V)  scores for every vocabulary token at every position (already shifted:
#                      logits[:, t] is the prediction for labels[:, t])
#   labels: (B, T)     integer token ids (valid ids everywhere, also at padding)
#   mask:   (B, T)     1 for response tokens that count in the loss, 0 for prompt and padding


def token_logprobs(logits, labels):
    logits = np.asarray(logits, dtype=float)
    z = logits - logits.max(axis=-1, keepdims=True)              # largest score becomes 0: exp never overflows
    log_z = np.log(np.exp(z).sum(axis=-1, keepdims=True))        # log of the softmax denominator
    logp = z - log_z                                              # log-softmax, shape (B, T, V)
    idx = np.asarray(labels)[..., None]                           # (B, T, 1)
    return np.take_along_axis(logp, idx, axis=-1)[..., 0]         # (B, T)


def sequence_logprob(logits, labels, mask):
    lp = token_logprobs(logits, labels)
    return (lp * mask).sum(axis=-1)                               # prompt and padding count as 0


def sft_loss(logits, labels, mask):
    lp = token_logprobs(logits, labels)
    mask = np.asarray(mask, dtype=float)
    return float(-(lp * mask).sum() / max(mask.sum(), 1.0))       # mean over tokens, not over sequences


def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta):
    chosen_rewards = beta * (np.asarray(pi_chosen, dtype=float) - ref_chosen)
    rejected_rewards = beta * (np.asarray(pi_rejected, dtype=float) - ref_rejected)
    margin = chosen_rewards - rejected_rewards
    losses = np.logaddexp(0.0, -margin)                           # -log sigmoid(m) = log(1 + e^-m), stable
    return float(losses.mean()), chosen_rewards, rejected_rewards
