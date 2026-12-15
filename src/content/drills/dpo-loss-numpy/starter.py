import numpy as np

# Shapes:
#   logits: (B, T, V)  scores for every vocabulary token at every position (already shifted:
#                      logits[:, t] is the prediction for labels[:, t])
#   labels: (B, T)     integer token ids (valid ids everywhere, also at padding)
#   mask:   (B, T)     1 for response tokens that count in the loss, 0 for prompt and padding


def token_logprobs(logits, labels):
    # log p(labels[b, t]) at every position, shape (B, T)
    # stable log-softmax: subtract the max over V before exp; then pick the label's entry
    raise NotImplementedError


def sequence_logprob(logits, labels, mask):
    # sum of token log-probs over response tokens only, shape (B,)
    raise NotImplementedError


def sft_loss(logits, labels, mask):
    # mean negative log-likelihood over all unmasked tokens in the batch (a scalar)
    raise NotImplementedError


def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta):
    # inputs: sequence log-probs, shape (B,)
    # rewards = beta * (policy log-prob - reference log-prob)
    # loss = mean over the batch of -log sigmoid(chosen_reward - rejected_reward), computed stably
    # return (loss, chosen_rewards, rejected_rewards)
    raise NotImplementedError
