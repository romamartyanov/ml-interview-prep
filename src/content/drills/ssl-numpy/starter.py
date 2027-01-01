import numpy as np

# numpy only. Work in float64. Return NEW arrays; do not modify inputs in place.


def dino_loss(student_logits, teacher_logits, center, tau_s=0.1, tau_t=0.04):
    # student_logits: (V_s, B, K), V_s views of the same B images; views 0..V_t-1 are the global crops
    # teacher_logits: (V_t, B, K), the teacher sees only the global crops
    # teacher target  P_t = softmax((teacher - center) / tau_t)   (last axis)
    # student         log P_s = log_softmax(student / tau_s)
    # for every teacher view i and every student view v with v != i:
    #     term = mean over the batch of  -sum_k P_t[i] * log P_s[v]
    # return the mean of all terms (a float)
    raise NotImplementedError


def update_center(center, teacher_logits, m=0.9):
    # center: (K,); teacher_logits: any shape (..., K), e.g. (V_t, B, K)
    # return m * center + (1 - m) * (mean of all teacher rows)
    raise NotImplementedError


def ema_update(teacher, student, m=0.996):
    # teacher, student: dicts name -> array with the same keys and shapes
    # return a NEW dict: m * teacher + (1 - m) * student for every tensor
    raise NotImplementedError


def vicreg_loss(z_a, z_b, lam=25.0, mu=25.0, nu=1.0, eps=1e-4, gamma=1.0):
    # z_a, z_b: (n, d) embeddings of two views
    # invariance: mean over all n*d entries of (z_a - z_b)**2   (F.mse_loss, as in the official code)
    # variance  : for each view, mean over the d dimensions of max(0, gamma - sqrt(var_j + eps)), var with ddof=1
    # covariance: for each view, C = (z - mean).T @ (z - mean) / (n - 1); sum of squared OFF-diagonal entries / d
    # return lam * inv + mu * (var_a + var_b) + nu * (cov_a + cov_b)   (a float)
    raise NotImplementedError


def random_masking(n_patches, ratio, rng):
    # MAE-style random masking of one image's patch sequence.
    # keep len_keep = int(n_patches * (1 - ratio)) patches; ratio outside [0, 1) raises ValueError
    # noise = rng.random(n_patches) (call it exactly once); ids_shuffle = argsort(noise); ids_restore = argsort(ids_shuffle)
    # return ids_keep (the first len_keep of ids_shuffle), mask (n_patches,) with 0 = keep, 1 = removed,
    # in the ORIGINAL patch order, and ids_restore
    raise NotImplementedError


def effective_rank(Z, eps=1e-12):
    # RankMe: singular values s of Z (raw, not centred); p = s / sum(s) + eps; return exp(-sum p log p)
    raise NotImplementedError


def knn_predict(train_feats, train_labels, test_feats, k=20, T=0.07, n_classes=None):
    # DINO's weighted k-NN classifier.
    # L2-normalise train and test rows; cosine similarity; take the k most similar train rows for each test row
    # (k < 1 or k > number of train rows raises ValueError)
    # each neighbour votes for its label with weight exp(similarity / T); predict the class with the largest sum
    # ties between classes: the LOWEST class index wins; n_classes=None means max(train_labels) + 1
    # return an int array (N_test,)
    raise NotImplementedError
