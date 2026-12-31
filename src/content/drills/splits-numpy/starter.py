import hashlib

import numpy as np

# Inputs may be Python lists or numpy arrays. Do not modify them.


def group_kfold(groups, k):
    # groups: 1-D ids (int or str), one per row. Return an int array fold (one entry per row) with values 0..k-1:
    #   - every group goes into exactly one fold
    #   - greedy balance: groups by size, biggest first (equal sizes: in np.unique order of the ids);
    #     put each group into the fold with the fewest rows so far (ties -> lowest fold index)
    # ValueError if k > number of distinct groups
    raise NotImplementedError


def time_series_splits(n, n_splits, test_size, gap=0):
    # rows 0..n-1 are in time order. Return a list of n_splits pairs (train_idx, test_idx), numpy int arrays:
    #   - test blocks: the last n_splits blocks of test_size rows, oldest first
    #   - train: every row before the test block, minus the `gap` rows right before it
    # ValueError if the first train set would be empty
    raise NotImplementedError


def stable_split(ids, test_percent, salt=""):
    # an id goes to test iff  int(sha256((salt + str(id)).encode()).hexdigest(), 16) % 100 < test_percent
    # return a boolean numpy mask (True = test), one entry per id
    raise NotImplementedError


def near_duplicates(train_emb, test_emb, threshold):
    # rows are embedding vectors. For each test row: the index of the train row with the highest cosine
    # similarity if that similarity >= threshold, else -1 (ties -> lowest train index). Return an int array.
    # vectorised: normalise rows, one matrix product. A zero vector has similarity 0 with everything.
    raise NotImplementedError


def dedup_rate(train_emb, test_emb, threshold):
    # float: share of test rows that have a near-duplicate in train (0.0 for an empty test set)
    raise NotImplementedError


def nearest_centroid_fit_predict(X_train, y_train, X_test):
    # Given (not part of the task): predict the class whose training mean is closest (Euclidean).
    classes = np.unique(y_train)
    centroids = np.stack([X_train[y_train == c].mean(axis=0) for c in classes])
    d2 = ((X_test[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return classes[np.argmin(d2, axis=1)]


def cv_score_with_selection(X, y, k_features, folds, select_inside=True):
    # X: (n, p) features, y: 0/1 labels, folds[i] = fold id of row i. For each fold f (in np.unique order):
    #   train = rows with folds != f, test = rows with folds == f
    #   score every feature by |Pearson correlation with y| on the train rows (select_inside=True)
    #   or on ALL rows (select_inside=False: the classic mistake); a constant feature scores 0
    #   keep the k_features best columns, fit nearest_centroid_fit_predict on the train rows, accuracy on test
    # return the plain mean of the fold accuracies (float)
    raise NotImplementedError
