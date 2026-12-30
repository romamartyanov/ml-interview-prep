import numpy as np

# numpy only. Each "rank" (one GPU) is one element of a Python list.
# Work in float64. Return NEW arrays; do not modify inputs in place.


def ring_all_reduce(grads):
    # grads: list of N arrays with the same shape, one per rank
    # flatten each into a private copy and split the positions into N chunks with np.array_split (sizes may differ by 1)
    # reduce-scatter, steps s = 0 .. N-2: rank r sends chunk (r - s) % N to rank (r + 1) % N, which ADDS it to its copy
    #   (all ranks send at the same time: take every message first, then deliver them)
    #   afterwards rank r holds the full sum of chunk (r + 1) % N
    # all-gather, steps s = 0 .. N-2: rank r sends chunk (r + 1 - s) % N to rank (r + 1) % N, which OVERWRITES its copy
    # count how many numbers each rank sends
    # returns (outputs, sent): outputs = N arrays with the input shape, all equal to the sum; sent = list of N ints
    raise NotImplementedError


def reduce_scatter(grads):
    # grads: list of N arrays with the same shape
    # returns a list of N 1-D arrays: element r = the sum over ranks of chunk r of the flattened grads
    #   (chunks in np.array_split order)
    raise NotImplementedError


def all_gather(shards):
    # shards: list of N 1-D arrays (sizes may differ), shard r lives on rank r
    # returns a list of N arrays: every rank gets the full concatenation, each in its own array
    raise NotImplementedError


def zero_memory_gb(n_params, n_gpus, stage):
    # model-state memory per GPU in GB (1 GB = 1e9 bytes), mixed-precision Adam = 16 bytes per parameter:
    #   2 (bf16 weights) + 2 (bf16 grads) + 12 (fp32 master weights, Adam m, Adam v)
    # stage 0 (DDP): nothing sharded; 1: optimizer states sharded; 2: + grads sharded; 3: + weights sharded
    # stage not in {0, 1, 2, 3} or n_gpus < 1 -> ValueError
    raise NotImplementedError


def tensor_parallel_mlp(x, W1, W2, t):
    # dense MLP: y = relu(x @ W1) @ W2, with x (..., d), W1 (d, h), W2 (h, d)
    # split the h hidden units into t groups with np.array_split; rank i owns group cols_i
    # rank i computes partial_i = relu(x @ W1[:, cols_i]) @ W2[cols_i, :]
    # "all-reduce": y = sum of the partials
    # returns (y, partials)
    raise NotImplementedError


def pipeline_bubble(p, m, v=1):
    # p pipeline stages, m micro-batches per step, v model chunks per GPU (v = 1: GPipe / 1F1B; v > 1: interleaved)
    # idealised model: all stages take the same time, communication is free
    # returns (bubble / total time, bubble / useful compute time)
    # p < 1, m < 1 or v < 1 -> ValueError
    raise NotImplementedError
