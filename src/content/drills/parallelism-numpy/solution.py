import numpy as np


def ring_all_reduce(grads):
    N = len(grads)
    shape = np.shape(grads[0])
    bufs = [np.array(g, dtype=float).ravel() for g in grads]           # private copies: inputs stay untouched
    idx = np.array_split(np.arange(bufs[0].size), N)                    # chunk c = elements idx[c] (sizes may differ by 1)
    sent = [0] * N
    # reduce-scatter: at step s rank r sends chunk (r - s) % N to rank r + 1, which adds it to its own copy
    for s in range(N - 1):
        msgs = [(r, (r - s) % N, bufs[r][idx[(r - s) % N]].copy()) for r in range(N)]  # all ranks send at the same time
        for r, c, data in msgs:
            bufs[(r + 1) % N][idx[c]] += data
            sent[r] += data.size
    # now rank r holds the full sum of chunk (r + 1) % N
    # all-gather: at step s rank r sends chunk (r + 1 - s) % N to rank r + 1, which overwrites its copy
    for s in range(N - 1):
        msgs = [(r, (r + 1 - s) % N, bufs[r][idx[(r + 1 - s) % N]].copy()) for r in range(N)]
        for r, c, data in msgs:
            bufs[(r + 1) % N][idx[c]] = data
            sent[r] += data.size
    return [b.reshape(shape) for b in bufs], sent


def reduce_scatter(grads):
    N = len(grads)
    flat = [np.asarray(g, dtype=float).ravel() for g in grads]
    idx = np.array_split(np.arange(flat[0].size), N)
    return [sum(f[idx[r]] for f in flat) for r in range(N)]             # rank r keeps only the sum of its own chunk r


def all_gather(shards):
    full = np.concatenate([np.asarray(s, dtype=float).ravel() for s in shards])
    return [full.copy() for _ in shards]                                # every rank gets its own full copy


def zero_memory_gb(n_params, n_gpus, stage):
    if stage not in (0, 1, 2, 3):
        raise ValueError(f"stage must be 0, 1, 2 or 3, got {stage}")
    if n_gpus < 1:
        raise ValueError(f"n_gpus must be >= 1, got {n_gpus}")
    P, N = float(n_params), float(n_gpus)
    # bf16/fp16 weights 2 B + grads 2 B + fp32 master weights, Adam m and v 4 + 4 + 4 = 12 B
    bytes_per_gpu = {
        0: 16 * P,                     # DDP: every GPU keeps everything
        1: 4 * P + 12 * P / N,         # shard the optimizer states
        2: 2 * P + 14 * P / N,         # ... and the gradients
        3: 16 * P / N,                 # ... and the weights (FSDP full shard)
    }[stage]
    return bytes_per_gpu / 1e9


def tensor_parallel_mlp(x, W1, W2, t):
    x, W1, W2 = (np.asarray(a, dtype=float) for a in (x, W1, W2))
    cols = np.array_split(np.arange(W1.shape[1]), t)                    # hidden units owned by each rank
    partials = [np.maximum(x @ W1[:, c], 0.0) @ W2[c, :] for c in cols]  # W1 by columns, W2 by rows: no talk until here
    y = sum(partials)                                                   # the one all-reduce
    return y, partials


def pipeline_bubble(p, m, v=1):
    if p < 1 or m < 1 or v < 1:
        raise ValueError("p, m and v must all be >= 1")
    idle = (p - 1) / v                                                  # bubble, in units of one micro-batch on the full pipeline
    return idle / (m + idle), idle / m
