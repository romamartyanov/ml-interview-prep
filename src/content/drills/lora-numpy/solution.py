import numpy as np

# Convention (same as torch.nn.Linear):
#   W: (d_out, d_in), frozen.  x: (..., d_in).  y: (..., d_out).
#   A: (r, d_in), B: (d_out, r), scale = alpha / r.
#   y = x @ W.T + scale * (x @ A.T) @ B.T


class LoRALinear:
    def __init__(self, W, r, alpha, rng=None):
        rng = rng if rng is not None else np.random.default_rng(0)
        self.W = np.array(W, dtype=float)          # a copy: merge() must not touch the caller's array
        d_out, d_in = self.W.shape
        self.r, self.alpha = r, alpha
        self.scale = alpha / r
        # A random (the paper uses a Gaussian; PEFT uses Kaiming-uniform), B zero:
        # then B @ A = 0 and the layer starts exactly as the base layer.
        self.A = rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(r, d_in))
        self.B = np.zeros((d_out, r))
        self.merged = False

    def forward(self, x):
        y = x @ self.W.T
        if not self.merged:
            y = y + self.scale * (x @ self.A.T) @ self.B.T   # never build the full B @ A here
        return y

    def num_trainable_params(self):
        return self.A.size + self.B.size                   # r * (d_in + d_out)

    def merge(self):
        if not self.merged:
            self.W += self.scale * self.B @ self.A
            self.merged = True

    def unmerge(self):
        if self.merged:
            self.W -= self.scale * self.B @ self.A
            self.merged = False

    def backward(self, x, grad_y):
        h = x @ self.A.T                                   # (n, r)
        dB = self.scale * grad_y.T @ h                     # (d_out, r)
        dh = self.scale * grad_y @ self.B                  # (n, r)
        dA = dh.T @ x                                      # (r, d_in)
        dx = grad_y @ self.W + dh @ self.A                 # through the frozen W and through the adapter
        return dx, dA, dB
