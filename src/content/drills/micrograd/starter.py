import math


class Value:
    """A scalar that remembers how it was computed, so it can backpropagate."""

    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None   # set by each operation
        self._prev = set(_children)     # the Values this one was computed from
        self._op = _op

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"

    def __add__(self, other):
        # other may be a plain number: wrap it in a Value
        raise NotImplementedError

    def __mul__(self, other):
        raise NotImplementedError

    def __pow__(self, k):
        # k is a plain int or float
        raise NotImplementedError

    def tanh(self):
        raise NotImplementedError

    def relu(self):
        raise NotImplementedError

    def __neg__(self):
        raise NotImplementedError

    def __sub__(self, other):
        raise NotImplementedError

    def __truediv__(self, other):
        raise NotImplementedError

    def __radd__(self, other):   # 2 + v
        raise NotImplementedError

    def __rmul__(self, other):   # 2 * v
        raise NotImplementedError

    def __rsub__(self, other):   # 2 - v
        raise NotImplementedError

    def __rtruediv__(self, other):   # 2 / v
        raise NotImplementedError

    def backward(self):
        # 1. sort the graph topologically  2. set self.grad = 1
        # 3. call each node's _backward in reverse order
        raise NotImplementedError
