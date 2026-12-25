"""A small MLP written in plain NumPy: input -> 64 ReLU units -> class scores.

Parameters are a list [W1, b1, W2, b2] of arrays. Keeping them as a plain list
makes federated averaging trivial (average each array) and makes the bytes sent
per round easy to count. The backward pass is written out by hand and is checked
against finite differences in tests/test_model.py.
"""
import numpy as np


def init_params(n_in, n_hidden, n_classes, rng, dtype=np.float32):
    """He initialisation: weights ~ Normal(0, sqrt(2 / fan_in)), biases 0."""
    w1 = rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_hidden)).astype(dtype)
    b1 = np.zeros(n_hidden, dtype=dtype)
    w2 = rng.normal(0.0, np.sqrt(2.0 / n_hidden), (n_hidden, n_classes)).astype(dtype)
    b2 = np.zeros(n_classes, dtype=dtype)
    return [w1, b1, w2, b2]


def forward(params, x):
    """Return the class scores (logits) and the values the backward pass needs."""
    w1, b1, w2, b2 = params
    z1 = x @ w1 + b1             # (n, hidden) before the activation
    h = np.maximum(z1, 0)        # ReLU
    logits = h @ w2 + b2         # (n, classes)
    return logits, (z1, h)


def softmax(logits):
    """Row-wise softmax. Subtracting the row max stops exp() from overflowing."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def loss_and_grads(params, x, y):
    """Mean cross-entropy loss over the batch and its gradient for every parameter."""
    w1, b1, w2, b2 = params
    n = x.shape[0]
    logits, (z1, h) = forward(params, x)
    probs = softmax(logits)
    loss = float(-np.log(probs[np.arange(n), y] + 1e-12).mean())

    d_logits = probs.copy()
    d_logits[np.arange(n), y] -= 1.0      # softmax + cross-entropy gives (probs - one_hot)
    d_logits /= n                          # because the loss is a mean over the batch
    g_w2 = h.T @ d_logits
    g_b2 = d_logits.sum(axis=0)
    d_h = d_logits @ w2.T
    d_z1 = d_h * (z1 > 0)                  # ReLU passes gradient only where it was active
    g_w1 = x.T @ d_z1
    g_b1 = d_z1.sum(axis=0)
    return loss, [g_w1, g_b1, g_w2, g_b2]


def predict(params, x):
    """Predicted class id for every row of x."""
    return forward(params, x)[0].argmax(axis=1)


def copy_params(params):
    return [p.copy() for p in params]


def num_bytes(params):
    """Size of the model on the wire, assuming 4 bytes (float32) per number."""
    return int(sum(p.size for p in params)) * 4


def param_distance(a, b):
    """Euclidean distance between two models, treating all parameters as one long vector."""
    return float(np.sqrt(sum(float(((pa - pb) ** 2).sum()) for pa, pb in zip(a, b))))
