"""Federated averaging (FedAvg) and a centralised reference run.

One FedAvg round:
  1. the server picks some clients
  2. each picked client downloads the global model and trains on its own data
  3. each client uploads its trained model
  4. the server averages the uploads, weighted by how much data each client has
"""
import numpy as np

from .metrics import evaluate
from .model import copy_params, init_params, loss_and_grads, num_bytes, param_distance


def local_train(params, x, y, epochs, lr, batch_size, rng):
    """Plain mini-batch SGD on one client's data. Returns a NEW model; the input is untouched."""
    params = copy_params(params)
    n = len(y)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = order[start:start + batch_size]
            _, grads = loss_and_grads(params, x[batch], y[batch])
            for p, g in zip(params, grads):
                p -= lr * g
    return params


def fedavg(client_params, client_sizes):
    """Average the clients' models, each weighted by its number of samples."""
    total = float(sum(client_sizes))
    return [
        sum(p[i] * (n / total) for p, n in zip(client_params, client_sizes))
        for i in range(len(client_params[0]))
    ]


def run_federated(clients, x_test, y_test, n_classes, rounds, clients_per_round,
                  local_epochs, lr, batch_size, hidden, seed):
    """Run FedAvg. `clients` is a list of (x, y) pairs, one per client.

    Returns (final_global_model, history). history has one dict per round with
    test metrics, cumulative bytes up/down, and `client_drift`: the mean distance
    between each client's trained model and the global model it started from
    (bigger = clients pulled further apart).
    """
    rng = np.random.default_rng(seed)
    global_params = init_params(x_test.shape[1], hidden, n_classes, rng)
    model_bytes = num_bytes(global_params)
    bytes_up = bytes_down = 0
    history = []
    for r in range(1, rounds + 1):
        chosen = rng.choice(len(clients), size=clients_per_round, replace=False)
        updated, sizes = [], []
        for c in chosen:
            x_c, y_c = clients[c]
            if len(y_c) == 0:
                continue
            updated.append(local_train(global_params, x_c, y_c, local_epochs, lr, batch_size, rng))
            sizes.append(len(y_c))
            bytes_down += model_bytes   # client downloads the global model
            bytes_up += model_bytes     # client uploads its trained model
        drift = float(np.mean([param_distance(u, global_params) for u in updated]))
        global_params = fedavg(updated, sizes)
        history.append({"round": r, **evaluate(global_params, x_test, y_test, n_classes),
                        "bytes_up": bytes_up, "bytes_down": bytes_down, "client_drift": drift})
    return global_params, history


def run_centralized(x, y, x_test, y_test, n_classes, epochs, lr, batch_size, hidden, seed):
    """Reference: train one model on ALL the data pooled together (what FL tries to match)."""
    rng = np.random.default_rng(seed)
    params = init_params(x.shape[1], hidden, n_classes, rng)
    params = local_train(params, x, y, epochs, lr, batch_size, rng)
    return params, evaluate(params, x_test, y_test, n_classes)
