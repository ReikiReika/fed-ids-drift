"""Splitting a dataset across federated clients.

The standard way to make non-IID data: for every class, draw how that class is
shared among clients from a Dirichlet(alpha) distribution.
  alpha large (e.g. 100) -> every client gets about the same class mix (near IID)
  alpha small (e.g. 0.1) -> each class lands on a few clients (very non-IID)
"""
import numpy as np


def dirichlet_partition(y, n_clients, alpha, seed=0, min_size=10, max_tries=1000):
    """Return a list of n_clients index arrays (indices into y).

    Every sample goes to exactly one client. Retries with a fresh draw until
    every client has at least min_size samples, so no client is empty.
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    for _ in range(max_tries):
        client_idx = [[] for _ in range(n_clients)]
        for c in classes:
            idx_c = np.where(y == c)[0]
            rng.shuffle(idx_c)
            # share of this class that each client receives; sums to 1
            shares = rng.dirichlet(alpha * np.ones(n_clients))
            # turn shares into cut points inside idx_c, e.g. [0.2, 0.5, 0.3] -> cuts at 20% and 70%
            cuts = (np.cumsum(shares) * len(idx_c)).astype(int)[:-1]
            for client, part in enumerate(np.split(idx_c, cuts)):
                client_idx[client].extend(part.tolist())
        if min(len(ix) for ix in client_idx) >= min_size:
            return [np.array(sorted(ix), dtype=np.int64) for ix in client_idx]
    raise ValueError(
        f"No split with min_size={min_size} after {max_tries} tries "
        f"(alpha={alpha}, clients={n_clients}). Use a larger alpha, fewer clients or a smaller min_size."
    )


def class_count_table(y, parts, n_classes):
    """Array of shape (n_clients, n_classes): how many samples of each class each client holds."""
    table = np.zeros((len(parts), n_classes), dtype=np.int64)
    for client, idx in enumerate(parts):
        table[client] = np.bincount(y[idx], minlength=n_classes)
    return table
