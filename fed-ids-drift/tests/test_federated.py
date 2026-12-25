import numpy as np

from fedids.data import CLASS_NAMES, make_synthetic
from fedids.federated import fedavg, run_federated
from fedids.partition import dirichlet_partition


def test_fedavg_is_a_weighted_average():
    a = [np.array([0.0, 0.0], dtype=np.float32)]
    b = [np.array([4.0, 8.0], dtype=np.float32)]
    out = fedavg([a, b], [1, 3])          # b has 3x the data, so it gets 3/4 of the weight
    assert np.allclose(out[0], [3.0, 6.0])


def test_federated_training_learns_on_synthetic_data():
    x_tr, y_tr, x_te, y_te = make_synthetic(n_samples=6000, seed=0)
    parts = dirichlet_partition(y_tr, 5, alpha=10.0, seed=0)
    clients = [(x_tr[i], y_tr[i]) for i in parts]
    _, hist = run_federated(clients, x_te, y_te, len(CLASS_NAMES), rounds=8, clients_per_round=5,
                            local_epochs=1, lr=0.05, batch_size=64, hidden=32, seed=0)
    assert hist[-1]["accuracy"] > 0.8
    assert hist[-1]["accuracy"] > hist[0]["accuracy"] - 0.05   # not getting worse
    assert hist[-1]["bytes_up"] == 8 * 5 * (20 * 32 + 32 + 32 * 5 + 5) * 4
    assert hist[-1]["client_drift"] > 0
