import numpy as np

from fedids.partition import class_count_table, dirichlet_partition


def _labels():
    rng = np.random.default_rng(0)
    return rng.choice(5, size=5000, p=[0.5, 0.3, 0.12, 0.06, 0.02])


def test_every_sample_goes_to_exactly_one_client():
    y = _labels()
    parts = dirichlet_partition(y, n_clients=10, alpha=0.5, seed=1)
    all_idx = np.concatenate(parts)
    assert len(all_idx) == len(y)
    assert len(np.unique(all_idx)) == len(y)


def test_no_client_is_smaller_than_min_size():
    y = _labels()
    parts = dirichlet_partition(y, n_clients=10, alpha=0.5, seed=1, min_size=25)
    assert min(len(p) for p in parts) >= 25


def test_same_seed_gives_same_split():
    y = _labels()
    a = dirichlet_partition(y, 10, 0.5, seed=3)
    b = dirichlet_partition(y, 10, 0.5, seed=3)
    assert all(np.array_equal(i, j) for i, j in zip(a, b))


def test_small_alpha_is_more_skewed_than_large_alpha():
    y = _labels()

    def skew(alpha):
        parts = dirichlet_partition(y, 10, alpha, seed=2)
        table = class_count_table(y, parts, 5)
        return float(np.mean(table.max(axis=1) / table.sum(axis=1)))  # share of each client's biggest class

    assert skew(0.1) > skew(100.0)


def test_class_count_table_adds_up():
    y = _labels()
    parts = dirichlet_partition(y, 10, 1.0, seed=0)
    table = class_count_table(y, parts, 5)
    assert table.sum() == len(y)
    assert np.array_equal(table.sum(axis=0), np.bincount(y, minlength=5))
