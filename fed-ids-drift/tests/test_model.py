import numpy as np

from fedids.model import init_params, loss_and_grads, num_bytes, param_distance, softmax


def test_softmax_rows_sum_to_one_and_survive_large_numbers():
    p = softmax(np.array([[1000.0, 1001.0, 999.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all(np.isfinite(p))


def test_gradients_match_finite_differences():
    """The hand-written backward pass must agree with a numerical derivative."""
    rng = np.random.default_rng(0)
    params = init_params(6, 8, 4, rng, dtype=np.float64)
    x = rng.normal(size=(12, 6))
    y = rng.integers(0, 4, size=12)
    _, grads = loss_and_grads(params, x, y)
    eps = 1e-6
    for p, g in zip(params, grads):
        # check a handful of entries of each parameter array
        for flat in rng.choice(p.size, size=min(5, p.size), replace=False):
            idx = np.unravel_index(flat, p.shape)
            old = p[idx]
            p[idx] = old + eps
            up, _ = loss_and_grads(params, x, y)
            p[idx] = old - eps
            down, _ = loss_and_grads(params, x, y)
            p[idx] = old
            numeric = (up - down) / (2 * eps)
            assert abs(numeric - g[idx]) < 1e-5, (idx, numeric, g[idx])


def test_num_bytes_counts_float32_parameters():
    params = init_params(10, 4, 3, np.random.default_rng(0))
    assert num_bytes(params) == (10 * 4 + 4 + 4 * 3 + 3) * 4


def test_param_distance_is_zero_for_same_model():
    params = init_params(10, 4, 3, np.random.default_rng(0))
    assert param_distance(params, params) == 0.0
