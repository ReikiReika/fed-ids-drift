"""The real NSL-KDD files are not in the repo, so these tests build small files in the same format."""
import numpy as np
import pandas as pd
import pytest

from fedids.data import CLASS_NAMES, FEATURES, CATEGORICAL, load_nsl_kdd


def _fake_nsl_kdd(path, labels, seed):
    rng = np.random.default_rng(seed)
    n = len(labels)
    cols = {}
    for name in FEATURES:
        if name == "protocol_type":
            cols[name] = rng.choice(["tcp", "udp", "icmp"], n)
        elif name == "service":
            cols[name] = rng.choice(["http", "ftp", "smtp"], n)
        elif name == "flag":
            cols[name] = rng.choice(["SF", "S0", "REJ"], n)
        else:
            cols[name] = rng.normal(size=n)
    cols["label"] = labels
    cols["difficulty"] = 10
    pd.DataFrame(cols).to_csv(path, header=False, index=False)


def test_loader_shapes_and_label_mapping(tmp_path):
    train_labels = ["normal", "neptune", "satan", "guess_passwd", "buffer_overflow"] * 20
    test_labels = ["normal", "apache2", "mscan", "named", "ps"] * 10   # names not seen in training
    _fake_nsl_kdd(tmp_path / "train.txt", train_labels, 0)
    _fake_nsl_kdd(tmp_path / "test.txt", test_labels, 1)
    x_tr, y_tr, x_te, y_te = load_nsl_kdd(tmp_path / "train.txt", tmp_path / "test.txt")
    assert x_tr.dtype == np.float32 and x_tr.shape[0] == 100 and x_te.shape[0] == 50
    assert x_tr.shape[1] == x_te.shape[1]                       # same columns after encoding
    assert x_tr.shape[1] == (len(FEATURES) - len(CATEGORICAL)) + 3 + 3 + 3
    assert list(y_tr[:5]) == [0, 1, 2, 3, 4]                     # normal, dos, probe, r2l, u2r
    assert list(y_te[:5]) == [0, 1, 2, 3, 4]
    assert set(y_tr) <= set(range(len(CLASS_NAMES)))


def test_unknown_attack_name_fails_loudly(tmp_path):
    _fake_nsl_kdd(tmp_path / "train.txt", ["normal", "brand_new_attack"] * 10, 0)
    _fake_nsl_kdd(tmp_path / "test.txt", ["normal"] * 10, 1)
    with pytest.raises(ValueError, match="brand_new_attack"):
        load_nsl_kdd(tmp_path / "train.txt", tmp_path / "test.txt")
