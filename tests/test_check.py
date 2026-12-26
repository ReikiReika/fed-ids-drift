"""Tests for fedids.check, using small files in the NSL-KDD format."""
import numpy as np
import pandas as pd

from fedids.check import EXPECTED_COLUMNS, main
from fedids.data import FEATURES


def _write(path, labels, n_columns=EXPECTED_COLUMNS):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(len(labels), n_columns)))
    for i, name in enumerate(FEATURES):
        if name == "protocol_type":
            df[i] = "tcp"
        elif name == "service":
            df[i] = "http"
        elif name == "flag":
            df[i] = "SF"
    if n_columns == EXPECTED_COLUMNS:
        df[len(FEATURES)] = labels
    df.to_csv(path, header=False, index=False)


def test_good_files_pass_and_counts_are_printed(tmp_path, capsys):
    _write(tmp_path / "train.txt", ["normal", "neptune", "satan", "guess_passwd", "ps"] * 4)
    _write(tmp_path / "test.txt", ["normal", "apache2", "mscan"] * 4)
    code = main([str(tmp_path / "train.txt"), str(tmp_path / "test.txt")])
    out = capsys.readouterr().out
    assert code == 0 and "OK" in out
    assert "normal" in out and "u2r" in out
    assert "only in the test file" in out        # apache2 and mscan are unseen in training


def test_wrong_column_count_is_reported(tmp_path, capsys):
    _write(tmp_path / "train.txt", ["normal"] * 5, n_columns=EXPECTED_COLUMNS - 1)
    _write(tmp_path / "test.txt", ["normal"] * 5)
    assert main([str(tmp_path / "train.txt"), str(tmp_path / "test.txt")]) == 1
    assert "columns, expected" in capsys.readouterr().out


def test_unknown_attack_name_is_reported(tmp_path, capsys):
    _write(tmp_path / "train.txt", ["normal", "brand_new_attack"] * 5)
    _write(tmp_path / "test.txt", ["normal"] * 5)
    assert main([str(tmp_path / "train.txt"), str(tmp_path / "test.txt")]) == 1
    assert "brand_new_attack" in capsys.readouterr().out
