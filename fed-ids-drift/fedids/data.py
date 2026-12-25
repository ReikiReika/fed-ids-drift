"""Data loading.

Two sources:
  * load_nsl_kdd(): the real NSL-KDD files (KDDTrain+.txt, KDDTest+.txt).
  * make_synthetic(): a made-up 5-class dataset, only for smoke tests and unit tests.

Every loader returns (X_train, y_train, X_test, y_test):
  X_*  float32 array, shape (n_samples, n_features)
  y_*  int64 array of class ids, indexes into CLASS_NAMES
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# The 41 NSL-KDD features, in file order. The files then have 2 more columns:
# the attack label (e.g. "neptune") and a difficulty score we do not use.
FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]

# 5 classes: normal traffic plus the 4 standard NSL-KDD attack families.
# r2l and u2r are rare, which is what makes non-IID splits interesting.
CLASS_NAMES = ["normal", "dos", "probe", "r2l", "u2r"]

_ATTACK_FAMILIES = {
    "dos": ["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
            "udpstorm", "processtable", "worm", "mailbomb"],
    "probe": ["satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"],
    "r2l": ["guess_passwd", "ftp_write", "imap", "phf", "multihop",
            "warezmaster", "warezclient", "spy", "xlock", "xsnoop",
            "snmpguess", "snmpgetattack", "httptunnel", "sendmail", "named"],
    "u2r": ["buffer_overflow", "loadmodule", "rootkit", "perl", "sqlattack",
            "xterm", "ps"],
}
ATTACK_TO_FAMILY = {name: fam for fam, names in _ATTACK_FAMILIES.items() for name in names}
_CLASS_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def _read(path):
    """Read one NSL-KDD file: comma separated, no header, 43 columns."""
    return pd.read_csv(path, header=None, names=FEATURES + ["label", "difficulty"])


def _labels_to_ids(label_series):
    """Map attack names ('neptune') to class ids (1 = dos). Fails loudly on unknown names."""
    names = label_series.astype(str).str.strip().str.lower()
    families = names.map(lambda n: "normal" if n == "normal" else ATTACK_TO_FAMILY.get(n))
    unknown = sorted(set(names[families.isna()]))
    if unknown:
        raise ValueError(f"Attack names not in ATTACK_TO_FAMILY: {unknown}. Add them to _ATTACK_FAMILIES.")
    return families.map(_CLASS_ID).to_numpy(dtype=np.int64)


def load_nsl_kdd(train_path, test_path):
    """Load and preprocess NSL-KDD.

    Numeric columns are standardised, the 3 categorical columns are one-hot
    encoded. Both are FIT ON THE TRAINING FILE ONLY and then applied to the test
    file, so no test information leaks into training.
    """
    train, test = _read(train_path), _read(test_path)
    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    x_train = np.hstack([scaler.fit_transform(train[NUMERIC]),
                         encoder.fit_transform(train[CATEGORICAL])]).astype(np.float32)
    x_test = np.hstack([scaler.transform(test[NUMERIC]),
                        encoder.transform(test[CATEGORICAL])]).astype(np.float32)
    return x_train, _labels_to_ids(train["label"]), x_test, _labels_to_ids(test["label"])


def make_synthetic(n_samples=20000, n_features=20, seed=0):
    """Fake imbalanced 5-class data (class priors 50/30/12/6/2 %). For tests only."""
    rng = np.random.default_rng(seed)
    priors = np.array([0.50, 0.30, 0.12, 0.06, 0.02])
    y = rng.choice(len(CLASS_NAMES), size=n_samples, p=priors)
    means = rng.normal(0.0, 2.0, size=(len(CLASS_NAMES), n_features))
    x = means[y] + rng.normal(0.0, 1.0, size=(n_samples, n_features))
    split = int(0.8 * n_samples)
    return (x[:split].astype(np.float32), y[:split],
            x[split:].astype(np.float32), y[split:])
