"""Evaluation. Accuracy alone hides the rare attack classes, so we also report
macro-F1 (every class counts equally) and recall for each class."""
from sklearn.metrics import accuracy_score, f1_score, recall_score

from .model import predict


def evaluate(params, x, y, n_classes):
    pred = predict(params, x)
    labels = list(range(n_classes))
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "recall": [float(v) for v in recall_score(y, pred, labels=labels, average=None, zero_division=0)],
    }
