"""I separate validation diagnostics from the locked outer-evaluation phase."""

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, f1_score, balanced_accuracy_score

LABELS = ("NORMAL", "BACTERIAL_PNEUMONIA", "VIRAL_PNEUMONIA")


def classification_metrics(y_true, y_pred, *, labels=LABELS):
    """Unadjusted balanced accuracy equals macro recall when all classes occur.

    I require every declared true class for this comparison. Empty/unknown inputs
    fail rather than silently changing the denominator of a macro metric.
    """
    actual, predicted = np.asarray(y_true), np.asarray(y_pred)
    labels = tuple(labels)
    if (actual.ndim != 1 or actual.shape != predicted.shape or not actual.size
            or len(set(labels)) != len(labels) or len(labels) < 2
            or set(actual) != set(labels) or not set(predicted) <= set(labels)):
        raise ValueError("Aligned nonempty labels with all true classes required.")
    p, r, f, n = precision_recall_fscore_support(actual, predicted, labels=labels, zero_division=0)
    counts = confusion_matrix(actual, predicted, labels=labels)
    balanced = balanced_accuracy_score(actual, predicted, adjusted=False)
    if not np.isclose(balanced, r.mean()):
        raise AssertionError("Balanced accuracy/macro recall inconsistency.")
    return {"macro_f1": float(f1_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced), "macro_recall": float(r.mean()),
            "per_class": {label: {"precision": float(p[i]), "recall": float(r[i]),
                                   "f1": float(f[i]), "support": int(n[i])} for i, label in enumerate(labels)},
            "labels": list(labels), "confusion_count": counts.tolist(),
            "confusion_row_normalized": (counts/counts.sum(axis=1, keepdims=True)).tolist()}


def compose_hierarchy(p_pneumonia, p_bacterial_given_pneumonia):
    p, b = np.asarray(p_pneumonia, dtype=float), np.asarray(p_bacterial_given_pneumonia, dtype=float)
    if p.ndim != 1 or p.shape != b.shape or not p.size or not np.isfinite([p, b]).all() or (
            (p < 0).any() or (p > 1).any() or (b < 0).any() or (b > 1).any()):
        raise ValueError("Aligned finite binary probabilities in [0,1] required.")
    probabilities = np.column_stack([1-p, p*b, p*(1-b)])
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1):
        raise AssertionError("Invalid composed probability distribution.")
    return probabilities


def outer_evaluation(*args, **kwargs):
    """I deliberately provide no outer-inference implementation at checkpoint 1."""
    raise PermissionError("Outer evaluation remains locked; candidate/benchmark evaluation is prohibited.")
