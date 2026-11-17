"""Classification metrics required by Experiment A (and reused everywhere)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    """OA, balanced accuracy, macro P/R/F1, weighted F1, per-class P/R/F1/support, confusion matrix.

    Labels are model indices 0..K-1; classes absent from ``y_true`` get NaN recall/F1
    (reported, not silently zero) and are excluded from the macro averages.
    """
    K = len(class_names)
    labels = np.arange(K)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    present = s > 0
    out = {
        "overall_accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if present.any() else np.nan,
        "macro_precision": float(p[present].mean()) if present.any() else np.nan,
        "macro_recall": float(r[present].mean()) if present.any() else np.nan,
        "macro_f1": float(f[present].mean()) if present.any() else np.nan,
        "weighted_f1": float(np.average(f, weights=s)) if s.sum() else np.nan,
        "n": int(len(y_true)),
        "per_class": {class_names[k]: {"precision": float(p[k]), "recall": float(r[k]) if present[k] else np.nan,
                                       "f1": float(f[k]) if present[k] else np.nan, "support": int(s[k])}
                      for k in range(K)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    return out


def flat_metrics(m: dict, prefix: str) -> dict:
    """Flatten for MLflow / CSV: {prefix}_overall_accuracy, {prefix}_<class>_f1 ..."""
    out = {f"{prefix}_{k}": v for k, v in m.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    for cls, st in m["per_class"].items():
        key = cls.replace(" ", "_")
        for k, v in st.items():
            out[f"{prefix}_{key}_{k}"] = v
    return out
