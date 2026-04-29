from __future__ import annotations

from typing import Dict, List, Sequence

from seqeval.metrics import f1_score, precision_score, recall_score
from sklearn.metrics import accuracy_score


def compute_ner_metrics(
    y_true: Sequence[Sequence[str]], y_pred: Sequence[Sequence[str]]
) -> Dict[str, float]:
    flat_true = [tag for sent in y_true for tag in sent]
    flat_pred = [tag for sent in y_pred for tag in sent]

    metrics = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "token_accuracy": float(accuracy_score(flat_true, flat_pred)) if flat_true else 0.0,
    }
    return metrics


def merge_metrics(base: Dict[str, float], extra: Dict[str, float]) -> Dict[str, float]:
    out = dict(base)
    out.update(extra)
    return out


def tabular_rows(results: Dict[str, Dict[str, float]]) -> List[Dict[str, float | str]]:
    rows: List[Dict[str, float | str]] = []
    for model_name, values in results.items():
        rows.append(
            {
                "model": model_name,
                "precision": round(float(values.get("precision", 0.0)), 4),
                "recall": round(float(values.get("recall", 0.0)), 4),
                "f1": round(float(values.get("f1", 0.0)), 4),
                "token_accuracy": round(float(values.get("token_accuracy", 0.0)), 4),
                "train_seconds": round(float(values.get("train_seconds", 0.0)), 3),
                "inference_seconds": round(float(values.get("inference_seconds", 0.0)), 3),
            }
        )
    return rows
