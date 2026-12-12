"""Classification and ordinal metrics on the fixed seven-score scale."""

import numpy as np

from .model import BCS_VALUES


def score_predictions(reference: np.ndarray, predicted: np.ndarray) -> dict:
    size = len(BCS_VALUES)
    confusion = np.bincount(
        reference * size + predicted, minlength=size * size
    ).reshape(size, size)
    support = confusion.sum(axis=1)
    predicted_count = confusion.sum(axis=0)
    correct = confusion.diagonal()
    count = int(support.sum())
    precision = correct / np.maximum(predicted_count, 1)
    recall = correct / np.maximum(support, 1)
    f1 = 2 * correct / np.maximum(support + predicted_count, 1)
    errors = np.bincount(np.abs(reference - predicted), minlength=size)
    steps = np.arange(size)
    weights = (steps[:, None] - steps[None, :]) ** 2 / (size - 1) ** 2
    expected = np.outer(support, predicted_count) / count
    expected_error = float((weights * expected).sum())
    qwk = 1 - float((weights * confusion).sum()) / expected_error if expected_error else None
    return {
        "samples": count,
        "accuracy": float(correct.sum() / count),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_precision": float(precision @ support / count),
        "weighted_recall": float(recall @ support / count),
        "weighted_f1": float(f1 @ support / count),
        "mae_bcs": float(errors @ (0.25 * steps) / count),
        "quadratic_weighted_kappa": qwk,
        "within_0_25_bcs": float(errors[:2].sum() / count),
        "per_class": [
            {
                "bcs": score,
                "support": int(support[index]),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
            for index, score in enumerate(BCS_VALUES)
        ],
        "confusion_matrix": confusion.tolist(),
        "confusion_matrix_row_normalized": (confusion / np.maximum(support[:, None], 1)).tolist(),
        "absolute_error_counts": {
            f"{step * 0.25:.2f}": int(errors[step]) for step in steps
        },
    }
