"""Evaluation metrics tailored to automated essay scoring benchmarks."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from sklearn.metrics import cohen_kappa_score


def compute_quadratic_weighted_kappa(
    predictions: Sequence[float],
    targets: Sequence[float],
    min_score: int,
    max_score: int,
) -> float:
    """Compute quadratic weighted kappa (QWK) between predictions and gold scores.

    Parameters
    ----------
    predictions:
        Iterable of continuous predictions (typically model outputs scaled to the target range).
    targets:
        Iterable of ground-truth scores.
    min_score:
        Minimum possible holistic score for the prompt.
    max_score:
        Maximum possible holistic score for the prompt.
    """

    if max_score <= min_score:
        raise ValueError("max_score must be strictly larger than min_score")

    preds = np.clip(np.array(list(predictions)), min_score, max_score)
    golds = np.clip(np.array(list(targets)), min_score, max_score)
    preds = np.round(preds).astype(int)
    golds = np.round(golds).astype(int)
    return float(cohen_kappa_score(golds, preds, weights="quadratic"))
