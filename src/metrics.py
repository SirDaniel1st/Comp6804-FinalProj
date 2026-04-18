"""
metrics.py
==========

Probabilistic-forecast evaluation metrics for the CPL project.

The choice of metrics mirrors the meteorological-nowcasting literature
rather than the typical ML-sport-prediction convention. We care not just
whether the model predicts the eventual winner, but whether its *probabilities*
are calibrated — a 70% predicted chance of winning should correspond to a
70% empirical win rate across all such predictions.

This module provides:

- :func:`brier_decomposition`
  The Murphy (1973) decomposition of the Brier score into reliability,
  resolution, and uncertainty. Standard in meteorology but almost never
  reported in cricket-prediction papers.

- :func:`reliability_diagram`
  The graphical companion to the decomposition. Plots predicted vs
  empirical frequencies per probability bucket.

- :func:`accuracy_by_bucket`
  Generic "accuracy as a function of some grouping variable" (used for
  the accuracy-by-over curve that is Part 2's headline artefact).

- :func:`information_gain_curve`
  How much does each additional piece of live information reduce the
  uncertainty of the outcome? Expressed as the reduction in cross-entropy
  relative to the pre-match prior.

References
----------
Murphy, A.H. (1973). A new vector partition of the probability score.
Journal of Applied Meteorology, 12(4), 595–600.

Wilks, D.S. (2019). Statistical Methods in the Atmospheric Sciences,
4th ed., Chapter 9. Academic Press.

Author: COMP6940 Group Project
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
#  Brier decomposition
# --------------------------------------------------------------------------- #

@dataclass
class BrierDecomposition:
    """Murphy decomposition of the Brier score.

    ``brier = reliability - resolution + uncertainty``

    Attributes
    ----------
    brier : float
        Total mean-squared error of the probabilistic forecasts.
    reliability : float
        Mean-squared deviation between bucket-wise predicted probability
        and bucket-wise empirical frequency. **Lower is better.**
    resolution : float
        Mean-squared deviation between bucket-wise empirical frequency
        and the overall base rate. **Higher is better** — measures the
        model's ability to distinguish high-prob from low-prob cases.
    uncertainty : float
        ``p(1-p)`` where ``p`` is the overall base rate. An inherent
        property of the data; forecasters have no control over it.
    n_buckets : int
        Number of non-empty buckets used.
    """
    brier: float
    reliability: float
    resolution: float
    uncertainty: float
    n_buckets: int


def brier_decomposition(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> BrierDecomposition:
    """Compute the Murphy decomposition of the Brier score.

    Parameters
    ----------
    y_true : array of {0, 1}
    y_proba : array of floats in [0, 1]
    n_bins : int
        Number of equal-width probability buckets.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_proba = np.asarray(y_proba, dtype=float).ravel()

    if len(y_true) != len(y_proba):
        raise ValueError("y_true and y_proba must have the same length")

    base_rate = y_true.mean()
    uncertainty = base_rate * (1.0 - base_rate)
    brier = float(np.mean((y_proba - y_true) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # np.digitize assigns 1..n_bins; shift to 0..n_bins-1
    bucket = np.clip(np.digitize(y_proba, edges[1:-1], right=False), 0, n_bins - 1)

    reliability = 0.0
    resolution = 0.0
    n_buckets = 0
    n_total = len(y_true)

    for b in range(n_bins):
        mask = bucket == b
        nk = int(mask.sum())
        if nk == 0:
            continue
        mean_p = float(y_proba[mask].mean())
        freq = float(y_true[mask].mean())
        reliability += (nk / n_total) * (mean_p - freq) ** 2
        resolution += (nk / n_total) * (freq - base_rate) ** 2
        n_buckets += 1

    return BrierDecomposition(
        brier=brier,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        n_buckets=n_buckets,
    )


# --------------------------------------------------------------------------- #
#  Reliability diagram
# --------------------------------------------------------------------------- #

def reliability_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Return a tidy dataframe for plotting a reliability diagram.

    Columns: ``bucket_mid``, ``mean_predicted``, ``empirical_rate``,
    ``count``.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_proba = np.asarray(y_proba, dtype=float).ravel()

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    bucket = np.clip(np.digitize(y_proba, edges[1:-1], right=False),
                     0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        mask = bucket == b
        if not mask.any():
            continue
        rows.append({
            'bucket_mid': mids[b],
            'mean_predicted': float(y_proba[mask].mean()),
            'empirical_rate': float(y_true[mask].mean()),
            'count': int(mask.sum()),
        })
    return pd.DataFrame(rows)


def plot_reliability_diagram(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
    label: str = 'Model',
    ax=None,
    show_counts: bool = True,
):
    """Plot the reliability diagram alongside the perfect-calibration line.

    Returns the matplotlib Axes so the caller can overlay multiple models.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))

    curve = reliability_curve(y_true, y_proba, n_bins=n_bins)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect calibration')
    ax.plot(curve['mean_predicted'], curve['empirical_rate'],
            'o-', label=label, linewidth=2, markersize=8)

    if show_counts:
        for _, r in curve.iterrows():
            ax.annotate(f"n={int(r['count'])}",
                        xy=(r['mean_predicted'], r['empirical_rate']),
                        xytext=(4, -10), textcoords='offset points',
                        fontsize=8, alpha=0.7)

    ax.set_xlabel('Mean predicted probability')
    ax.set_ylabel('Empirical frequency')
    ax.set_title('Reliability Diagram')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    return ax


# --------------------------------------------------------------------------- #
#  Accuracy / Brier as a function of a grouping variable
# --------------------------------------------------------------------------- #

def accuracy_by_bucket(
    df: pd.DataFrame,
    group_col: str,
    y_true_col: str,
    y_pred_col: str,
    y_proba_col: Optional[str] = None,
) -> pd.DataFrame:
    """Compute accuracy (and optionally Brier) for each group.

    Parameters
    ----------
    df : pd.DataFrame
    group_col : str
        Column to group by (e.g. ``'over'``).
    y_true_col, y_pred_col : str
    y_proba_col : optional str
        If given, Brier score is also computed per group.
    """
    from sklearn.metrics import accuracy_score, brier_score_loss

    rows = []
    for g, sub in df.groupby(group_col):
        row = {
            group_col: g,
            'n': len(sub),
            'accuracy': accuracy_score(sub[y_true_col], sub[y_pred_col]),
        }
        if y_proba_col is not None:
            row['brier'] = brier_score_loss(sub[y_true_col], sub[y_proba_col])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_col).reset_index(drop=True)


# --------------------------------------------------------------------------- #
#  Information-gain curve (for the joint analysis)
# --------------------------------------------------------------------------- #

def cross_entropy(y_true: np.ndarray, y_proba: np.ndarray,
                  eps: float = 1e-9) -> float:
    """Binary cross-entropy (logarithmic score), lower is better."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_proba = np.clip(np.asarray(y_proba, dtype=float).ravel(), eps, 1 - eps)
    return float(-np.mean(y_true * np.log(y_proba)
                          + (1 - y_true) * np.log(1 - y_proba)))


def information_gain(prior_ce: float, posterior_ce: float) -> float:
    """Information gained (in bits) by moving from prior to posterior forecast.

    I = (prior cross-entropy − posterior cross-entropy) / ln(2)
    """
    return (prior_ce - posterior_ce) / np.log(2)


# --------------------------------------------------------------------------- #
#  Summary table helper
# --------------------------------------------------------------------------- #

def summarise_model(
    name: str,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Return a dict of headline metrics for a single model."""
    from sklearn.metrics import (accuracy_score, roc_auc_score,
                                 brier_score_loss, f1_score,
                                 precision_score, recall_score)
    y_pred = (y_proba >= threshold).astype(int)
    decomp = brier_decomposition(y_true, y_proba)
    return {
        'model': name,
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'auc_roc': roc_auc_score(y_true, y_proba),
        'brier': decomp.brier,
        'reliability': decomp.reliability,
        'resolution': decomp.resolution,
        'log_loss': cross_entropy(y_true, y_proba),
    }
