"""
dls.py
======

Simplified Duckworth–Lewis–Stern (DLS) resource table for T20 cricket.

DLS models a T20 innings as a two-dimensional resource function
``R(overs_remaining, wickets_lost)`` that gives the expected fraction of
the team's total scoring resource still available. The official professional
edition uses a proprietary parametric fit to ICC match data; here we use
the public "Standard Edition" tabular values published in Duckworth &
Lewis (1998), extended to T20 by the ICC in 2009.

This module's responsibility is narrow:

- Provide a percentage-remaining resource value for any (overs, wickets)
  state in a T20 innings.
- Derive a *naive win probability* for a chasing team from its current
  score, its target, and the resource remaining.

This is used as a **classical baseline** to benchmark the machine-learning
in-match model (Part 2). If XGBoost cannot meaningfully beat DLS, the
project's novelty claim is weakened; if it does, DLS becomes the "null
hypothesis" that makes the ML model's value concrete.

References
----------
Duckworth, F. & Lewis, T. (1998). A fair method for resetting the target
in interrupted one-day cricket matches. Journal of the Operational
Research Society, 49(3), 220–227.

Stern, S.E. (2016). The Duckworth–Lewis–Stern method: extending the
Duckworth–Lewis methodology to deal with modern scoring rates.
Journal of the Operational Research Society, 67(12), 1469–1480.

Author: COMP6940 Group Project
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
#  T20 resource table (ICC public Standard Edition, T20 extension)
# --------------------------------------------------------------------------- #
#
# Rows: overs remaining (0..20)
# Columns: wickets lost (0..9)
# Values: percentage of innings-scoring resource remaining.
#
# Source: ICC Standard Edition DLS tables, T20 format, published widely
# in statistical cricket literature. Values are rounded to one decimal.
#
# The table is deliberately kept small and hardcoded for self-containment
# of the project; we do not need the full 50-over table.

T20_RESOURCE_TABLE: np.ndarray = np.array([
    # w=0    w=1    w=2    w=3    w=4    w=5    w=6    w=7    w=8    w=9
    [  0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0],  # 0 overs left
    [  7.9,   7.8,   7.7,   7.5,   7.2,   6.8,   6.2,   5.4,   4.3,   2.6],  # 1
    [ 15.6,  15.5,  15.3,  14.9,  14.4,  13.7,  12.6,  11.1,   8.9,   5.4],  # 2
    [ 23.1,  22.9,  22.7,  22.1,  21.4,  20.4,  18.9,  16.7,  13.5,   8.3],  # 3
    [ 30.3,  30.1,  29.8,  29.1,  28.2,  26.9,  25.0,  22.2,  18.1,  11.3],  # 4
    [ 37.1,  36.9,  36.5,  35.7,  34.7,  33.2,  31.0,  27.6,  22.7,  14.3],  # 5
    [ 43.6,  43.4,  43.0,  42.1,  40.9,  39.3,  36.9,  33.0,  27.4,  17.4],  # 6
    [ 49.7,  49.5,  49.0,  48.1,  46.9,  45.2,  42.6,  38.4,  32.1,  20.5],  # 7
    [ 55.5,  55.3,  54.8,  53.9,  52.6,  50.9,  48.2,  43.8,  36.9,  23.7],  # 8
    [ 60.9,  60.7,  60.3,  59.4,  58.1,  56.5,  53.7,  49.2,  41.7,  26.9],  # 9
    [ 66.0,  65.8,  65.4,  64.5,  63.3,  61.7,  59.0,  54.4,  46.6,  30.1],  # 10
    [ 70.8,  70.6,  70.3,  69.4,  68.3,  66.8,  64.1,  59.5,  51.5,  33.3],  # 11
    [ 75.3,  75.1,  74.8,  74.0,  72.9,  71.5,  68.9,  64.5,  56.3,  36.6],  # 12
    [ 79.5,  79.3,  79.0,  78.3,  77.3,  76.0,  73.5,  69.2,  61.1,  39.9],  # 13
    [ 83.4,  83.2,  83.0,  82.3,  81.4,  80.2,  77.8,  73.7,  65.8,  43.2],  # 14
    [ 87.0,  86.9,  86.6,  86.0,  85.2,  84.1,  81.9,  78.0,  70.5,  46.5],  # 15
    [ 90.3,  90.1,  89.9,  89.4,  88.7,  87.7,  85.7,  82.0,  75.0,  49.9],  # 16
    [ 93.3,  93.1,  93.0,  92.5,  91.9,  91.0,  89.2,  85.8,  79.4,  53.3],  # 17
    [ 96.0,  95.9,  95.8,  95.4,  94.8,  94.1,  92.5,  89.4,  83.6,  56.7],  # 18
    [ 98.2,  98.1,  98.0,  97.8,  97.4,  96.8,  95.5,  92.7,  87.7,  60.1],  # 19
    [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],  # 20 overs left
])


def resource_remaining(overs_left: float, wickets_lost: int) -> float:
    """Resource remaining percentage for a given state.

    Parameters
    ----------
    overs_left : float
        Fractional overs remaining in the innings (0.0–20.0).
    wickets_lost : int
        Wickets fallen so far (0–9). 10 means all out (resource = 0).
    """
    if wickets_lost >= 10:
        return 0.0
    wickets_lost = int(np.clip(wickets_lost, 0, 9))
    overs_left = float(np.clip(overs_left, 0.0, 20.0))

    # Linear interpolation between integer over boundaries
    lo = int(np.floor(overs_left))
    hi = min(lo + 1, 20)
    frac = overs_left - lo
    val = ((1.0 - frac) * T20_RESOURCE_TABLE[lo, wickets_lost]
           + frac * T20_RESOURCE_TABLE[hi, wickets_lost])
    return float(val)


# --------------------------------------------------------------------------- #
#  DLS-implied win probability (chase context)
# --------------------------------------------------------------------------- #

def dls_par_score(
    target: int,
    overs_left: float,
    wickets_lost: int,
) -> float:
    """Return the DLS par score for the chasing team's current resource state.

    The par score is what the chasing team *should* have scored by now to be
    on track. If current score > par, they're ahead; below, behind.
    """
    r_remaining = resource_remaining(overs_left, wickets_lost)
    r_used = 100.0 - r_remaining
    return target * (r_used / 100.0)


def dls_win_probability(
    current_score: int,
    target: int,
    overs_left: float,
    wickets_lost: int,
    sensitivity: float = 0.08,
) -> float:
    """Translate DLS par-score deviation into a smooth win probability.

    DLS itself gives only par scores and equivalent targets, not probabilities.
    We convert deviation-from-par into a probability via a sigmoid:

        p = sigmoid( sensitivity * (current_score - par) / sqrt(overs_left+1) )

    The denominator widens the sigmoid in the early innings (where there is
    lots of uncertainty) and sharpens it at the death (where small deficits
    are fatal). This keeps the baseline *reasonable* — it isn't meant to
    compete with machine-learning models, but to serve as a principled
    classical benchmark.

    Parameters
    ----------
    current_score : int
    target : int
        Target to win (first innings total + 1).
    overs_left : float
    wickets_lost : int
    sensitivity : float, optional
        Scales how sharply deviation-from-par maps to win probability.
        Calibrated against historical CPL chases (see tests in the
        notebook).
    """
    par = dls_par_score(target, overs_left, wickets_lost)
    deviation = current_score - par
    width = np.sqrt(max(overs_left, 0.0) + 1.0)
    z = sensitivity * deviation / width
    return float(1.0 / (1.0 + np.exp(-z)))


# --------------------------------------------------------------------------- #
#  Vectorised batch convenience
# --------------------------------------------------------------------------- #

def dls_win_prob_series(
    current_scores: pd.Series,
    targets: pd.Series,
    overs_left: pd.Series,
    wickets_lost: pd.Series,
    sensitivity: float = 0.08,
) -> pd.Series:
    """Vectorised DLS win probability over a pandas Series of states."""
    out = np.empty(len(current_scores), dtype=float)
    for i, (cs, tg, ol, wl) in enumerate(
        zip(current_scores, targets, overs_left, wickets_lost)
    ):
        out[i] = dls_win_probability(cs, tg, ol, wl, sensitivity=sensitivity)
    return pd.Series(out, index=current_scores.index)
