"""
temporal_split.py
=================

Deterministic, leakage-free train/test splitting for CPL match data.

Rationale
---------
Sports-prediction pipelines are especially vulnerable to two leakage failures:

1. **Random splits leak the future into the past.**
   Rolling team-form features are built from historical matches. A random
   train/test split permits a test-set match's features to be informed by
   later training matches that follow it chronologically. This inflates
   reported accuracy by 5–15 percentage points in practice.

2. **Delivery-level splits leak within a single match.**
   Two deliveries from the same match are not independent — they share
   the same winner. Splitting by delivery places correlated rows on both
   sides of the split. Splits must always be done at the *match* level.

This module enforces both disciplines. All notebooks must use
:func:`split_by_date` rather than ``sklearn.model_selection.train_test_split``
for temporal data.

Author: COMP6940 Group Project
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd


#: Default temporal cutoff: train on 2013-2022, test on 2023-2025.
#: Chosen to give ~75% / 25% split by match count while respecting the
#: natural CPL calendar (seasons end before the new year).
DEFAULT_CUTOFF = "2023-01-01"


# --------------------------------------------------------------------------- #
#  Core split helpers
# --------------------------------------------------------------------------- #

@dataclass
class TemporalSplit:
    """Description of a temporal train/test split at match granularity."""

    cutoff: pd.Timestamp
    train_match_ids: np.ndarray
    test_match_ids: np.ndarray

    def describe(self) -> str:
        return (
            f"Temporal split at {self.cutoff.date()}: "
            f"{len(self.train_match_ids)} train matches | "
            f"{len(self.test_match_ids)} test matches"
        )


def split_by_date(
    matches: pd.DataFrame,
    cutoff: str | pd.Timestamp = DEFAULT_CUTOFF,
    date_col: str = "date",
    id_col: str = "match_id",
) -> TemporalSplit:
    """Split matches into train (date < cutoff) and test (date >= cutoff).

    Parameters
    ----------
    matches : pd.DataFrame
        Match summary dataframe.
    cutoff : str or pd.Timestamp
        Cutoff date (inclusive of test set).
    date_col, id_col : str
        Column names to use.
    """
    cutoff = pd.Timestamp(cutoff)
    train_ids = matches.loc[matches[date_col] < cutoff, id_col].unique()
    test_ids = matches.loc[matches[date_col] >= cutoff, id_col].unique()
    return TemporalSplit(
        cutoff=cutoff,
        train_match_ids=np.asarray(train_ids),
        test_match_ids=np.asarray(test_ids),
    )


def apply_split(
    df: pd.DataFrame,
    split: TemporalSplit,
    id_col: str = "match_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply a :class:`TemporalSplit` to any dataframe with a match_id column.

    Works identically for match-level, ball-by-ball, and player-level frames.
    """
    train_mask = df[id_col].isin(split.train_match_ids)
    test_mask = df[id_col].isin(split.test_match_ids)
    return df[train_mask].copy(), df[test_mask].copy()


# --------------------------------------------------------------------------- #
#  Rolling-origin cross-validation (time-series CV)
# --------------------------------------------------------------------------- #

def rolling_season_splits(
    matches: pd.DataFrame,
    n_splits: int = 5,
    min_train_seasons: int = 3,
    season_col: str = "season",
    id_col: str = "match_id",
) -> list[TemporalSplit]:
    """Generate rolling-origin season-based splits for temporal stability tests.

    Example
    -------
    >>> splits = rolling_season_splits(matches, n_splits=5)
    >>> for s in splits:
    ...     print(s.describe())

    Each successive split trains on an expanding window of complete seasons
    and tests on the next complete season. This is the industry-standard
    evaluation for forecasting models and mirrors the "walk-forward"
    evaluation used in meteorology and finance.
    """
    seasons = sorted(matches[season_col].dropna().unique())
    if len(seasons) < min_train_seasons + 1:
        raise ValueError(
            f"Need at least {min_train_seasons + 1} seasons; "
            f"found {len(seasons)}."
        )

    splits: list[TemporalSplit] = []
    # Distribute test seasons evenly over the post-min-train range.
    candidate_test_seasons = seasons[min_train_seasons:]
    stride = max(1, len(candidate_test_seasons) // n_splits)
    chosen = candidate_test_seasons[::stride][:n_splits]

    for test_season in chosen:
        train_matches = matches[matches[season_col] < test_season]
        test_matches = matches[matches[season_col] == test_season]
        # Represent via cutoff = earliest date of test season
        cutoff = test_matches['date'].min() if 'date' in test_matches else pd.Timestamp.min
        splits.append(TemporalSplit(
            cutoff=cutoff,
            train_match_ids=train_matches[id_col].unique(),
            test_match_ids=test_matches[id_col].unique(),
        ))
    return splits


# --------------------------------------------------------------------------- #
#  Leakage-check utility
# --------------------------------------------------------------------------- #

def assert_no_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    id_col: str = "match_id",
) -> None:
    """Raise AssertionError if any ``match_id`` appears in both splits."""
    overlap = set(train_df[id_col]) & set(test_df[id_col])
    if overlap:
        raise AssertionError(
            f"Leakage detected: {len(overlap)} match_ids in both train and test. "
            f"Example: {list(overlap)[:3]}"
        )
