"""
data_loader.py
==============

Canonical data-loading utilities for the CPL cricket prediction project.

The project has four CSV artefacts produced by an upstream ETL pipeline:

- ``01_match_summary.csv``   One row per match (407 matches, 2013–2025).
- ``02_ball_by_ball.csv``    One row per delivery (~95k rows).
- ``03_player_batting.csv``  One row per batter per match.
- ``04_player_bowling.csv``  One row per bowler per match.

All downstream notebooks (pre-match, in-match, joint analysis) MUST load data
through this module so that the same dtype coercion, date parsing, and
invalid-match filtering is applied everywhere. This avoids the common bug
where two notebooks disagree on which matches are "valid" and produce
incomparable results.

Typical usage
-------------
>>> from src.data_loader import load_all
>>> bundle = load_all("./Data")
>>> bundle.matches.shape
(398, 17)
>>> bundle.ball_by_ball['match_id'].nunique()
398

Author: COMP6940 Group Project
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import pandas as pd


# --------------------------------------------------------------------------- #
#  Container
# --------------------------------------------------------------------------- #

@dataclass
class CPLDataBundle:
    """Immutable-ish container for the four CPL dataframes after cleaning.

    Attributes
    ----------
    matches : pd.DataFrame
        Match summary, filtered to matches with a recorded winner.
    ball_by_ball : pd.DataFrame
        Deliveries for the matches in ``matches``.
    batting : pd.DataFrame
        Player batting stats, filtered to matches in ``matches``.
    bowling : pd.DataFrame
        Player bowling stats, filtered to matches in ``matches``.
    """

    matches: pd.DataFrame
    ball_by_ball: pd.DataFrame
    batting: pd.DataFrame
    bowling: pd.DataFrame

    def summary(self) -> None:
        """Print a one-paragraph overview of the loaded data."""
        print(f"Matches (valid):   {len(self.matches):,}")
        print(f"Deliveries:        {len(self.ball_by_ball):,}")
        print(f"Batting rows:      {len(self.batting):,}")
        print(f"Bowling rows:      {len(self.bowling):,}")
        print(
            f"Date range:        "
            f"{self.matches['date'].min().date()} "
            f"→ {self.matches['date'].max().date()}"
        )
        print(f"Unique venues:     {self.matches['venue'].nunique()}")
        print(f"Unique teams:      "
              f"{pd.concat([self.matches['team_1'], self.matches['team_2']]).nunique()}")


# --------------------------------------------------------------------------- #
#  Loaders
# --------------------------------------------------------------------------- #

def _coerce_match_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Apply dtype coercion to the match summary frame."""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['season'] = df['season'].astype('Int64', errors='ignore')
    # Normalise whitespace in string columns (guards against CSV noise)
    for col in ('venue', 'city', 'team_1', 'team_2',
                'toss_winner', 'toss_decision', 'winner'):
        if col in df.columns:
            df[col] = df[col].astype('string').str.strip()
    return df


def _coerce_bbb_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Apply dtype coercion to the ball-by-ball frame."""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    # Integer fields — force int to avoid silent float coercion from NaNs
    int_cols = ['innings', 'over', 'ball', 'batter_runs', 'extras_total',
                'total_runs', 'wides', 'noballs', 'byes', 'legbyes',
                'penalty', 'is_wicket', 'is_four', 'is_six']
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
    for col in ('batting_team', 'bowling_team', 'venue', 'city'):
        if col in df.columns:
            df[col] = df[col].astype('string').str.strip()
    return df


def _coerce_player_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Shared coercion for batting/bowling frames."""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    return df


def load_matches(data_dir: str) -> pd.DataFrame:
    """Load the match summary CSV with dtype coercion."""
    path = os.path.join(data_dir, "01_match_summary.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Match summary not found at: {path}")
    return _coerce_match_dtypes(pd.read_csv(path))


def load_ball_by_ball(data_dir: str) -> pd.DataFrame:
    """Load the ball-by-ball CSV with dtype coercion."""
    path = os.path.join(data_dir, "02_ball_by_ball.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Ball-by-ball not found at: {path}")
    return _coerce_bbb_dtypes(pd.read_csv(path))


def load_batting(data_dir: str) -> pd.DataFrame:
    """Load the per-match batting CSV."""
    path = os.path.join(data_dir, "03_player_batting.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Batting CSV not found at: {path}")
    return _coerce_player_dtypes(pd.read_csv(path))


def load_bowling(data_dir: str) -> pd.DataFrame:
    """Load the per-match bowling CSV."""
    path = os.path.join(data_dir, "04_player_bowling.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Bowling CSV not found at: {path}")
    return _coerce_player_dtypes(pd.read_csv(path))


def load_all(
    data_dir: str,
    drop_no_result: bool = True,
    verbose: bool = True,
) -> CPLDataBundle:
    """Load all four data artefacts and return a coherent :class:`CPLDataBundle`.

    Parameters
    ----------
    data_dir : str
        Directory containing the four CSV files.
    drop_no_result : bool, default True
        If True, matches where ``winner == "No Result"`` (abandonments) are
        removed, and their deliveries/player rows are also removed.
    verbose : bool, default True
        Print a short summary after loading.

    Returns
    -------
    CPLDataBundle
    """
    matches = load_matches(data_dir)
    bbb = load_ball_by_ball(data_dir)
    batting = load_batting(data_dir)
    bowling = load_bowling(data_dir)

    if drop_no_result:
        valid_ids = matches.loc[matches['winner'] != 'No Result', 'match_id']
        valid_ids = valid_ids.dropna().unique()
        matches = matches[matches['match_id'].isin(valid_ids)].copy()
        bbb = bbb[bbb['match_id'].isin(valid_ids)].copy()
        batting = batting[batting['match_id'].isin(valid_ids)].copy()
        bowling = bowling[bowling['match_id'].isin(valid_ids)].copy()

    matches = matches.sort_values('date').reset_index(drop=True)
    bbb = bbb.sort_values(['date', 'match_id', 'innings', 'over', 'ball']) \
             .reset_index(drop=True)

    bundle = CPLDataBundle(matches=matches, ball_by_ball=bbb,
                           batting=batting, bowling=bowling)
    if verbose:
        bundle.summary()
    return bundle


# --------------------------------------------------------------------------- #
#  Convenience selectors
# --------------------------------------------------------------------------- #

def matches_before(matches: pd.DataFrame, cutoff_date) -> pd.DataFrame:
    """Return only matches strictly before ``cutoff_date`` (leakage guard)."""
    cutoff = pd.Timestamp(cutoff_date)
    return matches[matches['date'] < cutoff].copy()


def deliveries_for(bbb: pd.DataFrame, match_id) -> pd.DataFrame:
    """Deliveries for a single match, correctly ordered."""
    return (
        bbb[bbb['match_id'] == match_id]
        .sort_values(['innings', 'over', 'ball'])
        .reset_index(drop=True)
    )
