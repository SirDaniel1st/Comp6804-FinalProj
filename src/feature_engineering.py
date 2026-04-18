"""
feature_engineering.py
======================

All feature-engineering logic for both the pre-match and in-match models.

This module is intentionally verbose — each helper is documented with its
leakage guarantees and the cricket intuition behind the feature.

Organization
------------
``prematch``  : Features usable before the toss (team form, H2H, venue,
                travel, Elo, home advantage).
``inmatch``   : Features that evolve delivery-by-delivery during the
                second innings (match state, momentum, partnership,
                DLS resource).

Every feature function takes a *row* or *partial history* and a
*historical dataframe* filtered to ``date < current_date``. No function
may access future rows.

Author: COMP6940 Group Project
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .franchise_home import (is_home_venue, is_neutral_venue,
                             canonical_franchise)
from . import dls


# =========================================================================== #
#  PREMATCH FEATURES
# =========================================================================== #

def team_form_features(
    team: str,
    match_date: pd.Timestamp,
    all_matches: pd.DataFrame,
    venue: Optional[str] = None,
    season: Optional[int] = None,
    windows: tuple[int, ...] = (5, 10),
) -> dict[str, float]:
    """Rolling form features for a single team as of ``match_date``.

    Parameters
    ----------
    team : str
    match_date : pd.Timestamp
        Cut-off; only matches strictly before this date are used.
    all_matches : pd.DataFrame
        Full match history. Must contain ``team_1``, ``team_2``, ``date``,
        ``winner``, ``venue``, ``season``.
    venue : optional str
        If given, ``venue_win_pct`` is restricted to this venue.
    season : optional int
        If given, ``season_win_pct`` uses only this season's prior matches.
    windows : tuple of int
        Rolling window sizes for recent-form win rates.

    Returns
    -------
    dict mapping feature name → float. All rates default to 0.5 when the
    team has no prior matches in the filter (a neutral prior).
    """
    hist = all_matches[
        ((all_matches['team_1'] == team) | (all_matches['team_2'] == team))
        & (all_matches['date'] < match_date)
        & (all_matches['winner'] != 'No Result')
    ].sort_values('date')

    out: dict[str, float] = {}
    if len(hist) == 0:
        out['overall_win_pct'] = 0.5
        for w in windows:
            out[f'last{w}_win_pct'] = 0.5
        out['season_win_pct'] = 0.5
        out['venue_win_pct'] = 0.5
        out['matches_played'] = 0
        return out

    wins = (hist['winner'] == team).astype(int)
    out['overall_win_pct'] = float(wins.mean())
    out['matches_played'] = int(len(hist))

    for w in windows:
        out[f'last{w}_win_pct'] = float(wins.tail(w).mean()) if len(wins) > 0 else 0.5

    if season is not None:
        season_hist = hist[hist['season'] == season]
        out['season_win_pct'] = (float((season_hist['winner'] == team).mean())
                                 if len(season_hist) > 0 else 0.5)
    else:
        out['season_win_pct'] = 0.5

    if venue is not None:
        venue_hist = hist[hist['venue'] == venue]
        out['venue_win_pct'] = (float((venue_hist['winner'] == team).mean())
                                if len(venue_hist) > 0 else 0.5)
    else:
        out['venue_win_pct'] = 0.5

    return out


def head_to_head_features(
    team_1: str,
    team_2: str,
    match_date: pd.Timestamp,
    all_matches: pd.DataFrame,
) -> dict[str, float]:
    """Head-to-head record between two teams before ``match_date``."""
    mask = (
        (((all_matches['team_1'] == team_1) & (all_matches['team_2'] == team_2))
         | ((all_matches['team_1'] == team_2) & (all_matches['team_2'] == team_1)))
        & (all_matches['date'] < match_date)
        & (all_matches['winner'] != 'No Result')
    )
    h2h = all_matches[mask]
    if len(h2h) == 0:
        return {'h2h_matches': 0, 'h2h_team_1_win_pct': 0.5}
    t1_wins = (h2h['winner'] == team_1).sum()
    return {
        'h2h_matches': int(len(h2h)),
        'h2h_team_1_win_pct': float(t1_wins / len(h2h)),
    }


def venue_features(
    venue: str,
    match_date: pd.Timestamp,
    all_matches: pd.DataFrame,
) -> dict[str, float]:
    """Venue-level priors as of ``match_date``.

    ``venue_chase_success_rate`` is the fraction of prior matches at this
    venue won by the team batting second. This is the single most
    important venue-level feature in T20 modelling.
    """
    hist = all_matches[
        (all_matches['venue'] == venue)
        & (all_matches['date'] < match_date)
        & (all_matches['winner'] != 'No Result')
    ]
    if len(hist) == 0:
        return {
            'venue_total_matches': 0,
            'venue_chase_success_rate': 0.5,
            'venue_avg_win_margin_runs': 0.0,
        }
    # Chase wins are matches decided by wickets (no margin_runs)
    chase_wins = hist['win_margin_wickets'].notna().sum()
    bat_first = hist[hist['win_margin_runs'].notna()]
    return {
        'venue_total_matches': int(len(hist)),
        'venue_chase_success_rate': float(chase_wins / len(hist)),
        'venue_avg_win_margin_runs': float(bat_first['win_margin_runs'].mean()
                                           if len(bat_first) > 0 else 0.0),
    }


def travel_features(
    team: str,
    match_date: pd.Timestamp,
    match_city: str,
    all_matches: pd.DataFrame,
) -> dict[str, float]:
    """Features encoding recovery time and travel-load prior to match.

    ``days_since_last_match`` : integer days since this team's previous
    fixture. Shorter = more fatigue.

    ``travelled_last_match`` : 1 if the team's previous match was in a
    different city, 0 otherwise. Caribbean travel is non-trivial.
    """
    hist = all_matches[
        ((all_matches['team_1'] == team) | (all_matches['team_2'] == team))
        & (all_matches['date'] < match_date)
    ].sort_values('date')
    if len(hist) == 0:
        return {'days_since_last_match': 30, 'travelled_last_match': 0}
    last = hist.iloc[-1]
    days = (match_date - last['date']).days
    
    last_city = last.get('city', '')
    if pd.isna(last_city): last_city = ''
    curr_city = '' if pd.isna(match_city) else match_city
    
    travelled = 0 if last_city == curr_city else 1
    return {
        'days_since_last_match': int(days),
        'travelled_last_match': int(travelled),
    }


def squad_strength_features(
    match_id: int,
    team: str,
    match_date: pd.Timestamp,
    batting_df: pd.DataFrame,
    bowling_df: pd.DataFrame,
    lookback_matches: int = 10,
) -> dict[str, float]:
    """Aggregate player-level form into a squad-strength index.

    Uses the players who appeared in *this* match (we know the team sheet by
    the time the game starts — this is not look-ahead). Their recent form is
    computed over their last ``lookback_matches`` appearances strictly
    before ``match_date``.

    This is more informative than a team-level batting average because it
    reflects the XI actually selected.
    """
    # Players listed in this match for this team
    team_batters = batting_df[(batting_df['match_id'] == match_id)
                              & (batting_df['batting_team'] == team)]['batter'].unique()
    team_bowlers = bowling_df[(bowling_df['match_id'] == match_id)
                              & (bowling_df['bowling_team'] == team)]['bowler'].unique()

    # Batting form: mean top-7 strike rate and runs/innings over lookback
    def _batter_form(name: str) -> tuple[float, float]:
        hist = batting_df[(batting_df['batter'] == name)
                          & (batting_df['date'] < match_date)].tail(lookback_matches)
        if len(hist) == 0:
            return 110.0, 15.0  # league-average priors
        return (float(hist['strike_rate'].mean()),
                float(hist['runs'].mean()))

    def _bowler_form(name: str) -> tuple[float, float]:
        hist = bowling_df[(bowling_df['bowler'] == name)
                          & (bowling_df['date'] < match_date)].tail(lookback_matches)
        if len(hist) == 0:
            return 8.0, 1.0  # league-average priors
        return (float(hist['economy'].mean()),
                float(hist['wickets'].mean()))

    bat_srs, bat_runs = [], []
    for b in team_batters:
        sr, r = _batter_form(b)
        bat_srs.append(sr)
        bat_runs.append(r)
    bowl_econs, bowl_wkts = [], []
    for b in team_bowlers:
        e, w = _bowler_form(b)
        bowl_econs.append(e)
        bowl_wkts.append(w)

    # Top-7 batting form, top-5 bowling form
    bat_srs_top = sorted(bat_srs, reverse=True)[:7]
    bat_runs_top = sorted(bat_runs, reverse=True)[:7]
    bowl_econs_top = sorted(bowl_econs)[:5]       # lower is better
    bowl_wkts_top = sorted(bowl_wkts, reverse=True)[:5]

    return {
        'squad_top7_sr': float(np.mean(bat_srs_top)) if bat_srs_top else 110.0,
        'squad_top7_runs': float(np.mean(bat_runs_top)) if bat_runs_top else 15.0,
        'squad_top5_economy': float(np.mean(bowl_econs_top)) if bowl_econs_top else 8.0,
        'squad_top5_wickets': float(np.mean(bowl_wkts_top)) if bowl_wkts_top else 1.0,
    }


def home_advantage_features(
    team_1: str,
    team_2: str,
    venue: str,
) -> dict[str, int]:
    """Home-advantage flags: which team (if any) is playing at its home venue.

    Returns three boolean-encoded integers:
    ``team_1_is_home``, ``team_2_is_home``, ``is_neutral_venue``.
    """
    t1_home = int(is_home_venue(team_1, venue))
    t2_home = int(is_home_venue(team_2, venue))
    neutral = int(is_neutral_venue(venue, (team_1, team_2)))
    return {
        'team_1_is_home': t1_home,
        'team_2_is_home': t2_home,
        'is_neutral_venue': neutral,
    }


# =========================================================================== #
#  IN-MATCH FEATURES
# =========================================================================== #

def compute_match_state_features(
    chase_df: pd.DataFrame,
    target_col: str = 'target',
    runs_col: str = 'total_runs',
    wicket_col: str = 'is_wicket',
    wides_col: str = 'wides',
    noballs_col: str = 'noballs',
) -> pd.DataFrame:
    """Derive cumulative match-state features delivery-by-delivery.

    Must be applied AFTER the chase dataframe has been merged with its
    target (first-innings total + 1) and sorted within each match.

    Adds these columns:
    ``cumul_runs``, ``cumul_wickets``, ``is_legal``, ``cumul_legal_balls``,
    ``overs_completed``, ``runs_required``, ``balls_remaining``,
    ``wickets_remaining``, ``current_rr``, ``required_rr``, ``rr_diff``,
    ``rr_ratio``, ``phase``, ``is_powerplay``, ``is_middle``, ``is_death``.
    """
    df = chase_df.sort_values(['match_id', 'over', 'ball']).reset_index(drop=True)

    df['cumul_runs'] = df.groupby('match_id')[runs_col].cumsum()
    df['cumul_wickets'] = df.groupby('match_id')[wicket_col].cumsum()

    df['is_legal'] = ((df[wides_col] == 0) & (df[noballs_col] == 0)).astype(int)
    df['cumul_legal_balls'] = df.groupby('match_id')['is_legal'].cumsum()

    df['overs_completed'] = df['cumul_legal_balls'] / 6.0
    df['runs_required'] = (df[target_col] - df['cumul_runs']).clip(lower=0)
    df['balls_remaining'] = (120 - df['cumul_legal_balls']).clip(lower=0)
    df['wickets_remaining'] = 10 - df['cumul_wickets']

    df['current_rr'] = df['cumul_runs'] / df['overs_completed'].replace(0, 0.001)
    overs_remaining = df['balls_remaining'] / 6.0
    df['required_rr'] = df['runs_required'] / overs_remaining.replace(0, 0.001)
    df['rr_diff'] = df['current_rr'] - df['required_rr']
    df['rr_ratio'] = (df['current_rr']
                      / df['required_rr'].replace(0, 0.001)).clip(-5, 5)

    # Phase
    df['phase'] = np.where(df['over'] < 6, 0,
                           np.where(df['over'] < 15, 1, 2))
    df['is_powerplay'] = (df['phase'] == 0).astype(int)
    df['is_middle'] = (df['phase'] == 1).astype(int)
    df['is_death'] = (df['phase'] == 2).astype(int)

    return df


def compute_momentum_features(
    df: pd.DataFrame,
    runs_col: str = 'total_runs',
    wicket_col: str = 'is_wicket',
) -> pd.DataFrame:
    """Rolling-window features capturing short-term momentum.

    Adds: ``runs_last_6``, ``runs_last_12``, ``wickets_last_12``,
    ``boundaries_last_12``, ``is_dot``, ``dots_last_6``.
    """
    df = df.copy()
    df['runs_last_6'] = df.groupby('match_id')[runs_col].transform(
        lambda x: x.rolling(6, min_periods=1).sum())
    df['runs_last_12'] = df.groupby('match_id')[runs_col].transform(
        lambda x: x.rolling(12, min_periods=1).sum())
    df['wickets_last_12'] = df.groupby('match_id')[wicket_col].transform(
        lambda x: x.rolling(12, min_periods=1).sum())
    df['boundaries_last_12'] = df.groupby('match_id')[['is_four', 'is_six']].transform(
        lambda x: x.rolling(12, min_periods=1).sum()).sum(axis=1)
    df['is_dot'] = (df[runs_col] == 0).astype(int)
    df['dots_last_6'] = df.groupby('match_id')['is_dot'].transform(
        lambda x: x.rolling(6, min_periods=1).sum())
    return df


def compute_partnership_features(df: pd.DataFrame) -> pd.DataFrame:
    """Track the running partnership (runs + balls since last wicket).

    A partnership is a cricket-specific concept: the running total since
    the most recent dismissal. A long, fast-scoring partnership is a strong
    indicator of chase momentum.
    """
    df = df.copy()
    partnership_runs = np.empty(len(df), dtype=int)
    partnership_balls = np.empty(len(df), dtype=int)

    p_runs = 0
    p_balls = 0
    last_match = None
    for i, row in enumerate(df.itertuples()):
        if row.match_id != last_match:
            p_runs = 0
            p_balls = 0
            last_match = row.match_id
        p_runs += int(row.total_runs)
        p_balls += int(row.is_legal)
        partnership_runs[i] = p_runs
        partnership_balls[i] = p_balls
        if int(row.is_wicket) == 1:
            p_runs = 0
            p_balls = 0

    df['partnership_runs'] = partnership_runs
    df['partnership_balls'] = partnership_balls
    return df


def compute_dls_baseline_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Add a DLS-implied win probability as a hand-crafted feature/baseline."""
    df = df.copy()
    overs_left = df['balls_remaining'] / 6.0
    df['dls_win_prob'] = dls.dls_win_prob_series(
        current_scores=df['cumul_runs'],
        targets=df['target'],
        overs_left=overs_left,
        wickets_lost=df['cumul_wickets'],
    )
    return df


def compute_persistence_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Naive persistence baseline: 1 if current_rr >= required_rr else 0.

    This is the cricket analogue of meteorological "persistence nowcasting"
    — assume the current trend holds for the remainder of the innings.
    """
    df = df.copy()
    df['persistence_pred'] = (df['current_rr'] >= df['required_rr']).astype(int)
    # Smooth version for probability comparison: use rr_ratio
    df['persistence_proba'] = np.clip(
        0.5 + 0.25 * np.tanh(df['rr_diff'] / 2.0),
        0.01, 0.99
    )
    return df
