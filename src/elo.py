"""
elo.py
======

Sequential Elo rating for CPL teams.

Elo rating was originally devised for chess (Elo, 1978) and has since been
adapted to nearly every sport. It treats each match as a Bayesian update of
two latent skill parameters: each team's rating rises when they beat a
higher-rated opponent and falls when they lose to a lower-rated opponent.

For cricket we use the simplest form: a symmetric Elo with fixed K-factor,
and we ignore margin of victory (T20 is short enough that margin is noisy).

Why Elo is useful as a feature
------------------------------
- It **summarises all prior results** into a single scalar per team, which is
  far more information-efficient than a 5-match rolling win rate.
- It **encodes opponent strength**: beating a strong team moves you more
  than beating a weak one.
- It is **naturally leakage-free** when computed in chronological order —
  each match's pre-match rating is a valid feature for that match.

Author: COMP6940 Group Project
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import pandas as pd


#: Default starting rating for a brand-new team (FIDE/FiveThirtyEight standard).
DEFAULT_RATING = 1500.0

#: K-factor for rating updates. A value of 20 is commonly used for sports
#: with 20–50 games per season and moderate outcome variance; matches the
#: default used by FiveThirtyEight's NBA and NFL Elo systems.
DEFAULT_K = 20.0

#: Scaling parameter. 400 is the standard Elo convention (a 400-point gap
#: yields a 10:1 expected win ratio).
ELO_SCALE = 400.0


def expected_score(rating_a: float, rating_b: float) -> float:
    """Expected win probability for team A vs team B under Elo."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / ELO_SCALE))


def compute_elo_ratings(
    matches: pd.DataFrame,
    k: float = DEFAULT_K,
    default_rating: float = DEFAULT_RATING,
    team_1_col: str = 'team_1',
    team_2_col: str = 'team_2',
    winner_col: str = 'winner',
    date_col: str = 'date',
    id_col: str = 'match_id',
) -> pd.DataFrame:
    """Compute pre-match Elo ratings for every match.

    Processes matches in strict chronological order. For each match, records
    each team's rating **entering** the match (i.e. based on all prior
    matches only), then applies the Elo update and moves on.

    Parameters
    ----------
    matches : pd.DataFrame
        Must contain ``team_1``, ``team_2``, ``winner``, ``date``,
        ``match_id`` columns.

    Returns
    -------
    pd.DataFrame
        One row per match with columns:
        ``match_id``, ``team_1_elo``, ``team_2_elo``,
        ``team_1_elo_post``, ``team_2_elo_post``,
        ``elo_expected_team_1``.
    """
    ratings: dict[str, float] = defaultdict(lambda: default_rating)
    rows = []

    ordered = matches.sort_values(date_col).reset_index(drop=True)
    for _, m in ordered.iterrows():
        t1 = m[team_1_col]
        t2 = m[team_2_col]
        winner = m[winner_col]

        r1 = ratings[t1]
        r2 = ratings[t2]
        exp1 = expected_score(r1, r2)

        # Determine actual score for team 1
        if pd.isna(winner) or winner == 'No Result':
            score1 = 0.5
        elif winner == t1:
            score1 = 1.0
        elif winner == t2:
            score1 = 0.0
        else:
            # Unknown winner string — treat as draw
            score1 = 0.5

        # Update
        new_r1 = r1 + k * (score1 - exp1)
        new_r2 = r2 + k * ((1.0 - score1) - (1.0 - exp1))

        rows.append({
            id_col: m[id_col],
            'team_1_elo': r1,
            'team_2_elo': r2,
            'team_1_elo_post': new_r1,
            'team_2_elo_post': new_r2,
            'elo_expected_team_1': exp1,
        })

        ratings[t1] = new_r1
        ratings[t2] = new_r2

    return pd.DataFrame(rows)


def final_ratings(
    matches: pd.DataFrame,
    **kwargs,
) -> pd.Series:
    """Return the final Elo rating per team after processing all matches."""
    ratings: dict[str, float] = defaultdict(lambda: kwargs.get('default_rating',
                                                                DEFAULT_RATING))
    k = kwargs.get('k', DEFAULT_K)

    ordered = matches.sort_values('date').reset_index(drop=True)
    for _, m in ordered.iterrows():
        r1 = ratings[m['team_1']]
        r2 = ratings[m['team_2']]
        exp1 = expected_score(r1, r2)
        if pd.isna(m['winner']) or m['winner'] == 'No Result':
            score1 = 0.5
        elif m['winner'] == m['team_1']:
            score1 = 1.0
        elif m['winner'] == m['team_2']:
            score1 = 0.0
        else:
            score1 = 0.5
        ratings[m['team_1']] = r1 + k * (score1 - exp1)
        ratings[m['team_2']] = r2 + k * ((1.0 - score1) - (1.0 - exp1))

    return pd.Series(ratings, name='elo_rating').sort_values(ascending=False)
