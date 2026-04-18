"""
franchise_home.py
=================

Static mapping of CPL franchises to their home venues.

Why this exists
---------------
The Caribbean Premier League is unusual compared to the IPL in that franchises
play across multiple Caribbean territories, but each franchise has a clearly
designated home island/ground. Identifying whether a team is playing on home
soil is a first-order feature for pre-match prediction because:

1. Crowds in the CPL travel less than in IPL markets, so home advantage is
   genuinely concentrated at the franchise's home venue.
2. Pitch conditions favour teams who practice at a given ground
   (Providence is slow and low; Kensington Oval is flat; Warner Park has
   short boundaries).
3. Several venues ("neutral" venues, e.g. Central Broward in Florida,
   Brian Lara Academy) dilute the home advantage when used.

Franchise renaming history is handled by the :func:`canonical_franchise`
helper — e.g. Trinbago Knight Riders was originally "Trinidad & Tobago
Red Steel" in 2013–2014, Barbados Royals was "Barbados Tridents", etc.

Author: COMP6940 Group Project
"""

from __future__ import annotations

from typing import Iterable


# --------------------------------------------------------------------------- #
#  Canonical franchise names and aliases
# --------------------------------------------------------------------------- #

#: Mapping from historical team names to the canonical modern franchise name.
FRANCHISE_ALIASES: dict[str, str] = {
    # Barbados
    "Barbados Tridents": "Barbados Royals",
    "Barbados Royals": "Barbados Royals",
    # Trinbago / T&T
    "Trinidad & Tobago Red Steel": "Trinbago Knight Riders",
    "Trinbago Knight Riders": "Trinbago Knight Riders",
    # St Lucia
    "St Lucia Zouks": "Saint Lucia Kings",
    "St Lucia Kings": "Saint Lucia Kings",
    "Saint Lucia Kings": "Saint Lucia Kings",
    # St Kitts
    "St Kitts and Nevis Patriots": "Saint Kitts and Nevis Patriots",
    "Saint Kitts and Nevis Patriots": "Saint Kitts and Nevis Patriots",
    # Antigua (defunct)
    "Antigua Hawksbills": "Antigua Hawksbills",
    # Guyana
    "Guyana Amazon Warriors": "Guyana Amazon Warriors",
    # Jamaica
    "Jamaica Tallawahs": "Jamaica Tallawahs",
}


#: Mapping from canonical franchise name → set of venues considered home.
#:
#: Where a franchise plays at multiple regular home grounds (e.g. TKR uses
#: both Queen's Park Oval and Brian Lara Cricket Academy), all are included.
FRANCHISE_HOME_VENUES: dict[str, set[str]] = {
    "Barbados Royals": {
        "Kensington Oval, Bridgetown",
        "Kensington Oval",
    },
    "Trinbago Knight Riders": {
        "Queen's Park Oval, Port of Spain",
        "Queen's Park Oval",
        "Brian Lara Stadium, Tarouba",
        "Brian Lara Cricket Academy",
        "Brian Lara Stadium",
    },
    "Saint Lucia Kings": {
        "Daren Sammy National Cricket Stadium, Gros Islet",
        "Daren Sammy National Cricket Stadium",
        "Daren Sammy Cricket Ground",
        "Beausejour Stadium, Gros Islet",
        "Beausejour Stadium",
    },
    "Saint Kitts and Nevis Patriots": {
        "Warner Park, Basseterre",
        "Warner Park",
    },
    "Guyana Amazon Warriors": {
        "Providence Stadium",
        "Providence Stadium, Guyana",
    },
    "Jamaica Tallawahs": {
        "Sabina Park, Kingston",
        "Sabina Park",
    },
    "Antigua Hawksbills": {
        "Sir Vivian Richards Stadium, North Sound",
        "Sir Vivian Richards Stadium",
    },
}


#: Venues that are always neutral (no franchise calls them home).
NEUTRAL_VENUES: set[str] = {
    "Central Broward Regional Park Stadium Turf Ground",
    "Central Broward Regional Park Stadium",
    "Brian Lara Stadium, Tarouba",        # used for neutral knockouts
    "Guyana National Stadium, Providence",
}


# --------------------------------------------------------------------------- #
#  Lookup helpers
# --------------------------------------------------------------------------- #

def canonical_franchise(team_name: str | None) -> str | None:
    """Return the canonical modern name for a (possibly historical) team name.

    Unknown team names are returned unchanged — we never want to silently drop
    a row just because our alias table is incomplete.
    """
    if team_name is None:
        return None
    return FRANCHISE_ALIASES.get(team_name.strip(), team_name.strip())


def is_home_venue(team_name: str, venue: str) -> bool:
    """Return True iff ``team_name`` considers ``venue`` a home ground.

    Uses canonical name lookup internally, so historical franchise names work.
    """
    if team_name is None or venue is None:
        return False
    canonical = canonical_franchise(team_name)
    homes = FRANCHISE_HOME_VENUES.get(canonical, set())
    # Match either exact or prefix (handles "Kensington Oval" vs
    # "Kensington Oval, Bridgetown").
    venue_clean = venue.strip()
    if venue_clean in homes:
        return True
    for home in homes:
        if venue_clean.startswith(home.split(',')[0].strip()):
            return True
    return False


def is_neutral_venue(venue: str, teams: Iterable[str]) -> bool:
    """Return True iff the venue is neutral for the two teams playing.

    A venue is neutral if *neither* team treats it as home, OR if the venue
    is in the explicit :data:`NEUTRAL_VENUES` list.
    """
    if venue is None:
        return True
    if venue.strip() in NEUTRAL_VENUES:
        return True
    return not any(is_home_venue(t, venue) for t in teams if t is not None)


def home_team_for(venue: str, teams: Iterable[str]) -> str | None:
    """If one of ``teams`` plays at ``venue`` as home, return that team."""
    for team in teams:
        if team is not None and is_home_venue(team, venue):
            return team
    return None
