"""Canonical NFL team abbreviations.

nflverse abbreviations are canonical, because every join in this model
ultimately lands on nflverse data. Note that nflverse uses ``LA`` (not
``LAR``) for the Rams while DraftKings uses ``LAR`` -- normalising both
sides through here is what keeps Rams players from silently dropping out
of every merge.
"""

from __future__ import annotations

import pandas as pd

#: The 32 abbreviations nflverse actually emits, verified against both
#: ``load_schedules()`` and ``load_player_stats()``.
CANONICAL_TEAMS: frozenset[str] = frozenset(
    {
        "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE",
        "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
        "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG",
        "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS",
    }
)

#: Historical relocations and vendor spellings mapped onto the canonical set.
TEAM_ALIASES: dict[str, str] = {
    # Rams: DraftKings and most vendors say LAR, nflverse says LA.
    "LAR": "LA", "STL": "LA", "RAM": "LA",
    # Raiders
    "OAK": "LV", "LVR": "LV", "RAI": "LV",
    # Chargers
    "SD": "LAC", "SDG": "LAC",
    # Commanders
    "WSH": "WAS", "WFT": "WAS", "WAS": "WAS",
    # Common 3-letter vendor variants
    "GNB": "GB", "KAN": "KC", "NWE": "NE", "NOR": "NO",
    "SFO": "SF", "TAM": "TB", "JAC": "JAX", "TEN": "TEN",
    # PFR / Sportradar style
    "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU",
}


def normalize_team(value: object) -> object:
    """Map a single team abbreviation onto its canonical nflverse form.

    Unrecognised values are upper-cased and returned unchanged so they show
    up in the validation report rather than being silently discarded.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NA
    text = str(value).strip().upper()
    if not text:
        return pd.NA
    return TEAM_ALIASES.get(text, text)


def normalize_team_series(series: pd.Series) -> pd.Series:
    """Vectorised :func:`normalize_team` for a whole column."""
    return series.map(normalize_team)


def unknown_teams(series: pd.Series) -> list[str]:
    """Return the distinct normalised values that are not canonical teams."""
    values = set(normalize_team_series(series).dropna().unique())
    return sorted(str(v) for v in values - CANONICAL_TEAMS)
