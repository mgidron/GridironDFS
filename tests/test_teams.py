"""Team normalization and the DraftKings <-> nflverse abbreviation gap."""

from __future__ import annotations

import pandas as pd
import pytest

from gridiron.teams import (
    CANONICAL_TEAMS,
    TEAM_ALIASES,
    normalize_team,
    normalize_team_series,
    unknown_teams,
)


def test_canonical_set_is_the_32_nflverse_teams():
    assert len(CANONICAL_TEAMS) == 32
    assert "LA" in CANONICAL_TEAMS  # nflverse spells the Rams "LA"
    assert "LAR" not in CANONICAL_TEAMS


def test_draftkings_rams_abbreviation_maps_to_nflverse():
    """DK says LAR, nflverse says LA. Getting this wrong drops every Ram."""
    assert normalize_team("LAR") == "LA"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("OAK", "LV"), ("SD", "LAC"), ("STL", "LA"), ("WSH", "WAS"),
        ("JAC", "JAX"), ("GNB", "GB"), ("KAN", "KC"), ("NWE", "NE"),
        ("NOR", "NO"), ("SFO", "SF"), ("TAM", "TB"), ("ARZ", "ARI"),
    ],
)
def test_historical_and_vendor_aliases(raw, expected):
    assert normalize_team(raw) == expected


def test_every_alias_target_is_canonical():
    assert set(TEAM_ALIASES.values()) <= CANONICAL_TEAMS


def test_canonical_teams_are_idempotent():
    for team in CANONICAL_TEAMS:
        assert normalize_team(team) == team


def test_case_and_whitespace_insensitive():
    assert normalize_team("  lar ") == "LA"
    assert normalize_team("kc") == "KC"


def test_missing_values_become_na():
    assert pd.isna(normalize_team(None))
    assert pd.isna(normalize_team(float("nan")))
    assert pd.isna(normalize_team("   "))


def test_unrecognised_value_passes_through_for_reporting():
    """Unknown abbreviations must survive to the validation sheet."""
    assert normalize_team("XYZ") == "XYZ"
    assert unknown_teams(pd.Series(["KC", "LAR", "XYZ"])) == ["XYZ"]


def test_series_normalization():
    out = normalize_team_series(pd.Series(["LAR", "OAK", "KC", None]))
    assert list(out[:3]) == ["LA", "LV", "KC"]
    assert pd.isna(out.iloc[3])
