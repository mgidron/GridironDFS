"""Window policy, implied totals, DvP indexing, and DK CSV parsing."""

from __future__ import annotations

import pandas as pd
import pytest

from gridiron import ModelConfig
from gridiron.features import (
    build_avg_team_totals,
    build_dvp,
    build_vegas_totals,
    resolve_stat_window,
)
from gridiron.matching import clean_name
from gridiron.sources import load_fantasypros_weekly, parse_game_info


# --- Window policy ------------------------------------------------------


def test_early_weeks_use_prior_season():
    window = resolve_stat_window(ModelConfig(season=2026, week=1, min_current_weeks=4))
    assert window.seasons == [2025]
    assert window.max_week is None


def test_switch_week_is_inclusive():
    """week == min_current_weeks still uses the prior season."""
    cfg = ModelConfig(season=2026, week=4, min_current_weeks=4)
    assert resolve_stat_window(cfg).seasons == [2025]


def test_after_switch_uses_current_season_to_date():
    window = resolve_stat_window(ModelConfig(season=2026, week=5, min_current_weeks=4))
    assert window.seasons == [2026]
    assert window.max_week == 4  # completed weeks only, never the slate week


def test_prior_season_weeks_week_one_uses_only_last_weeks():
    window = resolve_stat_window(ModelConfig(season=2026, week=1, prior_season_weeks=4))
    assert window.segments == ((2025, 15, 18),)


def test_prior_season_weeks_blends_in_completed_current_weeks():
    window = resolve_stat_window(ModelConfig(season=2026, week=2, prior_season_weeks=4))
    assert window.segments == ((2025, 15, 18), (2026, 1, 1))
    assert window.label == "2025 weeks 15-18 + 2026 weeks 1-1"


def test_prior_season_weeks_ignored_after_switch():
    window = resolve_stat_window(
        ModelConfig(season=2026, week=5, min_current_weeks=4, prior_season_weeks=4)
    )
    assert window.segments is None
    assert window.seasons == [2026]
    assert window.max_week == 4


def test_segmented_window_filters_each_season_by_its_own_weeks():
    window = resolve_stat_window(ModelConfig(season=2026, week=2, prior_season_weeks=4))
    df = pd.DataFrame(
        {"season": [2025, 2025, 2025, 2026, 2026], "week": [14, 15, 18, 1, 2]}
    )
    kept = window.filter(df)
    assert list(zip(kept["season"], kept["week"])) == [(2025, 15), (2025, 18), (2026, 1)]


# --- Vegas implied totals -----------------------------------------------


def _schedule(**overrides) -> pd.DataFrame:
    row = {
        "game_id": "2026_01_AAA_BBB", "season": 2026, "week": 1,
        "home_team": "KC", "away_team": "BUF", "total_line": 48.0, "spread_line": 4.5,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_implied_totals_match_spec_example():
    """Spec section 8: total 48, favourite by 4.5 -> 26.25 / 21.75."""
    out = build_vegas_totals(_schedule(), ModelConfig(season=2026, week=1))
    home = out[out["team"] == "KC"].iloc[0]
    away = out[out["team"] == "BUF"].iloc[0]
    assert home["tm_total"] == pytest.approx(26.25)
    assert away["tm_total"] == pytest.approx(21.75)


def test_negative_spread_favours_the_away_team():
    """nflverse convention: negative spread_line = away team favoured."""
    out = build_vegas_totals(_schedule(spread_line=-3.0), ModelConfig(season=2026, week=1))
    assert out[out["team"] == "BUF"].iloc[0]["tm_total"] == pytest.approx(25.5)
    assert out[out["team"] == "KC"].iloc[0]["tm_total"] == pytest.approx(22.5)


def test_implied_totals_always_reconstruct_the_game_total():
    out = build_vegas_totals(_schedule(spread_line=-7.5, total_line=51.5),
                             ModelConfig(season=2026, week=1))
    assert out["tm_total"].sum() == pytest.approx(51.5)


def test_pick_em_splits_the_total_evenly():
    out = build_vegas_totals(_schedule(spread_line=0.0), ModelConfig(season=2026, week=1))
    assert set(out["tm_total"].round(2)) == {24.0}


def test_empty_slate_raises_actionable_error():
    with pytest.raises(ValueError, match="No games found"):
        build_vegas_totals(_schedule(), ModelConfig(season=2026, week=17))


def test_avg_team_totals_average_over_the_window():
    schedule = pd.concat(
        [
            _schedule(season=2025, week=1, total_line=48.0, spread_line=4.5),   # KC 26.25
            _schedule(season=2025, week=2, total_line=44.0, spread_line=-2.0),  # KC 21.00
        ],
        ignore_index=True,
    )
    window = resolve_stat_window(ModelConfig(season=2026, week=1))
    out = build_avg_team_totals(schedule, window)
    kc = out[out["team"] == "KC"].iloc[0]
    assert kc["avg_tm_total"] == pytest.approx((26.25 + 21.00) / 2)
    assert kc["avg_tm_total_games"] == 2


# --- Defense vs. position -----------------------------------------------


def test_dvp_is_indexed_to_league_average():
    """Every position's DvP multipliers must average to exactly 1.00."""
    rows = []
    for i, (defense, allowed) in enumerate(
        [("KC", 10.0), ("BUF", 20.0), ("DEN", 30.0)]
    ):
        rows.append(
            {"player_id": f"p{i}", "position": "WR", "opponent_team": defense,
             "team": "SF", "season": 2025, "week": 1, "season_type": "REG",
             "dk_points": allowed}
        )
    dvp = build_dvp(pd.DataFrame(rows), resolve_stat_window(ModelConfig(season=2026, week=1)),
                    ModelConfig(season=2026, week=1))
    assert dvp["dvp_league_average"].iloc[0] == pytest.approx(20.0)
    assert dvp["dvp_multiplier"].mean() == pytest.approx(1.0)
    assert dvp[dvp["opponent"] == "DEN"]["dvp_multiplier"].iloc[0] == pytest.approx(1.5)


def test_dvp_sums_players_within_a_game_then_averages_across_games():
    """Two WRs in one game is 30 points allowed, not two 15-point games."""
    rows = [
        {"player_id": "a", "position": "WR", "opponent_team": "KC", "team": "SF",
         "season": 2025, "week": 1, "season_type": "REG", "dk_points": 20.0},
        {"player_id": "b", "position": "WR", "opponent_team": "KC", "team": "SF",
         "season": 2025, "week": 1, "season_type": "REG", "dk_points": 10.0},
        {"player_id": "c", "position": "WR", "opponent_team": "KC", "team": "LA",
         "season": 2025, "week": 2, "season_type": "REG", "dk_points": 10.0},
    ]
    cfg = ModelConfig(season=2026, week=1)
    dvp = build_dvp(pd.DataFrame(rows), resolve_stat_window(cfg), cfg)
    kc = dvp[dvp["opponent"] == "KC"].iloc[0]
    assert kc["dvp_points_allowed"] == pytest.approx(20.0)  # (30 + 10) / 2 games
    assert kc["dvp_games"] == 2


# --- DraftKings CSV parsing ---------------------------------------------


@pytest.mark.parametrize(
    ("game_info", "expected"),
    [
        ("TB@ATL 09/13/2026 01:00PM ET", ("TB", "ATL")),
        ("LAR@SF 09/13/2026 04:25PM ET", ("LA", "SF")),  # DK LAR -> nflverse LA
        ("GB@CHI 01:00PM ET", ("GB", "CHI")),
    ],
)
def test_parse_game_info(game_info, expected):
    assert parse_game_info(game_info) == expected


def test_unparseable_game_info_returns_na():
    away, home = parse_game_info("Postponed")
    assert pd.isna(away) and pd.isna(home)


# --- FantasyPros weekly points ------------------------------------------


def test_load_fantasypros_weekly(tmp_path):
    path = tmp_path / "fp.csv"
    path.write_text(
        "RK,PLAYER,POS,GP,1,2,AVG,TTL\n"
        "1,Caleb Williams   CHI,QB,2,37.3,20.0,28.7,57.3\n"
        "2,Trevor Lawrence   JAC,QB,1,BYE,26.1,26.1,26.1\n"
        "3,Amon-Ra St. Brown   DET,WR,1,18.7,,18.7,18.7\n"
    )
    out = load_fantasypros_weekly(path, 2026)
    rows = set(zip(out["player_name"], out["team"], out["week"], out["dk_points"]))
    assert rows == {
        ("Caleb Williams", "CHI", 1, 37.3),
        ("Caleb Williams", "CHI", 2, 20.0),
        ("Trevor Lawrence", "JAX", 2, 26.1),   # BYE dropped, JAC -> JAX
        ("Amon-Ra St. Brown", "DET", 1, 18.7),  # blank week dropped
    }
    assert set(out["season"]) == {2026}
    assert set(out["season_type"]) == {"REG"}


# --- Name cleaning ------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Odell Beckham Jr.", "odell beckham"),
        ("Marvin Harrison Jr.", "marvin harrison"),
        ("A.J. Brown", "aj brown"),
        ("D'Andre Swift", "dandre swift"),
        ("Michael Pittman Jr", "michael pittman"),
        ("Robert Griffin III", "robert griffin"),
        ("  Amon-Ra  St. Brown ", "amon ra st brown"),
    ],
)
def test_clean_name(raw, expected):
    assert clean_name(raw) == expected


def test_clean_name_handles_missing():
    assert clean_name(None) == ""
    assert clean_name(float("nan")) == ""
