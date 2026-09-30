"""Unit tests for the snap-based projection model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridiron.features import StatWindow
from gridiron.snaps import (
    SnapConfig,
    build_opponent_weight,
    build_snap_rates,
    build_team_game_snaps,
    build_team_pace,
    build_vegas,
    calculate_fp_per_snap,
    calculate_implied_team_total,
    calculate_projected_snaps,
    calculate_projections,
    sort_projections,
    to_display_frame,
    validate_snap_inputs,
)

WINDOW = StatWindow(seasons=[2025], max_week=None, label="2025 full season")


@pytest.fixture
def config() -> SnapConfig:
    return SnapConfig(season=2026, week=1)


# ---------------------------------------------------------------------------
# Sections 13 and 17: the projection chain
# ---------------------------------------------------------------------------


def test_reference_row_from_the_spreadsheet():
    """The Dak Prescott row of the reference workbook, end to end.

    Team snaps 75.0, opponent snaps 59.0, snap share 98.7%, 0.40 fantasy
    points per snap, opponent weight 1.17.
    """
    df = pd.DataFrame(
        {
            "team_snaps": [75.0],
            "opp_snaps": [59.0],
            "snap_pct": [0.987],
            "fp_per_snap": [0.40],
            "opp_weight": [1.17],
            "salary": [7200],
        }
    )
    out = calculate_projections(df)

    assert out.loc[0, "proj_snaps"] == pytest.approx(67.0)
    assert out.loc[0, "proj_points"] == pytest.approx(67.0 * 0.987 * 0.40 * 1.17)
    assert out.loc[0, "proj_points"] == pytest.approx(30.9484, abs=1e-4)
    # Section 18: points per $1,000 of salary.
    assert out.loc[0, "proj_value"] == pytest.approx(30.9484 / 7.2, abs=1e-4)


def test_projected_snaps_is_the_midpoint():
    team = pd.Series([70.0, 60.0, 64.0])
    opponent = pd.Series([60.0, 60.0, 66.0])
    assert list(calculate_projected_snaps(team, opponent)) == [65.0, 60.0, 65.0]


# ---------------------------------------------------------------------------
# Sections 14 and 15: Vegas orientation
# ---------------------------------------------------------------------------


def test_implied_team_total_matches_the_spec_example():
    """A 3.5-point favourite in a 45-point game is implied for 24.25."""
    total = calculate_implied_team_total(pd.Series([45.0]), pd.Series([-3.5]))
    assert total.iloc[0] == pytest.approx(24.25)


def test_underdog_gets_the_smaller_share_of_the_total():
    total = calculate_implied_team_total(pd.Series([45.0]), pd.Series([3.5]))
    assert total.iloc[0] == pytest.approx(20.75)


def test_build_vegas_shows_the_favourite_as_negative(config):
    """nflverse ``spread_line`` is positive when home is favoured."""
    schedule = pd.DataFrame(
        {
            "game_id": ["2026_01_NE_SEA"],
            "season": [2026],
            "week": [1],
            "home_team": ["SEA"],
            "away_team": ["NE"],
            "spread_line": [3.0],
            "total_line": [44.5],
        }
    )
    out = build_vegas(schedule, config).set_index("team")

    assert out.loc["SEA", "spread"] == pytest.approx(-3.0)
    assert out.loc["NE", "spread"] == pytest.approx(3.0)
    assert out.loc["SEA", "implied_team_total"] == pytest.approx(23.75)
    assert out.loc["NE", "implied_team_total"] == pytest.approx(20.75)
    assert out["implied_team_total"].sum() == pytest.approx(44.5)


def test_build_vegas_rejects_an_empty_slate(config):
    schedule = pd.DataFrame(
        {
            "game_id": ["2025_01_A_B"], "season": [2025], "week": [1],
            "home_team": ["SEA"], "away_team": ["NE"],
            "spread_line": [3.0], "total_line": [44.5],
        }
    )
    with pytest.raises(ValueError, match="No games found"):
        build_vegas(schedule, config)


# ---------------------------------------------------------------------------
# Sections 8 and 11: snaps
# ---------------------------------------------------------------------------


def _snap_frame() -> pd.DataFrame:
    """Two teams, one game each, with a lineman pinning the team total."""
    return pd.DataFrame(
        {
            "game_id": ["g1"] * 4 + ["g2"] * 2,
            "season": [2025] * 6,
            "week": [1] * 6,
            "game_type": ["REG"] * 6,
            "player": ["Lineman", "Starter", "Backup", "OppLineman", "Lineman", "Starter"],
            "pfr_player_id": ["L1", "S1", "B1", "L2", "L1", "S1"],
            "position": ["T", "WR", "WR", "T", "T", "WR"],
            "team": ["DAL", "DAL", "DAL", "PHI", "DAL", "DAL"],
            "opponent": ["PHI", "PHI", "PHI", "DAL", "NYG", "NYG"],
            "offense_snaps": [70.0, 63.0, 7.0, 60.0, 60.0, 48.0],
            "offense_pct": [1.0, 0.9, 0.1, 1.0, 1.0, 0.8],
        }
    )


def test_team_snaps_equal_snaps_divided_by_share(config):
    """``max(offense_snaps)`` is the team total because linemen never leave."""
    snaps = _snap_frame()
    per_game = build_team_game_snaps(snaps, WINDOW, config).set_index(["game_id", "team"])

    assert per_game.loc[("g1", "DAL"), "team_game_snaps"] == 70.0
    # The starter played 63 snaps at a 90% share -> a 70-snap team total.
    assert 63.0 / 0.9 == pytest.approx(per_game.loc[("g1", "DAL"), "team_game_snaps"])


def test_team_pace_averages_across_games(config):
    snaps = _snap_frame()
    pace = build_team_pace(build_team_game_snaps(snaps, WINDOW, config)).set_index("team")

    assert pace.loc["DAL", "team_snaps"] == pytest.approx(65.0)  # (70 + 60) / 2
    assert pace.loc["DAL", "pace_games"] == 2
    assert pace.loc["PHI", "team_snaps"] == pytest.approx(60.0)


def test_snap_rates_average_the_share_and_sum_the_snaps(config):
    rates = build_snap_rates(_snap_frame(), WINDOW, config).set_index("pfr_id")

    assert rates.loc["S1", "snap_pct"] == pytest.approx(0.85)  # (0.9 + 0.8) / 2
    assert rates.loc["S1", "offense_snaps"] == pytest.approx(111.0)
    assert rates.loc["S1", "snap_games"] == 2


def test_snap_rates_ignore_the_postseason(config):
    snaps = _snap_frame()
    snaps.loc[snaps.index[-1], "game_type"] = "POST"
    rates = build_snap_rates(snaps, WINDOW, config).set_index("pfr_id")

    assert rates.loc["S1", "snap_games"] == 1
    assert rates.loc["S1", "snap_pct"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# Section 9: fantasy points per snap
# ---------------------------------------------------------------------------


def test_fp_per_snap_pools_totals(config):
    df = pd.DataFrame({"offense_snaps": [500.0], "fantasy_points": [150.0]})
    out = calculate_fp_per_snap(df, config)

    assert out.loc[0, "fp_per_snap"] == pytest.approx(0.3)
    assert out.loc[0, "fp_per_100_snaps"] == pytest.approx(30.0)
    assert not out.loc[0, "low_snap_sample"]


def test_fp_per_snap_blanks_a_small_sample(config):
    """A three-snap touchdown must not become a 4.0 points-per-snap rate."""
    df = pd.DataFrame({"offense_snaps": [3.0], "fantasy_points": [12.0]})
    out = calculate_fp_per_snap(df, config)

    assert np.isnan(out.loc[0, "fp_per_snap"])
    assert out.loc[0, "low_snap_sample"]


# ---------------------------------------------------------------------------
# Section 16: opponent weight
# ---------------------------------------------------------------------------


def test_opponent_weight_is_indexed_to_the_league_average(config):
    team_stats = pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g2", "g2"],
            "season": [2025] * 4,
            "week": [1, 1, 2, 2],
            "season_type": ["REG"] * 4,
            "team": ["DAL", "PHI", "DAL", "NYG"],
            "opponent_team": ["PHI", "DAL", "NYG", "DAL"],
            "passing_yards": [300.0, 200.0, 250.0, 150.0],
            "sack_yards_lost": [-20.0, -10.0, -10.0, -20.0],
            "rushing_yards": [100.0, 60.0, 80.0, 70.0],
        }
    )
    team_game_snaps = pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g2", "g2"],
            "team": ["DAL", "PHI", "DAL", "NYG"],
            "team_game_snaps": [70.0, 60.0, 65.0, 55.0],
        }
    )
    out = build_opponent_weight(team_stats, team_game_snaps, WINDOW, config).set_index(
        "opponent"
    )

    # PHI's defence faced DAL's 380 net yards on 70 snaps.
    assert out.loc["PHI", "opp_yards_per_play"] == pytest.approx(380.0 / 70.0)
    assert out["opp_weight"].mean() == pytest.approx(1.0)


@pytest.mark.parametrize("weights", [[1.2, 0.8, 1.0], [5.0, 5.0]])
def test_opponent_weight_league_mean_is_exactly_one(weights):
    """A mean that drifts off 1.00 is the signature of a broken join."""
    series = pd.Series(weights)
    assert (series / series.mean()).mean() == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Section 22: missing data is never zero
# ---------------------------------------------------------------------------


def _pool_row(**overrides) -> pd.DataFrame:
    base = {
        "player_name": "Test Player", "position": "WR", "team": "DAL",
        "opponent": "PHI", "salary": 6000, "week": 1,
        "gsis_id": "00-0000001", "pfr_id": "T1",
        "snap_pct": 0.9, "offense_snaps": 600.0, "fantasy_points": 180.0,
        "team_snaps": 65.0, "opp_snaps": 61.0, "opp_weight": 1.05,
        "spread": -3.0, "over_under": 47.0, "implied_team_total": 25.0,
        "fp_per_snap": 0.3,
    }
    base.update(overrides)
    return pd.DataFrame([base])


def test_a_player_without_snaps_projects_to_nan_not_zero():
    df = calculate_projections(_pool_row(snap_pct=np.nan, fp_per_snap=np.nan))

    assert np.isnan(df.loc[0, "proj_points"])
    assert np.isnan(df.loc[0, "proj_value"])
    assert df.loc[0, "proj_points"] != 0.0


def test_missing_opponent_weight_blanks_the_projection():
    df = calculate_projections(_pool_row(opp_weight=np.nan))
    assert np.isnan(df.loc[0, "proj_points"])


def test_a_measured_zero_stays_zero(config):
    """A blocking tight end who never touched the ball really does project 0.

    Section 22 forbids substituting zero for *missing* data. It does not
    forbid zero when zero is the measurement -- the two must stay
    distinguishable, so this case is pinned alongside the NaN one above.
    """
    df = calculate_fp_per_snap(
        _pool_row(offense_snaps=133.0, fantasy_points=0.0, fp_per_snap=None),
        config,
    )
    out = calculate_projections(df)

    assert out.loc[0, "fp_per_snap"] == 0.0
    assert out.loc[0, "proj_points"] == 0.0
    assert not np.isnan(out.loc[0, "proj_points"])


def test_zero_salary_does_not_divide_by_zero():
    df = calculate_projections(_pool_row(salary=0))
    assert np.isnan(df.loc[0, "proj_value"])


def test_validation_flags_an_unmatched_player(config):
    df = calculate_projections(_pool_row(gsis_id=None, pfr_id=None, snap_pct=np.nan,
                                         fp_per_snap=np.nan))
    issues = validate_snap_inputs(df, config)

    assert "unmatched_player" in set(issues["issue"])
    assert set(issues.columns) == {
        "severity", "issue", "player", "position", "team", "opponent", "detail"
    }


def test_validation_flags_a_player_with_no_pfr_id(config):
    df = calculate_projections(_pool_row(pfr_id=None, snap_pct=np.nan, fp_per_snap=np.nan))
    assert "unmatched_pfr_id" in set(validate_snap_inputs(df, config)["issue"])


def test_validation_flags_an_unknown_team(config):
    df = calculate_projections(_pool_row(team="ZZZ"))
    assert "unknown_team" in set(validate_snap_inputs(df, config)["issue"])


def test_a_clean_row_raises_no_issues(config):
    df = calculate_projections(_pool_row())
    assert validate_snap_inputs(df, config).empty


# ---------------------------------------------------------------------------
# Sections 19 and 21: presentation
# ---------------------------------------------------------------------------


def test_sort_orders_cover_the_spec():
    df = pd.DataFrame(
        {
            "proj_points": [10.0, 30.0, 20.0],
            "proj_value": [3.0, 1.0, 2.0],
            "salary": [5000, 9000, 7000],
            "snap_pct": [0.5, 0.9, 0.7],
            "proj_snaps": [60.0, 70.0, 65.0],
        }
    )
    assert list(sort_projections(df, "proj_points")["proj_points"]) == [30.0, 20.0, 10.0]
    assert list(sort_projections(df, "proj_value")["proj_value"]) == [3.0, 2.0, 1.0]
    assert list(sort_projections(df, "salary")["salary"]) == [5000, 7000, 9000]
    assert list(sort_projections(df, "snap_pct")["snap_pct"]) == [0.9, 0.7, 0.5]
    assert list(sort_projections(df, "proj_snaps")["proj_snaps"]) == [70.0, 65.0, 60.0]


def test_unprojected_players_sort_to_the_bottom():
    df = pd.DataFrame({"proj_points": [10.0, np.nan, 20.0]})
    assert np.isnan(sort_projections(df, "proj_points")["proj_points"].iloc[-1])


def test_sort_rejects_an_unknown_key():
    with pytest.raises(ValueError, match="key must be one of"):
        sort_projections(pd.DataFrame({"proj_points": [1.0]}), "nonsense")


def test_display_frame_is_the_seventeen_spec_columns():
    df = calculate_projections(_pool_row())
    display = to_display_frame(df)

    assert list(display.columns) == [
        "Name", "Team", "Position", "Week", "Opponent", "Salary", "Snap %",
        "Team Snaps", "Opponent Snaps", "Proj Snap", "FPs/Snap", "Proj Pts",
        "Proj Value", "Spread", "O/U", "Implied Team Total", "Opp Weight",
    ]
    # Snap % stays a 0-1 fraction so Excel's percent format is genuine.
    assert display.loc[0, "Snap %"] == pytest.approx(0.9)


def test_config_rejects_bad_settings():
    with pytest.raises(ValueError, match="week must be"):
        SnapConfig(week=0)
    with pytest.raises(ValueError, match="min_snaps must be"):
        SnapConfig(min_snaps=0)
    with pytest.raises(ValueError, match="sort_by must be"):
        SnapConfig(sort_by="nonsense")


def test_config_week_one_falls_back_to_the_prior_season():
    """Section 10 has no current-season sample in week 1; 2025 fills in."""
    from gridiron.features import resolve_stat_window

    window = resolve_stat_window(SnapConfig(season=2026, week=1))
    assert window.seasons == [2025]
    assert window.max_week is None


def test_config_switches_to_the_current_season_once_enough_weeks_are_played():
    from gridiron.features import resolve_stat_window

    window = resolve_stat_window(SnapConfig(season=2026, week=6, min_current_weeks=4))
    assert window.seasons == [2026]
    assert window.max_week == 5


def test_prior_season_weeks_window_for_snap_config():
    from gridiron.features import resolve_stat_window

    window = resolve_stat_window(SnapConfig(season=2026, week=2, prior_season_weeks=4))
    assert window.segments == ((2025, 15, 18), (2026, 1, 1))


def test_snap_rates_respect_segmented_window():
    """2025 week 14 and 2026 week 2 fall outside a week-2 window."""
    import pandas as pd
    import pytest

    from gridiron.features import resolve_stat_window
    from gridiron.snaps import build_snap_rates

    cfg = SnapConfig(season=2026, week=2, prior_season_weeks=4)
    snaps = pd.DataFrame(
        [
            {"pfr_player_id": "p1", "season": season, "week": week, "game_type": "REG",
             "offense_pct": pct, "offense_snaps": round(pct * 60)}
            for season, week, pct in [(2025, 14, 0.9), (2025, 15, 0.5), (2026, 1, 0.7), (2026, 2, 0.1)]
        ]
    )
    out = build_snap_rates(snaps, resolve_stat_window(cfg), cfg)
    assert out.loc[0, "snap_games"] == 2
    assert out.loc[0, "snap_pct"] == pytest.approx(0.6)


def test_nflverse_weekly_seasons_skip_current_season_when_csv_set():
    from pathlib import Path

    from gridiron.features import resolve_stat_window
    from gridiron.model import nflverse_weekly_seasons

    cfg = SnapConfig(season=2026, week=2, prior_season_weeks=4)
    window = resolve_stat_window(cfg)
    assert nflverse_weekly_seasons(window, cfg) == [2025, 2026]
    with_csv = cfg.with_(current_season_points_path=Path("points.csv"))
    assert nflverse_weekly_seasons(window, with_csv) == [2025]
