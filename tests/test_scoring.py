"""DraftKings scoring, including the bonuses plain PPR leaves out."""

from __future__ import annotations

import pandas as pd
import pytest

from gridiron.scoring import dk_points


def _row(**stats) -> pd.DataFrame:
    return pd.DataFrame([stats])


def test_passing_line_with_300_yard_bonus():
    # 350 yds (14.0) + 3 TD (12) - 1 INT (-1) + 300-yd bonus (3) = 28.0
    df = _row(passing_yards=350, passing_tds=3, passing_interceptions=1)
    assert float(dk_points(df).iloc[0]) == pytest.approx(28.0)


def test_passing_just_under_bonus_threshold():
    df = _row(passing_yards=299, passing_tds=0, passing_interceptions=0)
    assert float(dk_points(df).iloc[0]) == pytest.approx(11.96)


def test_bonus_is_inclusive_at_threshold():
    at = float(dk_points(_row(passing_yards=300)).iloc[0])
    under = float(dk_points(_row(passing_yards=299.9)).iloc[0])
    assert at - under == pytest.approx(3.0, abs=0.01)


def test_rushing_receiving_double_bonus():
    # 100 rush (10 + 3) + 1 rush TD (6) + 8 rec (8) + 120 rec (12 + 3) + 1 rec TD (6) = 48.0
    df = _row(
        rushing_yards=100, rushing_tds=1,
        receptions=8, receiving_yards=120, receiving_tds=1,
    )
    assert float(dk_points(df).iloc[0]) == pytest.approx(48.0)


def test_ppr_reception_point():
    assert float(dk_points(_row(receptions=5)).iloc[0]) == pytest.approx(5.0)


def test_fumbles_and_two_point_conversions():
    # 50 rush (5) - 2 fumbles lost (-2) + 1 two-pointer (2) = 5.0
    df = _row(rushing_yards=50, fumbles_lost_total=2, rushing_2pt_conversions=1)
    assert float(dk_points(df).iloc[0]) == pytest.approx(5.0)


def test_return_and_fumble_recovery_touchdowns():
    df = _row(special_teams_tds=1, fumble_recovery_tds=1)
    assert float(dk_points(df).iloc[0]) == pytest.approx(12.0)


def test_missing_columns_are_treated_as_zero():
    """A trimmed frame must still score, not raise."""
    assert float(dk_points(_row(receptions=3)).iloc[0]) == pytest.approx(3.0)
    assert float(dk_points(pd.DataFrame([{}])).iloc[0]) == pytest.approx(0.0)


def test_nulls_are_treated_as_zero():
    df = _row(passing_yards=None, receptions=4, receiving_yards=40)
    assert float(dk_points(df).iloc[0]) == pytest.approx(8.0)


def test_dk_scoring_differs_from_plain_ppr():
    """The whole reason this module exists: bonuses PPR does not have."""
    df = _row(passing_yards=320, passing_tds=2)
    ppr_equivalent = 320 * 0.04 + 2 * 4  # no 300-yard bonus
    assert float(dk_points(df).iloc[0]) == pytest.approx(ppr_equivalent + 3.0)
