"""Unit tests for gridiron.winprob: market math, labels, and the no-leakage rule."""

import numpy as np
import pandas as pd
import pytest

from gridiron import winprob as wp


def test_american_to_prob():
    assert wp.american_to_prob(-150) == pytest.approx(0.6)
    assert wp.american_to_prob(150) == pytest.approx(0.4)
    assert wp.american_to_prob(100) == pytest.approx(0.5)


def test_no_vig_sums_to_one_and_keeps_order():
    ph, pa = wp.no_vig(wp.american_to_prob(-170), wp.american_to_prob(150))
    assert ph + pa == pytest.approx(1.0)
    assert ph > pa
    assert ph < wp.american_to_prob(-170)  # the vig was removed


def test_expected_value():
    # Fair coin at +100 is zero EV; 60% at +100 is +0.2 units.
    assert wp.expected_value(0.5, 100) == pytest.approx(0.0)
    assert wp.expected_value(0.6, 100) == pytest.approx(0.2)
    assert wp.expected_value(0.6, -150) == pytest.approx(0.6 * (100 / 150) - 0.4)


@pytest.mark.parametrize("p,label", [(0.5, "Very Close"), (0.549, "Very Close"), (0.55, "Slight Advantage"),
                                     (0.62, "Moderate Confidence"), (0.65, "Strong Confidence"),
                                     (0.70, "Very Strong Confidence"), (0.93, "Very Strong Confidence")])
def test_confidence_label(p, label):
    assert wp.confidence_label(p) == label


def test_passer_rating_bounds():
    assert wp.passer_rating([20], [20], [500], [6], [0])[0] == pytest.approx(158.3, abs=0.1)
    assert np.isnan(wp.passer_rating([0], [0], [0], [0], [0])[0])


def test_haversine():
    # Lambeau -> MetLife is roughly 750 miles.
    gb, nyg = wp.TEAM_SITES["GB"], wp.TEAM_SITES["NYG"]
    assert 700 < wp.haversine_miles(gb[0], gb[1], nyg[0], nyg[1]) < 800


def test_team_site_relocations():
    assert wp.team_site("LV", 2019) != wp.team_site("LV", 2020)
    assert wp.team_site("LA", 2015)[2] == -6  # St. Louis, Central time


def _toy_team_games():
    rows = []
    for season in (2020, 2021):
        for week in range(1, 6):
            rows.append({"team": "AAA", "season": season, "week": week,
                         "gameday": pd.Timestamp(f"{season}-09-01") + pd.Timedelta(weeks=week),
                         "played": True, "x": float(week + 10 * (season - 2020))})
    return pd.DataFrame(rows)


def test_pregame_blend_never_uses_current_or_future_games():
    tg = _toy_team_games()
    base = wp.pregame_blend(tg, ["x"], roll_cols=("x",))
    # Change game i's value: features at rows <= i must not move.
    for i in range(len(tg)):
        bumped = tg.copy()
        bumped.loc[i, "x"] += 1000
        out = wp.pregame_blend(bumped, ["x"], roll_cols=("x",))
        same_season_rows = [j for j in range(i + 1) if tg.loc[j, "season"] == tg.loc[i, "season"]]
        for col in ("x_pre", "x_r3", "x_r5", "x_r8"):
            np.testing.assert_allclose(out.loc[same_season_rows, col], base.loc[same_season_rows, col])


def test_pregame_blend_values():
    tg = _toy_team_games()
    out = wp.pregame_blend(tg, ["x"], prior_games=4, regress=0.0, roll_cols=("x",))
    # 2021 week 1: no 2021 games yet, prior = team's 2020 mean (3.0) with regress=0.
    assert out.loc[5, "x_pre"] == pytest.approx(3.0)
    # 2021 week 3: two games (11, 12) blended with 4 games of prior 3.0.
    assert out.loc[7, "x_pre"] == pytest.approx((11 + 12 + 4 * 3.0) / 6)
    # Rolling-3 crosses seasons: before 2021 week 2 -> mean(4, 5, 11).
    assert out.loc[6, "x_r3"] == pytest.approx((4 + 5 + 11) / 3)
    assert out.loc[0, "games_pre"] == 0 and out.loc[7, "games_pre"] == 2


def test_feature_sets_are_consistent():
    assert set(wp.SELECTED_SITUATIONAL) <= set(wp.SITUATIONAL_FEATURES)
    assert set(wp.WIN_FEATURES) <= set(wp.CANDIDATE_FEATURES)
    assert all(f in wp.FEATURE_LABELS for f in wp.CANDIDATE_FEATURES)
