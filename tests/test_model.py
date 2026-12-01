"""Reference validation for the projection engine.

The Derek Carr row from the reference spreadsheet is the regression anchor:
if any of these numbers move, the model no longer reproduces the sheet it
was built from.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridiron import ModelConfig
from gridiron.model import (
    apply_model,
    calculate_probabilities,
    calculate_projected_points,
    calculate_projected_value,
    calculate_thresholds,
    calculate_vegas_multiplier,
    filter_pool,
    sort_projections,
)

# Reference row: Derek Carr, from the model spec and the screenshot.
CARR = dict(ppg=19.08, salary=7300, dvp=1.409, tm_total=25.00, avg_tm_total=21.19,
            mean=19.08, std_dev=8.64)


@pytest.fixture
def config() -> ModelConfig:
    return ModelConfig(season=2026, week=1)


def test_value_thresholds():
    """$7,300 -> 14.60 / 21.90 / 29.20."""
    t = calculate_thresholds(CARR["salary"])
    assert t[2] == pytest.approx(14.60)
    assert t[3] == pytest.approx(21.90)
    assert t[4] == pytest.approx(29.20)


def test_vegas_multiplier():
    """DIFF = TmTot / AvgTmTot = 25.00 / 21.19 = 1.18."""
    diff = calculate_vegas_multiplier(CARR["tm_total"], CARR["avg_tm_total"])
    assert float(diff) == pytest.approx(1.18, abs=0.005)


def test_projected_points_multiplicative_matches_reference(config):
    """The reference sheet is multiplicative: PPG * DVP * DIFF ~= 31.73.

    Tolerance is 0.02 because the sheet's own inputs are rounded for display
    (PPG 19.08, DVP 1.409, TmTot 25.00, AvgTmTot 21.19); recomputing from
    those printed values gives 31.7175, which is why the spec says
    "approximately 31.73". The additive form misses by 1.41 -- 70x further
    out -- so the tolerance still cleanly separates the two modes.
    """
    diff = calculate_vegas_multiplier(CARR["tm_total"], CARR["avg_tm_total"])
    points = calculate_projected_points(CARR["ppg"], CARR["dvp"], diff, config)
    assert float(points) == pytest.approx(31.73, abs=0.02)


def test_additive_mode_differs_from_reference(config):
    """The PDF's additive formula gives ~30.31, not the 31.73 it claims.

    Pinned deliberately: the two modes must not silently converge, or the
    multiplicative default would be pointless.
    """
    diff = calculate_vegas_multiplier(CARR["tm_total"], CARR["avg_tm_total"])
    additive = calculate_projected_points(
        CARR["ppg"], CARR["dvp"], diff, config.with_(projection_mode="additive")
    )
    assert float(additive) == pytest.approx(30.31, abs=0.01)


def test_projected_value():
    """31.73 / 7.3 ~= 4.35."""
    value = calculate_projected_value(31.73, CARR["salary"])
    assert float(value) == pytest.approx(4.35, abs=0.01)


def test_probabilities_match_reference_sheet():
    """Sheet reports 69.80% / 37.21% / 12.07% for Carr."""
    thresholds = calculate_thresholds(CARR["salary"])
    probs = {
        m: float(calculate_probabilities(thresholds[m], CARR["mean"], CARR["std_dev"]))
        for m in (2, 3, 4)
    }
    assert probs[2] == pytest.approx(0.6980, abs=0.0001)
    assert probs[3] == pytest.approx(0.3721, abs=0.0001)
    assert probs[4] == pytest.approx(0.1207, abs=0.0001)


def test_probabilities_use_mean_not_projection():
    """loc is the historical Mean; using ProjectedPoints would give ~97%."""
    threshold = calculate_thresholds(CARR["salary"])[2]
    from_mean = float(calculate_probabilities(threshold, CARR["mean"], CARR["std_dev"]))
    from_projection = float(calculate_probabilities(threshold, 31.73, CARR["std_dev"]))
    assert from_mean == pytest.approx(0.6980, abs=0.0001)
    assert from_projection > 0.95


@pytest.mark.parametrize("std_dev", [0.0, -1.0, np.nan])
def test_degenerate_std_dev_gives_nan(std_dev):
    """norm.sf is never called on a non-positive or missing scale."""
    assert np.isnan(float(calculate_probabilities(14.6, 19.08, std_dev)))


def test_missing_mean_gives_nan():
    assert np.isnan(float(calculate_probabilities(14.6, np.nan, 8.64)))


def test_apply_model_end_to_end(config):
    """The full column chain reproduces the reference row inside a frame."""
    df = pd.DataFrame(
        [
            {
                "player_name": "Derek Carr", "position": "QB", "team": "LV",
                "opponent": "NO", "salary": CARR["salary"], "ppg": CARR["ppg"],
                "dvp_multiplier": CARR["dvp"], "tm_total": CARR["tm_total"],
                "avg_tm_total": CARR["avg_tm_total"], "mean": CARR["mean"],
                "std_dev": CARR["std_dev"], "status": None, "injury": None,
            }
        ]
    )
    out = apply_model(df, config).iloc[0]
    assert out["threshold_2x"] == pytest.approx(14.60)
    assert out["threshold_3x"] == pytest.approx(21.90)
    assert out["threshold_4x"] == pytest.approx(29.20)
    assert out["vegas_multiplier"] == pytest.approx(1.18, abs=0.005)
    assert out["projected_points"] == pytest.approx(31.73, abs=0.02)
    assert out["projected_value"] == pytest.approx(4.35, abs=0.01)
    assert out["prob_2x"] == pytest.approx(0.6980, abs=0.0001)


def test_missing_inputs_propagate_as_nan(config):
    """A missing DvP or Vegas total must not silently become a projection."""
    df = pd.DataFrame(
        [
            {"player_name": "No DvP", "position": "WR", "team": "KC", "opponent": "XX",
             "salary": 5000, "ppg": 10.0, "dvp_multiplier": np.nan, "tm_total": 24.0,
             "avg_tm_total": 22.0, "mean": 10.0, "std_dev": 4.0, "status": None, "injury": None},
            {"player_name": "No Vegas", "position": "WR", "team": "KC", "opponent": "DEN",
             "salary": 5000, "ppg": 10.0, "dvp_multiplier": 1.05, "tm_total": np.nan,
             "avg_tm_total": 22.0, "mean": 10.0, "std_dev": 4.0, "status": None, "injury": None},
        ]
    )
    out = apply_model(df, config)
    assert out["projected_points"].isna().all()
    # ...but thresholds and probabilities, which do not depend on them, survive.
    assert out["threshold_2x"].notna().all()
    assert out["prob_2x"].notna().all()


def test_filter_pool_injury_rules(config):
    df = pd.DataFrame(
        [
            {"player_name": "Healthy", "position": "RB", "status": None},
            {"player_name": "Q", "position": "RB", "status": "Questionable"},
            {"player_name": "Out", "position": "RB", "status": "Out"},
            {"player_name": "Stashed", "position": "RB", "status": "IR"},
            {"player_name": "Kicker", "position": "K", "status": None},
        ]
    )
    kept = set(filter_pool(df, config)["player_name"])
    assert kept == {"Healthy", "Q"}  # OUT/IR excluded, K outside positions

    strict = set(filter_pool(df, config.with_(include_questionable=False))["player_name"])
    assert strict == {"Healthy"}

    loose = set(filter_pool(df, config.with_(exclude_out=False, exclude_ir=False))["player_name"])
    assert loose == {"Healthy", "Q", "Out", "Stashed"}


def test_sort_puts_unprojected_players_last(config):
    df = pd.DataFrame(
        {
            "player_name": ["low", "high", "none"],
            "projected_points": [10.0, 30.0, np.nan],
            "projected_value": [2.0, 4.0, np.nan],
        }
    )
    assert list(sort_projections(df, config)["player_name"]) == ["high", "low", "none"]


def test_config_rejects_bad_mode():
    with pytest.raises(ValueError, match="projection_mode"):
        ModelConfig(projection_mode="geometric")


def test_nflverse_weekly_seasons_skip_current_season_when_csv_set():
    from pathlib import Path

    from gridiron.features import resolve_stat_window
    from gridiron.model import nflverse_weekly_seasons

    cfg = ModelConfig(season=2026, week=2, prior_season_weeks=4)
    window = resolve_stat_window(cfg)
    assert nflverse_weekly_seasons(window, cfg) == [2025, 2026]
    with_csv = cfg.with_(current_season_points_path=Path("points.csv"))
    assert nflverse_weekly_seasons(window, with_csv) == [2025]
