"""ECR-derived baselines: curve fitting, guardrails, and flagging.

All pure-function tests on synthetic frames -- no network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridiron import ModelConfig
from gridiron.rankings import (
    MIN_ESTIMATED_STD_DEV,
    SOURCE_ECR,
    SOURCE_GAME_LOG,
    estimate_baselines,
    fit_ecr_curve,
    fit_std_curve,
    fits_to_frame,
)


@pytest.fixture
def config() -> ModelConfig:
    return ModelConfig(season=2026, week=1, min_ecr_fit_players=5)


def _known(n=20, position="WR", slope=-6.0, intercept=30.0):
    """Players with a real baseline following ppg = intercept + slope*log(ecr)."""
    ecr = np.arange(1, n + 1, dtype=float)
    ppg = intercept + slope * np.log(ecr)
    return pd.DataFrame(
        {
            "player_name": [f"p{i}" for i in range(n)],
            "clean_name": [f"p{i}" for i in range(n)],
            "position": position,
            "ecr": ecr,
            "ppg": ppg,
            "mean": ppg,
            "std_dev": 0.5 * ppg + 2.0,
        }
    )


# --- Curve fitting ------------------------------------------------------


def test_fit_recovers_a_known_ecr_relationship(config):
    fits = fit_ecr_curve(_known(slope=-6.0, intercept=30.0), config)
    fit = fits["WR"]
    assert fit.slope == pytest.approx(-6.0, abs=1e-6)
    assert fit.intercept == pytest.approx(30.0, abs=1e-6)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-6)
    assert fit.n == 20


def test_fit_recovers_a_known_std_relationship(config):
    fit = fit_std_curve(_known(), config)["WR"]
    assert fit.slope == pytest.approx(0.5, abs=1e-6)
    assert fit.intercept == pytest.approx(2.0, abs=1e-6)


def test_position_below_threshold_is_skipped_not_extrapolated(config):
    """Three points must not become a curve."""
    assert "WR" not in fit_ecr_curve(_known(n=3), config)


def test_position_outside_config_is_never_fitted(config):
    assert "K" not in fit_ecr_curve(_known(position="K"), config)


def test_fits_to_frame_reports_diagnostics(config):
    known = _known()
    frame = fits_to_frame(fit_ecr_curve(known, config), fit_std_curve(known, config))
    assert set(frame.columns) == {
        "position", "curve", "slope", "intercept", "r_squared", "n_players"
    }
    assert set(frame["curve"]) == {"ppg~log(ecr)", "std~mean"}


# --- Estimation ---------------------------------------------------------


def _pool_with_gap(config):
    """20 players with baselines plus one rookie who has only an ECR."""
    known = _known()
    known["baseline_source"] = SOURCE_GAME_LOG
    rookie = pd.DataFrame(
        [{"player_name": "Rookie", "clean_name": "rookie", "position": "WR",
          "ppg": np.nan, "mean": np.nan, "std_dev": np.nan, "baseline_source": pd.NA}]
    )
    pool = pd.concat([known.drop(columns="ecr"), rookie], ignore_index=True)
    rankings = pd.DataFrame(
        {
            "clean_name": list(known["clean_name"]) + ["rookie"],
            "position": "WR",
            "team": "KC",
            "ecr": list(known["ecr"]) + [10.0],
            "ecr_sd": 1.0,
        }
    )
    return pool, rankings


def test_fills_the_gap_and_flags_it(config):
    pool, rankings = _pool_with_gap(config)
    out, fits = estimate_baselines(pool, rankings, config)

    rookie = out[out["player_name"] == "Rookie"].iloc[0]
    assert pd.notna(rookie["ppg"])
    assert rookie["baseline_source"] == SOURCE_ECR
    # ppg = 30 - 6*log(10) ~= 16.18
    assert rookie["ppg"] == pytest.approx(30.0 - 6.0 * np.log(10.0), abs=0.01)
    assert not fits.empty


def test_mean_matches_estimated_ppg(config):
    pool, rankings = _pool_with_gap(config)
    rookie = estimate_baselines(pool, rankings, config)[0].query("player_name == 'Rookie'").iloc[0]
    assert rookie["mean"] == pytest.approx(rookie["ppg"])


def test_std_dev_is_estimated_and_positive(config):
    pool, rankings = _pool_with_gap(config)
    rookie = estimate_baselines(pool, rankings, config)[0].query("player_name == 'Rookie'").iloc[0]
    assert rookie["std_dev"] >= MIN_ESTIMATED_STD_DEV
    assert rookie["std_dev"] == pytest.approx(0.5 * rookie["ppg"] + 2.0, abs=0.01)


def test_never_overwrites_a_real_baseline(config):
    """The whole point: measured values must survive untouched."""
    pool, rankings = _pool_with_gap(config)
    before = pool.dropna(subset=["ppg"]).set_index("player_name")["ppg"]
    after = estimate_baselines(pool, rankings, config)[0].set_index("player_name")["ppg"]
    pd.testing.assert_series_equal(before, after.loc[before.index], check_names=False)
    assert (
        estimate_baselines(pool, rankings, config)[0]
        .query("player_name != 'Rookie'")["baseline_source"]
        .eq(SOURCE_GAME_LOG)
        .all()
    )


def test_player_without_a_ranking_stays_blank(config):
    pool, rankings = _pool_with_gap(config)
    pool.loc[pool["player_name"] == "Rookie", "player_name"] = "Unranked"
    pool.loc[pool["clean_name"] == "rookie", "clean_name"] = "unranked"
    out, _ = estimate_baselines(pool, rankings, config)
    row = out[out["player_name"] == "Unranked"].iloc[0]
    assert pd.isna(row["ppg"])
    assert pd.isna(row["baseline_source"])


def test_estimate_is_clamped_to_the_observed_range(config):
    """A wild ECR must not produce a wild projection."""
    pool, rankings = _pool_with_gap(config)
    rankings.loc[rankings["clean_name"] == "rookie", "ecr"] = 0.001  # absurdly good
    out, _ = estimate_baselines(pool, rankings, config)
    rookie = out[out["player_name"] == "Rookie"].iloc[0]
    observed_max = pool["ppg"].max()
    assert 0.0 <= rookie["ppg"] <= observed_max


def test_estimate_never_goes_negative(config):
    pool, rankings = _pool_with_gap(config)
    rankings.loc[rankings["clean_name"] == "rookie", "ecr"] = 1e6  # absurdly bad
    out, _ = estimate_baselines(pool, rankings, config)
    assert out[out["player_name"] == "Rookie"].iloc[0]["ppg"] >= 0.0


def test_disabled_by_config_leaves_everything_alone(config):
    pool, rankings = _pool_with_gap(config)
    out, fits = estimate_baselines(pool, rankings, config.with_(estimate_missing_baselines=False))
    assert pd.isna(out[out["player_name"] == "Rookie"].iloc[0]["ppg"])
    assert fits.empty


def test_empty_rankings_are_handled(config):
    pool, _ = _pool_with_gap(config)
    out, fits = estimate_baselines(pool, pd.DataFrame(), config)
    assert pd.isna(out[out["player_name"] == "Rookie"].iloc[0]["ppg"])
    assert fits.empty


def test_insufficient_support_leaves_the_gap_blank(config):
    """If the position cannot be fitted, nothing is invented for it."""
    pool, rankings = _pool_with_gap(config)
    out, _ = estimate_baselines(pool, rankings, config.with_(min_ecr_fit_players=500))
    assert pd.isna(out[out["player_name"] == "Rookie"].iloc[0]["ppg"])
