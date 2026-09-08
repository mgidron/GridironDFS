"""Expert-consensus-rank baselines for players with no game log.

In Week 1 the statistical window is the prior season, so every rookie has no
history and drops out of the slate entirely -- including expensive ones. This
module fills that gap from FantasyPros expert consensus rank (ECR), which
nflverse ships via ``load_ff_rankings()``.

Two curves are fitted **at runtime from the current window**, never hard-coded:

    ppg     ~ a + b*log(ecr)     per position
    std_dev ~ a*mean + b         per position

Both are fitted on players who *do* have real baselines, then applied to those
who do not. ECR predicts PPG well for skill positions (R^2 ~0.81 RB, ~0.80 WR)
and less well for QB (~0.54), so the fit diagnostics are returned and surfaced
rather than buried.

Estimates only ever fill blanks -- a real baseline is never overwritten -- and
every estimated row is flagged through ``baseline_source`` so it can be told
apart from a measured one everywhere it appears.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ModelConfig
from .matching import clean_name
from .teams import normalize_team_series

#: Marker values for the ``baseline_source`` column.
SOURCE_GAME_LOG = "game_log"
SOURCE_ECR = "ecr_estimate"

#: Estimated StdDev is never allowed below this, so norm.sf always has a
#: usable scale even if a fit degenerates.
MIN_ESTIMATED_STD_DEV = 1.0


@dataclass(frozen=True)
class CurveFit:
    """A fitted per-position curve plus enough diagnostics to judge it."""

    position: str
    kind: str  # "ppg~log(ecr)" or "std~mean"
    slope: float
    intercept: float
    r_squared: float
    n: int

    def predict(self, x):
        return self.intercept + self.slope * np.asarray(x, dtype=float)


def _fit_line(x: pd.Series, y: pd.Series) -> tuple[float, float, float]:
    """Least-squares fit of ``y = slope*x + intercept``, with R^2."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    # R^2 is undefined when y has no variance; report 0.0 rather than NaN.
    denom = float(np.var(y))
    r2 = 0.0 if denom == 0 else float(np.corrcoef(x, y)[0, 1] ** 2)
    return float(slope), float(intercept), r2


# ---------------------------------------------------------------------------
# Rankings source
# ---------------------------------------------------------------------------


def load_ff_rankings_pool(config: ModelConfig) -> pd.DataFrame:
    """FantasyPros ECR for the configured pages, one row per player+position.

    Only *redraft* pages are used. Dynasty rankings price in multi-year value
    and would rank rookies far above their current-season production; mixing
    the two scales would corrupt the fit.
    """
    import nflreadpy as nfl

    raw = nfl.load_ff_rankings()
    df = raw.to_pandas() if hasattr(raw, "to_pandas") else pd.DataFrame(raw)

    df = df[df["page_type"].isin(config.ecr_pages)].copy()
    if df.empty:
        return pd.DataFrame(columns=["clean_name", "position", "team", "ecr", "ecr_sd"])

    df["clean_name"] = df["player"].map(clean_name)
    df["position"] = df["pos"].astype(str).str.upper()
    df["team"] = normalize_team_series(df["team"]) if "team" in df.columns else pd.NA
    df["ecr"] = pd.to_numeric(df["ecr"], errors="coerce")
    df["ecr_sd"] = pd.to_numeric(df.get("sd"), errors="coerce")
    df = df[df["ecr"] > 0].dropna(subset=["clean_name", "position", "ecr"])

    # A position-specific page is a better ranking than the pooled one, so
    # prefer it when a player appears on both.
    priority = {page: i for i, page in enumerate(config.ecr_pages)}
    df["_priority"] = df["page_type"].map(priority).fillna(len(priority))
    df = df.sort_values("_priority")

    return (
        df.drop_duplicates(subset=["clean_name", "position"])
        .loc[:, ["clean_name", "position", "team", "ecr", "ecr_sd"]]
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Curve fitting
# ---------------------------------------------------------------------------


def fit_ecr_curve(known: pd.DataFrame, config: ModelConfig) -> dict[str, CurveFit]:
    """Fit ``ppg ~ a + b*log(ecr)`` per position on players with both."""
    fits: dict[str, CurveFit] = {}
    usable = known.dropna(subset=["ppg", "ecr", "position"])
    usable = usable[usable["ecr"] > 0]

    for position, group in usable.groupby("position"):
        if position not in config.positions or len(group) < config.min_ecr_fit_players:
            continue  # too little support to extrapolate from -- leave blank
        slope, intercept, r2 = _fit_line(np.log(group["ecr"]), group["ppg"])
        fits[position] = CurveFit(position, "ppg~log(ecr)", slope, intercept, r2, len(group))
    return fits


def fit_std_curve(known: pd.DataFrame, config: ModelConfig) -> dict[str, CurveFit]:
    """Fit ``std_dev ~ a*mean + b`` per position.

    A constant coefficient of variation is too dispersed to reuse (RB spans
    0.63-1.22 across the interquartile range), but StdDev tracks the mean
    closely enough to fit.
    """
    fits: dict[str, CurveFit] = {}
    usable = known.dropna(subset=["mean", "std_dev", "position"])
    usable = usable[usable["std_dev"] > 0]

    for position, group in usable.groupby("position"):
        if position not in config.positions or len(group) < config.min_ecr_fit_players:
            continue
        slope, intercept, r2 = _fit_line(group["mean"], group["std_dev"])
        fits[position] = CurveFit(position, "std~mean", slope, intercept, r2, len(group))
    return fits


def fits_to_frame(
    ecr_fits: dict[str, CurveFit], std_fits: dict[str, CurveFit]
) -> pd.DataFrame:
    """Flatten fit diagnostics for the Model Inputs sheet."""
    rows = [
        {
            "position": f.position,
            "curve": f.kind,
            "slope": round(f.slope, 4),
            "intercept": round(f.intercept, 4),
            "r_squared": round(f.r_squared, 4),
            "n_players": f.n,
        }
        for f in list(ecr_fits.values()) + list(std_fits.values())
    ]
    if not rows:
        return pd.DataFrame(
            columns=["position", "curve", "slope", "intercept", "r_squared", "n_players"]
        )
    return pd.DataFrame(rows).sort_values(["curve", "position"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------


def estimate_baselines(
    pool: pd.DataFrame, rankings: pd.DataFrame, config: ModelConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill missing ``ppg``/``mean``/``std_dev`` from ECR where possible.

    ``pool`` must already carry ``position`` and (possibly null) baseline
    columns. Returns ``(pool_with_estimates, fit_diagnostics)``.

    Real baselines are never touched: estimates only fill nulls.
    """
    out = pool.copy()
    if "baseline_source" not in out.columns:
        out["baseline_source"] = np.where(out["ppg"].notna(), SOURCE_GAME_LOG, pd.NA)

    empty_fits = pd.DataFrame(
        columns=["position", "curve", "slope", "intercept", "r_squared", "n_players"]
    )
    if not config.estimate_missing_baselines or rankings.empty:
        return out, empty_fits

    if "clean_name" not in out.columns:
        out["clean_name"] = out["player_name"].map(clean_name)

    out = out.merge(
        rankings[["clean_name", "position", "ecr", "ecr_sd"]],
        on=["clean_name", "position"],
        how="left",
        validate="many_to_one",
    )

    ecr_fits = fit_ecr_curve(out, config)
    std_fits = fit_std_curve(out, config)
    if not ecr_fits:
        return out, empty_fits

    # Clamp predictions into the range actually observed for the position, so
    # a weak fit cannot emit a negative or implausible projection.
    observed = out.dropna(subset=["ppg"]).groupby("position")["ppg"].agg(["min", "max"])

    needs = out["ppg"].isna() & out["ecr"].notna() & out["position"].isin(ecr_fits)
    for position, fit in ecr_fits.items():
        rows = needs & (out["position"] == position)
        if not rows.any():
            continue

        ppg = fit.predict(np.log(out.loc[rows, "ecr"]))
        lo = 0.0
        hi = float(observed.loc[position, "max"]) if position in observed.index else np.inf
        ppg = np.clip(ppg, lo, hi)

        out.loc[rows, "ppg"] = ppg
        out.loc[rows, "mean"] = ppg

        std_fit = std_fits.get(position)
        if std_fit is not None:
            std = np.maximum(std_fit.predict(ppg), MIN_ESTIMATED_STD_DEV)
            out.loc[rows, "std_dev"] = std

        out.loc[rows, "baseline_source"] = SOURCE_ECR

    return out, fits_to_frame(ecr_fits, std_fits)
