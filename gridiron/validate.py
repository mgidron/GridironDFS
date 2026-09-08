"""Input validation.

Nothing here mutates the model. It produces a frame of everything that
looked wrong, so problems surface on a sheet instead of silently becoming
a NaN in the middle of the projection table.
"""

from __future__ import annotations

import pandas as pd

from .config import ModelConfig
from .teams import CANONICAL_TEAMS


def _issues(df: pd.DataFrame, mask: pd.Series, severity: str, issue: str, detail: str) -> list[dict]:
    rows = []
    for _, row in df[mask].iterrows():
        rows.append(
            {
                "severity": severity,
                "issue": issue,
                "player": row.get("player_name"),
                "position": row.get("position"),
                "team": row.get("team"),
                "opponent": row.get("opponent"),
                "detail": detail,
            }
        )
    return rows


def validate_inputs(
    df: pd.DataFrame, config: ModelConfig, odds_comparison: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Return one row per data problem found in the assembled player frame."""
    rows: list[dict] = []

    rows += _issues(
        df, df["gsis_id"].isna(), "error", "unmatched_player",
        "DraftKings name did not resolve to an nflverse player; add it to data/name_overrides.csv",
    )
    rows += _issues(
        df, df["gsis_id"].notna() & df["ppg"].isna(), "error", "missing_baseline",
        "No games in the statistical window and no ECR to estimate from; "
        "projection not calculated",
    )
    if "baseline_source" in df.columns:
        rows += _issues(
            df, df["baseline_source"].eq("ecr_estimate"), "info", "estimated_baseline",
            "No game log; PPG/Mean/StdDev estimated from expert consensus rank",
        )
    rows += _issues(
        df, df["salary"].isna() | (df["salary"] <= 0), "error", "missing_salary",
        "Salary missing or non-positive; value and thresholds excluded",
    )
    rows += _issues(
        df, df["opponent"].isna(), "error", "missing_opponent",
        "Could not parse an opponent from the DraftKings Game Info column",
    )
    rows += _issues(
        df, df["dvp_multiplier"].isna(), "warning", "missing_dvp",
        "No defense-vs-position data for this opponent/position",
    )
    rows += _issues(
        df, df["tm_total"].isna(), "warning", "missing_vegas",
        "No Vegas total/spread for this team's game",
    )
    rows += _issues(
        df, df["avg_tm_total"].isna(), "warning", "missing_avg_team_total",
        "No historical average implied total for this team",
    )
    rows += _issues(
        df,
        df["mean"].notna() & (df["std_dev"].isna() | (df["std_dev"] <= 0)),
        "warning", "invalid_std_dev",
        "StdDev missing or <= 0; probabilities reported as NaN",
    )
    if "low_sample" in df.columns:
        rows += _issues(
            df, df["low_sample"].fillna(False), "warning", "low_sample",
            f"Fewer than min_games={config.min_games} games in the window; Mean/StdDev blanked",
        )

    # Unknown team abbreviations anywhere in the pool.
    for col in ("team", "opponent"):
        bad = df[col].notna() & ~df[col].isin(CANONICAL_TEAMS)
        rows += _issues(
            df, bad, "error", "unknown_team",
            f"'{col}' is not a canonical nflverse abbreviation; add it to TEAM_ALIASES",
        )

    # Odds-API disagreement: the tell for a flipped spread sign convention.
    if odds_comparison is not None and not odds_comparison.empty:
        flagged = odds_comparison[odds_comparison["exceeds_tolerance"].fillna(False)]
        for _, row in flagged.iterrows():
            rows.append(
                {
                    "severity": "warning",
                    "issue": "odds_line_disagreement",
                    "player": None,
                    "position": None,
                    "team": row.get("game_id"),
                    "opponent": None,
                    "detail": (
                        f"odds-api spread {row['odds_spread_line']} vs nflverse "
                        f"{row['spread_line']} (delta {row['spread_delta']:.1f} > "
                        f"tolerance {config.odds_spread_tolerance}); check sign convention"
                    ),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=["severity", "issue", "player", "position", "team", "opponent", "detail"]
        )

    out = pd.DataFrame(rows)
    severity_order = {"error": 0, "warning": 1, "info": 2}
    return (
        out.assign(_o=out["severity"].map(severity_order))
        .sort_values(["_o", "issue", "player"], na_position="last")
        .drop(columns="_o")
        .reset_index(drop=True)
    )


def summarize(validation: pd.DataFrame) -> pd.Series:
    """Counts by issue type, for a one-line console summary."""
    if validation.empty:
        return pd.Series(dtype=int)
    return validation.groupby("issue").size().sort_values(ascending=False)
