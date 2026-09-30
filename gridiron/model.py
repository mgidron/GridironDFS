"""The projection engine.

Deliberately free of any I/O: every function here takes numbers or frames
and returns numbers or frames, which is what makes the reference case in
``tests/test_model.py`` a pure unit test.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import ModelConfig

#: Salary multiples the model reports thresholds and probabilities for.
VALUE_MULTIPLES = (2, 3, 4)

#: Column order of the final projection table, mirroring the reference sheet.
DISPLAY_COLUMNS = {
    "position": "Pos",
    "player_name": "Name",
    "status": "Status",
    "injury": "Injury",
    "ppg": "PPG",
    "salary": "Salary",
    "threshold_2x": "2x",
    "threshold_3x": "3x",
    "threshold_4x": "4x",
    "team": "Team",
    "opponent": "Opponent",
    "dvp_multiplier": "DVP",
    "tm_total": "TmTot",
    "avg_tm_total": "AvgTmTot",
    "vegas_multiplier": "DIFF",
    "projected_points": "Projected Points",
    "projected_value": "Projected Value",
    "prob_2x": "%2x",
    "prob_3x": "%3x",
    "prob_4x": "%4x",
    "mean": "Mean",
    "std_dev": "StdDev",
    "baseline_source": "Baseline",
}

#: How ``baseline_source`` reads in the exported table.
BASELINE_LABELS = {"game_log": "game log", "ecr_estimate": "ECR est"}


def salary_per_1000(salary):
    """DraftKings salary expressed in thousands, the unit value is quoted in."""
    return np.asarray(salary, dtype=float) / 1000.0


def calculate_thresholds(salary):
    """Fantasy points needed to hit each salary multiple.

    ``$7,300`` -> ``{2: 14.60, 3: 21.90, 4: 29.20}``.
    """
    per_1000 = salary_per_1000(salary)
    return {m: per_1000 * m for m in VALUE_MULTIPLES}


def calculate_vegas_multiplier(tm_total, avg_tm_total):
    """``DIFF`` -- this week's implied total against the team's own average."""
    tm = np.asarray(tm_total, dtype=float)
    avg = np.asarray(avg_tm_total, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(avg > 0, tm / avg, np.nan)


def calculate_projected_points(ppg, dvp, diff, config: ModelConfig):
    """Adjust a baseline PPG by the matchup and game-environment multipliers.

    ``multiplicative`` (default) reproduces the reference spreadsheet exactly:
    ``PPG * DVP * DIFF``. ``additive`` implements the weighted form written in
    the requirements PDF, ``PPG * (1 + w_m*(DVP-1) + w_v*(DIFF-1))``, which
    differs whenever both multipliers are far from 1.0.
    """
    ppg = np.asarray(ppg, dtype=float)
    dvp = np.asarray(dvp, dtype=float)
    diff = np.asarray(diff, dtype=float)

    if config.projection_mode == "multiplicative":
        return ppg * dvp * diff
    return ppg * (
        1.0 + config.matchup_weight * (dvp - 1.0) + config.vegas_weight * (diff - 1.0)
    )


def calculate_projected_value(projected_points, salary):
    """Projected points per $1,000 of salary."""
    per_1000 = salary_per_1000(salary)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(per_1000 > 0, np.asarray(projected_points, dtype=float) / per_1000, np.nan)


def calculate_probabilities(threshold, mean, std_dev):
    """P(score >= threshold) under a normal fit to the player's game log.

    Uses the player's historical ``mean`` as the location -- not the
    projection -- exactly as the reference model does. Returns NaN wherever
    the distribution is undefined rather than calling ``norm.sf`` on a
    degenerate scale.
    """
    threshold = np.asarray(threshold, dtype=float)
    mean = np.asarray(mean, dtype=float)
    std_dev = np.asarray(std_dev, dtype=float)

    valid = np.isfinite(threshold) & np.isfinite(mean) & np.isfinite(std_dev) & (std_dev > 0)
    out = np.full(np.broadcast(threshold, mean, std_dev).shape, np.nan, dtype=float)
    if valid.any():
        out[valid] = norm.sf(threshold[valid], loc=mean[valid], scale=std_dev[valid])
    return out


# ---------------------------------------------------------------------------
# Frame-level orchestration
# ---------------------------------------------------------------------------


def apply_model(df: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    """Run the whole calculation chain over an assembled player frame."""
    out = df.copy()

    thresholds = calculate_thresholds(out["salary"])
    for multiple, values in thresholds.items():
        out[f"threshold_{multiple}x"] = values

    out["vegas_multiplier"] = calculate_vegas_multiplier(out["tm_total"], out["avg_tm_total"])
    out["projected_points"] = calculate_projected_points(
        out["ppg"], out["dvp_multiplier"], out["vegas_multiplier"], config
    )
    out["projected_value"] = calculate_projected_value(out["projected_points"], out["salary"])

    for multiple in VALUE_MULTIPLES:
        out[f"prob_{multiple}x"] = calculate_probabilities(
            out[f"threshold_{multiple}x"], out["mean"], out["std_dev"]
        )
    return out


def filter_pool(df: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    """Apply position and injury filters to the assembled pool."""
    out = df[df["position"].isin(config.positions)].copy()

    status = out["status"].fillna("").astype(str).str.strip().str.upper()
    if config.exclude_out:
        out = out[~status.isin({"OUT", "O"})]
        status = status.loc[out.index]
    if config.exclude_ir:
        out = out[~status.isin({"IR", "INJURED RESERVE", "PUP", "NFI"})]
        status = status.loc[out.index]
    if not config.include_questionable:
        out = out[~status.isin({"QUESTIONABLE", "Q", "DOUBTFUL", "D"})]
    return out


def sort_projections(df: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    """Rank by the configured key, with an optional secondary tiebreaker."""
    keys = [config.sort_by]
    if config.sort_secondary and config.sort_secondary != config.sort_by:
        keys.append(config.sort_secondary)
    return df.sort_values(keys, ascending=False, na_position="last").reset_index(drop=True)


def to_display_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Select and rename columns into the reference sheet's layout."""
    present = {k: v for k, v in DISPLAY_COLUMNS.items() if k in df.columns}
    out = df[list(present)].rename(columns=present)
    if "Baseline" in out.columns:
        out["Baseline"] = out["Baseline"].map(BASELINE_LABELS).fillna(out["Baseline"])
    return out


def uses_current_season_points(window, config) -> bool:
    """True when current-season fantasy points come from the FantasyPros file.

    Works with any config carrying ``season`` and ``current_season_points_path``
    (``ModelConfig`` or ``SnapConfig``).
    """
    return (
        getattr(config, "current_season_points_path", None) is not None
        and config.season in window.seasons
    )


def nflverse_weekly_seasons(window, config) -> list[int]:
    """Seasons whose weekly fantasy points should still be read from nflverse."""
    skip_current = uses_current_season_points(window, config)
    return [
        season
        for season in sorted(set(window.seasons))
        if not (skip_current and season == config.season)
    ]


def load_current_season_points(
    config: ModelConfig,
    schedule: pd.DataFrame,
    player_ids: pd.DataFrame,
    nflverse_players: pd.DataFrame,
) -> pd.DataFrame:
    """Current-season game log from the FantasyPros CSV, shaped like nflverse weekly.

    Names resolve to ``player_id`` through the same matcher as the DraftKings
    pool, and each game's opponent comes from the schedule, so the rows feed
    baselines and DvP exactly like nflverse rows do.
    """
    from . import matching, sources

    path = config.current_season_points_path
    fp = sources.load_fantasypros_weekly(path, config.season)
    fp = fp[fp["position"].isin(config.positions)]
    fp = matching.resolve_players(
        fp, player_ids, nflverse_players, overrides_path=config.name_overrides_path
    )

    games = schedule[["season", "week", "home_team", "away_team"]]
    opponents = pd.concat(
        [
            games.rename(columns={"home_team": "team", "away_team": "opponent_team"}),
            games.rename(columns={"away_team": "team", "home_team": "opponent_team"}),
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["season", "week", "team"])
    fp = fp.merge(opponents, on=["season", "week", "team"], how="left", validate="many_to_one")

    players = fp.drop_duplicates(subset=["player_name", "team"])
    unmatched = players[players["gsis_id"].isna()]
    weeks = sorted(int(week) for week in fp["week"].unique())
    print(
        f"      {path.name}: {len(fp)} game(s) for weeks {weeks}, matched "
        f"{len(players) - len(unmatched)}/{len(players)} players"
    )
    if len(unmatched):
        names = ", ".join(unmatched["player_name"].head(10))
        print(f"      unmatched FantasyPros players (excluded): {names}")
    no_opponent = int(fp["opponent_team"].isna().sum())
    if no_opponent:
        print(f"      {no_opponent} FantasyPros game(s) have no schedule opponent (skipped by DvP)")

    fp = fp.rename(columns={"gsis_id": "player_id"}).dropna(subset=["player_id"])
    keep = [
        "player_id", "player_name", "position", "team", "opponent_team",
        "season", "week", "season_type", "dk_points", "points_source",
    ]
    return fp[keep].reset_index(drop=True)


def run_pipeline(config: ModelConfig) -> dict[str, object]:
    """Load every input, build features, project, validate, and rank.

    Returns a dict with ``projections`` (internal columns), ``display``
    (reference-sheet layout), ``validation``, ``inputs``, plus the
    intermediate frames for the Raw Data sheet.
    """
    from . import features, matching, rankings, sources, validate

    window = features.resolve_stat_window(config)
    schedule_seasons = sorted(set(window.seasons) | {config.season})
    use_points_csv = uses_current_season_points(window, config)
    nflverse_seasons = nflverse_weekly_seasons(window, config)

    print(f"[1/7] Statistical window: {window.label}")

    print(f"[2/7] Loading DraftKings salaries from {config.dk_salaries_path.name}")
    pool = sources.load_dk_salaries(config.dk_salaries_path)
    print(f"      {len(pool)} players, {pool['team'].nunique()} teams")

    print(f"[3/7] Loading nflverse weekly stats for {nflverse_seasons}")
    weekly = sources.load_weekly_stats(nflverse_seasons) if nflverse_seasons else pd.DataFrame()
    schedule = sources.load_schedule(schedule_seasons)
    injuries = sources.load_injury_report(config.season, config.week)

    print("[4/7] Resolving DraftKings names to nflverse player IDs")
    player_ids = sources.load_player_ids()
    nflverse_players = sources.load_nflverse_players()
    pool = matching.resolve_players(
        pool,
        player_ids,
        nflverse_players,
        overrides_path=config.name_overrides_path,
    )
    rate = matching.match_rate(pool)
    print(f"      matched {rate:.1%} ({int(pool['gsis_id'].notna().sum())}/{len(pool)})")

    if use_points_csv:
        current = load_current_season_points(config, schedule, player_ids, nflverse_players)
        weekly = pd.concat([weekly, current], ignore_index=True)

    print("[5/7] Building features")
    slate_schedule = schedule[
        (schedule["season"] == config.season) & (schedule["week"] == config.week)
    ].copy()
    slate_schedule["line_source"] = "nflverse"
    odds_comparison = pd.DataFrame()

    if config.use_odds_api:
        odds = sources.load_odds_api(config)
        if odds is not None and not odds.empty:
            slate_schedule, odds_comparison = features.apply_odds_override(
                slate_schedule, odds, config
            )
            sources_used = slate_schedule["line_source"].value_counts().to_dict()
            print(f"      line sources: {sources_used}")

    baselines = features.build_baselines(weekly, window, config)
    dvp = features.build_dvp(weekly, window, config)
    vegas = features.build_vegas_totals(slate_schedule, config)
    avg_totals = features.build_avg_team_totals(schedule, window)

    print("[6/7] Merging and projecting")
    merged = (
        pool.merge(baselines, on="gsis_id", how="left", validate="many_to_one")
        .merge(
            dvp[["opponent", "position", "dvp_points_allowed", "dvp_league_average", "dvp_multiplier"]],
            on=["opponent", "position"],
            how="left",
            validate="many_to_one",
        )
        .merge(
            vegas[["team", "over_under", "spread", "tm_total"]],
            on="team",
            how="left",
            validate="many_to_one",
        )
        .merge(avg_totals[["team", "avg_tm_total"]], on="team", how="left", validate="many_to_one")
        .merge(
            injuries[["gsis_id", "status", "injury"]] if not injuries.empty
            else pd.DataFrame(columns=["gsis_id", "status", "injury"]),
            on="gsis_id",
            how="left",
            validate="many_to_one",
        )
    )
    for col in ("status", "injury"):
        if col not in merged.columns:
            merged[col] = pd.NA
    # Prefer the nflverse report, but fall back to DraftKings' own designation
    # -- for a future season it is usually the only one that exists.
    if "dk_status" in merged.columns:
        merged["status"] = merged["status"].fillna(merged["dk_status"])

    # Fill baselines for players with no game log (rookies, mostly) from
    # expert consensus rank. Runs after the merge because it needs each
    # player's slate position, and only ever fills nulls.
    ecr_fits = pd.DataFrame()
    if config.estimate_missing_baselines:
        n_before = int(merged["ppg"].notna().sum())
        merged, ecr_fits = rankings.estimate_baselines(
            merged, rankings.load_ff_rankings_pool(config), config
        )
        n_estimated = int(merged["ppg"].notna().sum()) - n_before
        print(f"      estimated {n_estimated} baseline(s) from ECR")
    elif "baseline_source" not in merged.columns:
        merged["baseline_source"] = np.where(merged["ppg"].notna(), "game_log", pd.NA)

    projected = apply_model(merged, config)

    print("[7/7] Validating and ranking")
    # Validate only positions the model actually projects, so the report stays
    # actionable -- team DSTs have no gsis_id by construction and would
    # otherwise fill the sheet with 32 errors nobody can act on.
    in_scope = projected[projected["position"].isin(config.positions)]
    validation = validate.validate_inputs(in_scope, config, odds_comparison)
    ranked = sort_projections(filter_pool(projected, config), config)

    n_full = int(ranked["projected_points"].notna().sum())
    print(f"      {n_full}/{len(ranked)} players fully projected")
    if not ecr_fits.empty:
        weak = ecr_fits[(ecr_fits["curve"] == "ppg~log(ecr)") & (ecr_fits["r_squared"] < 0.6)]
        for _, row in weak.iterrows():
            print(f"      note: {row['position']} ECR fit is weak (R^2={row['r_squared']:.2f})")
    if len(validation):
        print(f"      {len(validation)} validation issue(s) -- see the validation frame")

    return {
        "projections": ranked,
        "display": to_display_frame(ranked),
        "validation": validation,
        "inputs": pd.DataFrame(config.as_records()),
        "ecr_fits": ecr_fits,
        "window": window,
        "raw": {
            "pool": pool,
            "baselines": baselines,
            "ecr_fits": ecr_fits,
            "dvp": dvp,
            "vegas": vegas,
            "avg_team_totals": avg_totals,
            "slate_schedule": slate_schedule,
            "odds_comparison": odds_comparison,
        },
    }
