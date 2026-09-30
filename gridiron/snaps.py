"""Snap-based projection model.

A second, independent projection engine alongside :mod:`gridiron.model`. Where
that one adjusts a scoring average for matchup and game environment, this one
builds the projection up from usage and pace::

    Projected Points = Projected Snaps x Snap % x FP/Snap x Opponent Weight

Specified by ``NFL_DFS_Python_Projection_Snap_Based_Model_Requirements.pdf``;
section numbers in the docstrings below refer to it.

Team abbreviations, DraftKings scoring, DK-name resolution and the statistical
window policy are reused from the rest of the package. The nflverse loaders for
snap counts and team stats live here rather than in :mod:`gridiron.sources`
because they are read by this model alone.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT
from .features import StatWindow, _implied_totals, resolve_stat_window
from .matching import _unique_lookup, clean_name, normalize_position
from .scoring import dk_points
from .teams import CANONICAL_TEAMS, normalize_team_series

SORT_KEYS: dict[str, tuple[str, bool]] = {
    "proj_points": ("proj_points", False),
    "proj_value": ("proj_value", False),
    "salary": ("salary", True),
    "snap_pct": ("snap_pct", False),
    "proj_snaps": ("proj_snaps", False),
}

#: Final projection columns, in the order of section 19.
DISPLAY_COLUMNS: dict[str, str] = {
    "player_name": "Name",
    "team": "Team",
    "position": "Position",
    "week": "Week",
    "opponent": "Opponent",
    "salary": "Salary",
    "snap_pct": "Snap %",
    "team_snaps": "Team Snaps",
    "opp_snaps": "Opponent Snaps",
    "proj_snaps": "Proj Snap",
    "fp_per_snap": "FPs/Snap",
    "proj_points": "Proj Pts",
    "proj_value": "Proj Value",
    "spread": "Spread",
    "over_under": "O/U",
    "implied_team_total": "Implied Team Total",
    "opp_weight": "Opp Weight",
}


@dataclass(frozen=True)
class SnapConfig:
    """Every tunable for one run of the snap model.

    ``season``, ``week`` and ``min_current_weeks`` are named to match what
    :func:`gridiron.features.resolve_stat_window` reads, so this object can be
    handed to it directly and inherit the same window policy as the Vegas
    model without duplicating it.
    """

    season: int = 2026
    week: int = 1

    dk_salaries_path: Path = PROJECT_ROOT / "DKSalaries.csv"
    name_overrides_path: Path = PROJECT_ROOT / "data" / "name_overrides.csv"
    output_path: Path = PROJECT_ROOT / "output" / "NFL Projections Live.xlsx"

    #: Section 10 asks for current-season data only, but week 1 has no
    #: completed current-season games at all. Until the season has this many
    #: weeks in the books the whole model resolves off the prior season.
    min_current_weeks: int = 4
    #: Offensive snaps a player needs in the window before FP/Snap is quoted.
    #: Below it the rate is left blank rather than computed off a cameo.
    min_snaps: int = 50
    #: When set, the early-season window uses only the last N regular-season
    #: weeks of the prior season, plus the current season's completed weeks.
    #: ``None`` keeps the whole prior season.
    prior_season_weeks: int | None = None
    #: FantasyPros weekly points CSV for the current season. When set, current-
    #: season fantasy points come from this file; snaps and team stats stay nflverse.
    current_season_points_path: Path | None = None

    positions: tuple[str, ...] = ("QB", "RB", "WR", "TE")
    season_types: tuple[str, ...] = ("REG",)

    sort_by: str = "proj_points"

    def __post_init__(self) -> None:
        if self.week < 1:
            raise ValueError(f"week must be >= 1, got {self.week}")
        if self.min_snaps < 1:
            raise ValueError(f"min_snaps must be >= 1, got {self.min_snaps}")
        if self.sort_by not in SORT_KEYS:
            raise ValueError(
                f"sort_by must be one of {sorted(SORT_KEYS)}, got {self.sort_by!r}"
            )

    def with_(self, **changes) -> "SnapConfig":
        return replace(self, **changes)

    def as_records(self) -> list[dict[str, object]]:
        """Flatten to rows for the workbook's "Model Inputs" sheet."""
        rows: list[dict[str, object]] = []
        for name in self.__dataclass_fields__:  # noqa: SLF001 - dataclass API
            value = getattr(self, name)
            if isinstance(value, tuple):
                value = ", ".join(str(v) for v in value)
            rows.append({"Parameter": name, "Value": str(value)})
        return rows


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


def _to_pandas(frame) -> pd.DataFrame:
    return frame.to_pandas() if hasattr(frame, "to_pandas") else pd.DataFrame(frame)


def load_snap_counts(seasons: list[int]) -> pd.DataFrame:
    """PFR snap counts, keyed on ``pfr_player_id`` rather than ``gsis_id``."""
    import nflreadpy as nfl

    df = _to_pandas(nfl.load_snap_counts(seasons))
    for col in ("team", "opponent"):
        if col in df.columns:
            df[col] = normalize_team_series(df[col])
    return df


def load_team_stats(seasons: list[int]) -> pd.DataFrame:
    """Team box scores, one row per team per game."""
    import nflreadpy as nfl

    df = _to_pandas(nfl.load_team_stats(seasons, summary_level="week"))
    for col in ("team", "opponent_team"):
        if col in df.columns:
            df[col] = normalize_team_series(df[col])
    return df


# ---------------------------------------------------------------------------
# Player identity: gsis_id -> pfr_player_id
# ---------------------------------------------------------------------------


def resolve_pfr_ids(
    pool: pd.DataFrame, player_ids: pd.DataFrame, snaps: pd.DataFrame
) -> pd.DataFrame:
    """Attach ``pfr_id`` to a pool that already carries ``gsis_id``.

    Snap counts are the only nflverse table in this model keyed on Pro
    Football Reference ids, so this hop is what connects a DraftKings player
    to their snap share. Failing it silently would blank a player's usage
    while leaving every other input intact, so the fallback path and the
    resulting match rate are both reported.
    """
    out = pool.copy()

    ids = player_ids.dropna(subset=["gsis_id", "pfr_id"])
    out = out.merge(
        _unique_lookup(ids, ["gsis_id"], "pfr_id"),
        on="gsis_id",
        how="left",
        validate="many_to_one",
    )
    out["pfr_source"] = np.where(out["pfr_id"].notna(), "ff_playerids", pd.NA)

    # Rookies and mid-season signings that ffverse has not crosswalked yet can
    # still be pinned by name against the snap table itself.
    pending = out["pfr_id"].isna()
    if pending.any():
        by_name = snaps.copy()
        by_name["clean_name"] = by_name["player"].map(clean_name)
        by_name["match_position"] = by_name["position"].map(normalize_position)
        by_name = by_name.rename(columns={"pfr_player_id": "pfr_id"})

        for keys, label in (
            (["clean_name", "match_position", "team"], "snap_counts:name+pos+team"),
            (["clean_name", "match_position"], "snap_counts:name+pos"),
            (["clean_name"], "snap_counts:name"),
        ):
            pending = out["pfr_id"].isna()
            if not pending.any():
                break
            lookup = _unique_lookup(by_name, keys, "pfr_id")
            found = out.loc[pending, keys].merge(
                lookup, on=keys, how="left", validate="many_to_one"
            )["pfr_id"].to_numpy()
            idx = out.index[pending]
            out.loc[idx, "pfr_id"] = found
            newly = out.loc[idx, "pfr_id"].notna()
            out.loc[idx[newly], "pfr_source"] = label

    return out


def pfr_match_rate(pool: pd.DataFrame) -> float:
    """Share of players carrying a ``gsis_id`` that also resolved a ``pfr_id``."""
    matched = pool[pool["gsis_id"].notna()]
    if matched.empty:
        return 0.0
    return float(matched["pfr_id"].notna().mean())


# ---------------------------------------------------------------------------
# Section 8: snap percentage
# ---------------------------------------------------------------------------


def build_snap_rates(
    snaps: pd.DataFrame, window: StatWindow, config: SnapConfig
) -> pd.DataFrame:
    """Average offensive snap share per player over the window.

    Offensive snaps only -- ``defense_pct`` and ``st_pct`` are never read, so
    a returner or a two-way player is not credited with usage the offensive
    projection would then multiply by an offensive scoring rate.
    """
    df = window.filter(snaps)
    if config.season_types:
        df = df[df["game_type"].isin(config.season_types)]
    df = df.dropna(subset=["pfr_player_id"])

    grouped = df.groupby("pfr_player_id", dropna=True)
    out = pd.DataFrame(
        {
            "snap_pct": grouped["offense_pct"].mean(),
            "offense_snaps": grouped["offense_snaps"].sum(),
            "snap_games": grouped.size(),
        }
    ).reset_index()
    return out.rename(columns={"pfr_player_id": "pfr_id"})


# ---------------------------------------------------------------------------
# Section 9: fantasy points per snap
# ---------------------------------------------------------------------------


def build_fantasy_totals(
    weekly: pd.DataFrame, window: StatWindow, config: SnapConfig
) -> pd.DataFrame:
    """Total DraftKings points per player over the window.

    ``dk_points`` is DraftKings Classic rather than nflverse's plain-PPR
    ``fantasy_points_ppr``, so the 300-passing and 100-rushing/receiving-yard
    bonuses are included.
    """
    df = window.filter(weekly)
    if config.season_types:
        df = df[df["season_type"].isin(config.season_types)]

    if "dk_points" not in df.columns:
        df = df.assign(dk_points=dk_points(df))

    grouped = df.groupby("player_id", dropna=True)["dk_points"]
    out = pd.DataFrame(
        {"fantasy_points": grouped.sum(), "fantasy_games": grouped.size()}
    ).reset_index()
    return out.rename(columns={"player_id": "gsis_id"})


def calculate_fp_per_snap(df: pd.DataFrame, config: SnapConfig) -> pd.DataFrame:
    """Fantasy points per offensive snap, and per 100 snaps (section 9).

    Total points over total snaps, not the mean of per-game ratios: pooling
    the totals weights each game by how much the player actually played, so a
    three-snap cameo that happened to end in a touchdown cannot dominate the
    rate.
    """
    out = df.copy()
    snaps = pd.to_numeric(out["offense_snaps"], errors="coerce")
    points = pd.to_numeric(out["fantasy_points"], errors="coerce")

    usable = snaps >= config.min_snaps
    out["fp_per_snap"] = np.where(usable, points / snaps.where(snaps > 0), np.nan)
    out["fp_per_100_snaps"] = out["fp_per_snap"] * 100.0
    out["low_snap_sample"] = snaps.isna() | ~usable
    return out


# ---------------------------------------------------------------------------
# Sections 11-13: team pace
# ---------------------------------------------------------------------------


def build_team_game_snaps(
    snaps: pd.DataFrame, window: StatWindow, config: SnapConfig
) -> pd.DataFrame:
    """Offensive snaps run by each team in each game.

    The largest ``offense_snaps`` figure among a team's players in one game is
    that team's offensive snap total, because Pro Football Reference counts
    offensive linemen -- who rarely leave the field. Verified against
    ``offense_snaps / offense_pct``, which agrees exactly on 541 of 544
    team-games in 2025 and by under two snaps on the rest.
    """
    df = window.filter(snaps)
    if config.season_types:
        df = df[df["game_type"].isin(config.season_types)]

    return (
        df.groupby(["game_id", "team"], dropna=True)["offense_snaps"]
        .max()
        .reset_index()
        .rename(columns={"offense_snaps": "team_game_snaps"})
    )


def build_team_pace(team_game_snaps: pd.DataFrame) -> pd.DataFrame:
    """Average offensive plays per game for each team (sections 11-12)."""
    return (
        team_game_snaps.groupby("team")["team_game_snaps"]
        .agg(team_snaps="mean", pace_games="size")
        .reset_index()
    )


def calculate_projected_snaps(team_snaps: pd.Series, opp_snaps: pd.Series) -> pd.Series:
    """Section 13: the midpoint of the two teams' paces."""
    return (team_snaps + opp_snaps) / 2.0


# ---------------------------------------------------------------------------
# Section 16: opponent weight
# ---------------------------------------------------------------------------


def build_opponent_weight(
    team_stats: pd.DataFrame,
    team_game_snaps: pd.DataFrame,
    window: StatWindow,
    config: SnapConfig,
) -> pd.DataFrame:
    """Defensive yards per play allowed, indexed to the league average.

    Above 1.00 means the defense gives up more yardage per play than average,
    i.e. a favourable matchup for the offense facing it.

    Yards are net of sacks (nflverse reports ``sack_yards_lost`` as a negative
    number) and the denominator is the same snap count that drives pace, so
    "play" means one thing throughout the model.
    """
    df = window.filter(team_stats)
    if config.season_types:
        df = df[df["season_type"].isin(config.season_types)]

    df = df.assign(
        offense_yards=pd.to_numeric(df["passing_yards"], errors="coerce")
        + pd.to_numeric(df["sack_yards_lost"], errors="coerce")
        + pd.to_numeric(df["rushing_yards"], errors="coerce")
    )

    merged = df.merge(
        team_game_snaps, on=["game_id", "team"], how="left", validate="one_to_one"
    )

    allowed = (
        merged.groupby("opponent_team", dropna=True)
        .agg(
            yards_allowed=("offense_yards", "sum"),
            plays_allowed=("team_game_snaps", "sum"),
            defense_games=("game_id", "size"),
        )
        .reset_index()
        .rename(columns={"opponent_team": "opponent"})
    )
    allowed["opp_yards_per_play"] = allowed["yards_allowed"] / allowed["plays_allowed"]

    league_average = allowed["opp_yards_per_play"].mean()
    allowed["league_yards_per_play"] = league_average
    allowed["opp_weight"] = allowed["opp_yards_per_play"] / league_average
    return allowed


# ---------------------------------------------------------------------------
# Sections 14-15: Vegas
# ---------------------------------------------------------------------------


def build_vegas(schedule: pd.DataFrame, config: SnapConfig) -> pd.DataFrame:
    """Spread and Over/Under for the slate, in the spec's sign convention.

    nflverse ``spread_line`` is positive when the *home* team is favoured;
    section 14 wants the line from the player's own team's perspective with a
    favourite shown as a negative number. :func:`_implied_totals` pivots to
    one row per team and re-signs to "positive = this team favoured", so the
    remaining step is a negation.
    """
    slate = schedule[
        (schedule["season"] == config.season) & (schedule["week"] == config.week)
    ]
    if slate.empty:
        raise ValueError(
            f"No games found in the nflverse schedule for {config.season} "
            f"week {config.week}."
        )

    totals = _implied_totals(slate)
    out = pd.DataFrame(
        {
            "team": totals["team"],
            "opponent": totals["opponent"],
            "over_under": totals["over_under"],
            # Favourite negative, per section 14.
            "spread": -totals["spread"],
            "game_id": totals["game_id"],
        }
    )
    out["implied_team_total"] = calculate_implied_team_total(
        out["over_under"], out["spread"]
    )

    # The two sides of a game must still reconstruct the posted total.
    check = out.groupby("game_id").agg(
        summed=("implied_team_total", "sum"), line=("over_under", "first")
    )
    drift = (check["summed"] - check["line"]).abs()
    if (drift > 1e-6).any():
        raise AssertionError(
            "Implied team totals do not sum to the game total for: "
            f"{drift[drift > 1e-6].index.tolist()}"
        )
    return out.reset_index(drop=True)


def calculate_implied_team_total(
    over_under: pd.Series, spread: pd.Series
) -> pd.Series:
    """Section 15, with ``spread`` already oriented favourite-negative.

    A 3.5-point favourite in a 45-point game: ``45/2 - (-3.5)/2 = 24.25``.
    """
    return (over_under / 2.0) - (spread / 2.0)


# ---------------------------------------------------------------------------
# Sections 17-18: the projection
# ---------------------------------------------------------------------------


def calculate_projections(df: pd.DataFrame) -> pd.DataFrame:
    """Projected points and value.

    Every factor stays NaN when its input is missing, so a player the model
    could not resolve reports a blank projection rather than a confident zero
    (section 22).
    """
    out = df.copy()
    out["proj_snaps"] = calculate_projected_snaps(out["team_snaps"], out["opp_snaps"])
    out["proj_points"] = (
        out["proj_snaps"] * out["snap_pct"] * out["fp_per_snap"] * out["opp_weight"]
    )

    salary = pd.to_numeric(out["salary"], errors="coerce")
    out["proj_value"] = out["proj_points"] / (salary.where(salary > 0) / 1000.0)
    return out


def sort_projections(df: pd.DataFrame, key: str = "proj_points") -> pd.DataFrame:
    """Section 21. Blank projections always sort to the bottom."""
    if key not in SORT_KEYS:
        raise ValueError(f"key must be one of {sorted(SORT_KEYS)}, got {key!r}")
    column, ascending = SORT_KEYS[key]
    return df.sort_values(column, ascending=ascending, na_position="last").reset_index(
        drop=True
    )


# ---------------------------------------------------------------------------
# Section 22: validation
# ---------------------------------------------------------------------------

_ISSUE_FIELDS = ("severity", "issue", "player", "position", "team", "opponent", "detail")


def _issues(
    df: pd.DataFrame, mask: pd.Series, severity: str, issue: str, detail: str
) -> list[dict]:
    return [
        {
            "severity": severity,
            "issue": issue,
            "player": row.get("player_name"),
            "position": row.get("position"),
            "team": row.get("team"),
            "opponent": row.get("opponent"),
            "detail": detail,
        }
        for _, row in df[mask.fillna(False)].iterrows()
    ]


def validate_snap_inputs(df: pd.DataFrame, config: SnapConfig) -> pd.DataFrame:
    """One row per data problem. Nothing here mutates the projection."""
    rows: list[dict] = []

    rows += _issues(
        df, df["team"].isna(), "error", "missing_team",
        "DraftKings row carries no team abbreviation",
    )
    rows += _issues(
        df, df["position"].isna(), "error", "missing_position",
        "DraftKings row carries no position",
    )
    rows += _issues(
        df, df["salary"].isna() | (df["salary"] <= 0), "error", "missing_salary",
        "Salary missing or non-positive; projected value cannot be calculated",
    )
    rows += _issues(
        df, df["opponent"].isna(), "error", "missing_opponent",
        "Could not parse an opponent from the DraftKings Game Info column",
    )
    rows += _issues(
        df, df["gsis_id"].isna(), "error", "unmatched_player",
        "DraftKings name did not resolve to an nflverse player; "
        "add it to data/name_overrides.csv",
    )
    rows += _issues(
        df, df["gsis_id"].notna() & df["pfr_id"].isna(), "error", "unmatched_pfr_id",
        "No Pro Football Reference id, so no snap counts could be joined",
    )
    rows += _issues(
        df, df["pfr_id"].notna() & df["snap_pct"].isna(), "error", "missing_snap_pct",
        "No offensive snaps recorded in the statistical window",
    )
    rows += _issues(
        df, df["fp_per_snap"].isna(), "error", "missing_fp_per_snap",
        f"Fewer than min_snaps={config.min_snaps} offensive snaps in the window; "
        "FP/Snap left blank rather than computed off a small sample",
    )
    rows += _issues(
        df, df["team_snaps"].isna(), "warning", "missing_team_pace",
        "No offensive snap history for this team in the window",
    )
    rows += _issues(
        df, df["opp_snaps"].isna(), "warning", "missing_opponent_pace",
        "No offensive snap history for this opponent in the window",
    )
    rows += _issues(
        df, df["opp_weight"].isna(), "warning", "missing_opponent_weight",
        "No defensive yards-per-play allowed for this opponent",
    )
    rows += _issues(
        df, df["spread"].isna() | df["over_under"].isna(), "warning", "missing_vegas",
        "No spread or Over/Under for this team's game",
    )

    for col in ("team", "opponent"):
        bad = df[col].notna() & ~df[col].isin(CANONICAL_TEAMS)
        rows += _issues(
            df, bad, "error", "unknown_team",
            f"'{col}' is not a canonical nflverse abbreviation; add it to TEAM_ALIASES",
        )

    if not rows:
        return pd.DataFrame(columns=list(_ISSUE_FIELDS))

    out = pd.DataFrame(rows)
    order = {"error": 0, "warning": 1, "info": 2}
    return (
        out.assign(_o=out["severity"].map(order))
        .sort_values(["_o", "issue", "player"], na_position="last")
        .drop(columns="_o")
        .reset_index(drop=True)
    )


def summarize(validation: pd.DataFrame) -> pd.Series:
    """Counts by issue type, for a one-line console summary."""
    if validation.empty:
        return pd.Series(dtype=int)
    return validation.groupby("issue").size().sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def assemble_projection_frame(
    pool: pd.DataFrame,
    snap_rates: pd.DataFrame,
    fantasy: pd.DataFrame,
    pace: pd.DataFrame,
    opponent: pd.DataFrame,
    vegas: pd.DataFrame,
) -> pd.DataFrame:
    """Join every feature onto the DraftKings player pool (section 11).

    Every merge is ``many_to_one`` and left-handed: the salary file defines
    the player universe (section 7), so a player missing from an nflverse
    table keeps their row and gains NaNs rather than disappearing.
    """
    return (
        pool.merge(snap_rates, on="pfr_id", how="left", validate="many_to_one")
        .merge(fantasy, on="gsis_id", how="left", validate="many_to_one")
        .merge(pace, on="team", how="left", validate="many_to_one")
        .merge(
            pace.rename(columns={"team": "opponent", "team_snaps": "opp_snaps"})[
                ["opponent", "opp_snaps"]
            ],
            on="opponent",
            how="left",
            validate="many_to_one",
        )
        .merge(
            opponent[["opponent", "opp_yards_per_play", "opp_weight"]],
            on="opponent",
            how="left",
            validate="many_to_one",
        )
        .merge(
            vegas[["team", "over_under", "spread", "implied_team_total"]],
            on="team",
            how="left",
            validate="many_to_one",
        )
    )


def to_display_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The 17 columns of section 19, in order."""
    out = df.reindex(columns=list(DISPLAY_COLUMNS))
    return out.rename(columns=DISPLAY_COLUMNS)


#: Notebook display formats for the section 19 columns.
_DISPLAY_FORMATS = {
    "Salary": "${:,.0f}", "Snap %": "{:.1%}", "Team Snaps": "{:.1f}",
    "Opponent Snaps": "{:.1f}", "Proj Snap": "{:.1f}", "FPs/Snap": "{:.3f}",
    "Proj Pts": "{:.2f}", "Proj Value": "{:.2f}", "Spread": "{:+.1f}",
    "O/U": "{:.1f}", "Implied Team Total": "{:.2f}", "Opp Weight": "{:.3f}",
}
_DISPLAY_HEATMAP = ("Snap %", "Proj Snap", "Proj Pts", "Proj Value")


def format_snap_table(display_df: pd.DataFrame, max_rows: int | None = 50):
    """Return a Styler for the projection table, green-positive throughout.

    ``Opp Weight`` is centred on 1.00 so a favourable matchup reads green in
    both directions rather than merely "high".
    """
    df = display_df if max_rows is None else display_df.head(max_rows)
    styler = df.style

    for col in _DISPLAY_HEATMAP:
        if col in df.columns and df[col].notna().any():
            styler = styler.background_gradient(subset=[col], cmap="RdYlGn")

    if "Opp Weight" in df.columns and df["Opp Weight"].notna().any():
        series = df["Opp Weight"].astype(float)
        spread = max(abs(series.min() - 1.0), abs(series.max() - 1.0), 1e-6)
        styler = styler.background_gradient(
            subset=["Opp Weight"], cmap="RdYlGn", vmin=1.0 - spread, vmax=1.0 + spread
        )

    formats = {k: v for k, v in _DISPLAY_FORMATS.items() if k in df.columns}
    return (
        styler.format(formats, na_rep="—")
        .set_properties(**{"font-size": "11px"})
        .set_table_styles(
            [{"selector": "th", "props": [("font-size", "11px"), ("text-align", "center")]}]
        )
        .hide(axis="index")
    )


def run_snap_pipeline(config: SnapConfig, verbose: bool = True) -> dict:
    """Load every input, build the features, project, validate and rank."""
    from . import matching, sources
    from .model import (
        load_current_season_points,
        nflverse_weekly_seasons,
        uses_current_season_points,
    )

    def log(message: str) -> None:
        if verbose:
            print(message)

    window = resolve_stat_window(config)
    log(f"[1/8] Statistical window: {window.label}")

    log(f"[2/8] Loading DraftKings salaries from {config.dk_salaries_path}")
    pool = sources.load_dk_salaries(config.dk_salaries_path)
    pool = pool[pool["position"].isin(config.positions)].reset_index(drop=True)
    pool["week"] = config.week
    log(f"      {len(pool)} offensive players, {pool['team'].nunique()} teams")

    log(f"[3/8] Loading nflverse data for {window.seasons}")
    weekly_seasons = nflverse_weekly_seasons(window, config)
    weekly = sources.load_weekly_stats(weekly_seasons) if weekly_seasons else pd.DataFrame()
    schedule = sources.load_schedule(sorted({*window.seasons, config.season}))
    snaps = load_snap_counts(window.seasons)
    team_stats = load_team_stats(window.seasons)

    log("[4/8] Resolving player identities")
    player_ids = sources.load_player_ids()
    nflverse_players = sources.load_nflverse_players()
    pool = matching.resolve_players(
        pool,
        player_ids,
        nflverse_players,
        overrides_path=config.name_overrides_path,
    )
    if uses_current_season_points(window, config):
        current = load_current_season_points(config, schedule, player_ids, nflverse_players)
        weekly = pd.concat([weekly, current], ignore_index=True)
    log(f"      DraftKings -> gsis_id: {matching.match_rate(pool):.1%}")
    pool = resolve_pfr_ids(pool, player_ids, snaps)
    log(f"      gsis_id -> pfr_id:     {pfr_match_rate(pool):.1%}")

    log("[5/8] Building snap, pace and matchup features")
    snap_rates = build_snap_rates(snaps, window, config)
    fantasy = build_fantasy_totals(weekly, window, config)
    team_game_snaps = build_team_game_snaps(snaps, window, config)
    pace = build_team_pace(team_game_snaps)
    opponent = build_opponent_weight(team_stats, team_game_snaps, window, config)
    vegas = build_vegas(schedule, config)

    log("[6/8] Merging and projecting")
    df = assemble_projection_frame(pool, snap_rates, fantasy, pace, opponent, vegas)
    df = calculate_fp_per_snap(df, config)
    df = calculate_projections(df)

    log("[7/8] Validating")
    validation = validate_snap_inputs(df, config)
    projected = int(df["proj_points"].notna().sum())
    log(f"      {projected}/{len(df)} players fully projected")
    if not validation.empty:
        log(f"      {len(validation)} validation issue(s)")

    log("[8/8] Ranking")
    df = sort_projections(df, config.sort_by)

    return {
        "projections": df,
        "display": to_display_frame(df),
        "validation": validation,
        "inputs": pd.DataFrame(config.as_records()),
        "window": window,
        "raw": {
            "team_pace": pace,
            "opponent_weight": opponent,
            "vegas": vegas,
        },
    }
