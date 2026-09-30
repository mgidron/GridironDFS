"""Feature engineering: baselines, defense-vs-position, and Vegas totals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ModelConfig


@dataclass(frozen=True)
class StatWindow:
    """Which games feed the baselines, DvP and AvgTmTot for this slate."""

    seasons: list[int]
    max_week: int | None
    label: str
    #: Optional ``(season, first_week, last_week)`` ranges. When set they
    #: replace the seasons/max_week rule, so one window can span two seasons.
    segments: tuple[tuple[int, int, int], ...] | None = None

    def filter(self, df: pd.DataFrame, week_col: str = "week") -> pd.DataFrame:
        if self.segments is not None:
            keep = pd.Series(False, index=df.index)
            for season, first, last in self.segments:
                keep |= (df["season"] == season) & df[week_col].between(first, last)
            return df[keep]
        out = df[df["season"].isin(self.seasons)]
        if self.max_week is not None:
            out = out[out[week_col] <= self.max_week]
        return out


def regular_season_weeks(season: int) -> int:
    """Number of regular-season weeks: 18 since 2021, 17 before."""
    return 18 if season >= 2021 else 17


def resolve_stat_window(config: ModelConfig) -> StatWindow:
    """Pick the statistical window for the configured slate.

    Until the current season has ``min_current_weeks`` weeks in the books,
    everything is computed from the prior season -- all of it, or only its
    last ``prior_season_weeks`` weeks plus the current season's completed
    weeks. After that the model switches to current-season-to-date.
    """
    if config.week > config.min_current_weeks:
        return StatWindow(
            seasons=[config.season],
            max_week=config.week - 1,
            label=f"{config.season} weeks 1-{config.week - 1}",
        )

    prior = config.season - 1
    prior_weeks = getattr(config, "prior_season_weeks", None)
    if prior_weeks is None:
        return StatWindow(
            seasons=[prior],
            max_week=None,
            label=(
                f"{prior} full season (week {config.week} <= "
                f"min_current_weeks={config.min_current_weeks})"
            ),
        )

    last = regular_season_weeks(prior)
    first = max(1, last - prior_weeks + 1)
    segments = [(prior, first, last)]
    label = f"{prior} weeks {first}-{last}"
    if config.week > 1:
        segments.append((config.season, 1, config.week - 1))
        label += f" + {config.season} weeks 1-{config.week - 1}"
    return StatWindow(
        seasons=[season for season, _, _ in segments],
        max_week=None,
        label=label,
        segments=tuple(segments),
    )


# ---------------------------------------------------------------------------
# Player baselines
# ---------------------------------------------------------------------------


def build_baselines(
    weekly: pd.DataFrame, window: StatWindow, config: ModelConfig
) -> pd.DataFrame:
    """Per-player PPG, Mean and StdDev of DraftKings points over the window.

    ``ppg`` and ``mean`` come from the same game log -- as they do in the
    reference spreadsheet -- but ``mean``/``std_dev`` are blanked below
    ``min_games`` so no probability is quoted off a two-game sample.
    """
    df = window.filter(weekly)
    if config.season_types:
        df = df[df["season_type"].isin(config.season_types)]
    df = df[df["position"].isin(config.positions)]

    grouped = df.groupby("player_id", dropna=True)["dk_points"]
    out = pd.DataFrame(
        {
            "ppg": grouped.mean(),
            "mean": grouped.mean(),
            "std_dev": grouped.std(ddof=1),
            "games": grouped.size(),
        }
    ).reset_index()
    out = out.rename(columns={"player_id": "gsis_id"})

    low_sample = out["games"] < config.min_games
    out["low_sample"] = low_sample
    out.loc[low_sample, ["mean", "std_dev"]] = np.nan
    return out


# ---------------------------------------------------------------------------
# Defense vs. position
# ---------------------------------------------------------------------------


def build_dvp(
    weekly: pd.DataFrame, window: StatWindow, config: ModelConfig
) -> pd.DataFrame:
    """Points allowed to each position by each defense, indexed to 1.00.

    ``dvp_multiplier > 1`` means the defense gives up more than the league
    average to that position, i.e. a favourable matchup for the offense.
    """
    df = window.filter(weekly)
    if config.season_types:
        df = df[df["season_type"].isin(config.season_types)]
    df = df[df["position"].isin(config.positions)]
    df = df.dropna(subset=["opponent_team"])

    # Total points a defense allowed to a position in a single game...
    per_game = (
        df.groupby(["opponent_team", "position", "season", "week"], dropna=True)["dk_points"]
        .sum()
        .reset_index()
    )
    # ...averaged across that defense's games.
    allowed = (
        per_game.groupby(["opponent_team", "position"], dropna=True)["dk_points"]
        .agg(dvp_points_allowed="mean", dvp_games="size")
        .reset_index()
        .rename(columns={"opponent_team": "opponent"})
    )

    league = (
        allowed.groupby("position")["dvp_points_allowed"]
        .mean()
        .rename("dvp_league_average")
        .reset_index()
    )
    out = allowed.merge(league, on="position", how="left", validate="many_to_one")
    out["dvp_multiplier"] = out["dvp_points_allowed"] / out["dvp_league_average"]
    return out


# ---------------------------------------------------------------------------
# Vegas
# ---------------------------------------------------------------------------


def _implied_totals(schedule: pd.DataFrame) -> pd.DataFrame:
    """Long-format (one row per team per game) implied team totals.

    nflverse ``spread_line`` is positive when the home team is favoured, so
    ``home = total/2 + spread/2`` and ``away = total/2 - spread/2``.
    """
    df = schedule.dropna(subset=["total_line", "spread_line"]).copy()
    half_total = df["total_line"] / 2.0
    half_spread = df["spread_line"] / 2.0

    home = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "season": df["season"],
            "week": df["week"],
            "team": df["home_team"],
            "opponent": df["away_team"],
            "is_home": True,
            "over_under": df["total_line"],
            "spread": df["spread_line"],
            "tm_total": half_total + half_spread,
        }
    )
    away = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "season": df["season"],
            "week": df["week"],
            "team": df["away_team"],
            "opponent": df["home_team"],
            "is_home": False,
            "over_under": df["total_line"],
            "spread": -df["spread_line"],
            "tm_total": half_total - half_spread,
        }
    )
    return pd.concat([home, away], ignore_index=True)


def build_vegas_totals(schedule: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    """Implied team totals for the slate's games."""
    slate = schedule[(schedule["season"] == config.season) & (schedule["week"] == config.week)]
    if slate.empty:
        raise ValueError(
            f"No games found in the nflverse schedule for {config.season} week {config.week}."
        )
    totals = _implied_totals(slate)

    # The two implied totals must reconstruct the game total exactly.
    check = totals.groupby("game_id").agg(
        summed=("tm_total", "sum"), line=("over_under", "first")
    )
    drift = (check["summed"] - check["line"]).abs()
    if (drift > 1e-6).any():
        bad = drift[drift > 1e-6].index.tolist()
        raise AssertionError(f"Implied totals do not sum to total_line for: {bad}")

    return totals[["team", "opponent", "is_home", "over_under", "spread", "tm_total", "game_id"]]


def build_avg_team_totals(schedule: pd.DataFrame, window: StatWindow) -> pd.DataFrame:
    """Each team's historical average Vegas implied total over the window.

    This is the *Vegas* average -- the mean of implied totals -- not the mean
    of points actually scored, matching the reference model's AvgTmTot.
    """
    historical = window.filter(schedule)
    totals = _implied_totals(historical)
    if totals.empty:
        raise ValueError(
            f"No Vegas lines available for the historical window ({window.label}); "
            "cannot compute AvgTmTot."
        )
    return (
        totals.groupby("team")["tm_total"]
        .agg(avg_tm_total="mean", avg_tm_total_games="size")
        .reset_index()
    )


def apply_odds_override(
    slate_schedule: pd.DataFrame, odds: pd.DataFrame, config: ModelConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replace nflverse lines with odds-api.io lines where they can be matched.

    Returns ``(schedule, comparison)``. The comparison frame drives the
    validation sheet: a spread that disagrees with nflverse by more than
    ``odds_spread_tolerance`` is the signature of a sign-convention flip.
    """
    from .teams import normalize_team

    out = slate_schedule.copy()
    odds = odds.copy()

    # odds-api returns full club names ("Kansas City Chiefs"); match on the
    # last word of the nickname against nflverse abbreviations via schedule.
    def _key(name: object) -> str:
        return str(name).strip().lower()

    name_to_abbr: dict[str, object] = {}
    for _, row in out.iterrows():
        for side in ("home_team", "away_team"):
            name_to_abbr.setdefault(_key(row[side]), row[side])

    odds["home_abbr"] = odds["odds_home_name"].map(
        lambda n: _match_team_name(n, out) if pd.notna(n) else pd.NA
    )
    odds["away_abbr"] = odds["odds_away_name"].map(
        lambda n: _match_team_name(n, out) if pd.notna(n) else pd.NA
    )
    odds = odds.dropna(subset=["home_abbr", "away_abbr"])
    odds["home_abbr"] = odds["home_abbr"].map(normalize_team)
    odds["away_abbr"] = odds["away_abbr"].map(normalize_team)

    merged = out.merge(
        odds,
        left_on=["home_team", "away_team"],
        right_on=["home_abbr", "away_abbr"],
        how="left",
        validate="one_to_one",
    )

    comparison = merged[
        ["game_id", "spread_line", "total_line", "odds_spread_line", "odds_total_line"]
    ].copy()
    comparison["spread_delta"] = (
        comparison["odds_spread_line"] - comparison["spread_line"]
    ).abs()
    comparison["exceeds_tolerance"] = comparison["spread_delta"] > config.odds_spread_tolerance

    usable = merged["odds_spread_line"].notna() & merged["odds_total_line"].notna()
    merged.loc[usable, "spread_line"] = merged.loc[usable, "odds_spread_line"]
    merged.loc[usable, "total_line"] = merged.loc[usable, "odds_total_line"]
    merged["line_source"] = np.where(usable, "odds-api.io", "nflverse")

    return merged[list(out.columns) + ["line_source"]], comparison


def _match_team_name(name: object, schedule: pd.DataFrame) -> object:
    """Best-effort map of a bookmaker's club name onto an nflverse abbrev."""
    from .teams import CANONICAL_TEAMS

    text = str(name).strip().upper()
    if text in CANONICAL_TEAMS:
        return text
    nickname = text.split()[-1] if text.split() else ""
    for abbr in set(schedule["home_team"]) | set(schedule["away_team"]):
        if not isinstance(abbr, str):
            continue
        if nickname and nickname.startswith(abbr):
            return abbr
    return _NICKNAMES.get(nickname)


#: Club nickname -> nflverse abbreviation, for bookmaker feeds that send
#: full team names rather than abbreviations.
_NICKNAMES: dict[str, object] = {
    "CARDINALS": "ARI", "FALCONS": "ATL", "RAVENS": "BAL", "BILLS": "BUF",
    "PANTHERS": "CAR", "BEARS": "CHI", "BENGALS": "CIN", "BROWNS": "CLE",
    "COWBOYS": "DAL", "BRONCOS": "DEN", "LIONS": "DET", "PACKERS": "GB",
    "TEXANS": "HOU", "COLTS": "IND", "JAGUARS": "JAX", "CHIEFS": "KC",
    "RAMS": "LA", "CHARGERS": "LAC", "RAIDERS": "LV", "DOLPHINS": "MIA",
    "VIKINGS": "MIN", "PATRIOTS": "NE", "SAINTS": "NO", "GIANTS": "NYG",
    "JETS": "NYJ", "EAGLES": "PHI", "STEELERS": "PIT", "SEAHAWKS": "SEA",
    "49ERS": "SF", "BUCCANEERS": "TB", "TITANS": "TEN", "COMMANDERS": "WAS",
}
