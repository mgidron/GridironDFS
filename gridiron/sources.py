"""Data ingestion.

Everything that touches the outside world -- nflverse parquet, the DraftKings
salary CSV, odds-api.io -- lives here and returns plain pandas. The rest of
the package never imports nflreadpy, so the projection engine stays
independent of where its inputs came from.
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import pandas as pd

from .config import ModelConfig
from .scoring import dk_points
from .teams import normalize_team, normalize_team_series

#: "TB@ATL 09/13/2026 01:00PM ET" -> ("TB", "ATL")
GAME_INFO_RE = re.compile(r"^\s*([A-Za-z]{2,4})\s*@\s*([A-Za-z]{2,4})\b")

DK_REQUIRED_COLUMNS = ("Position", "Name", "Salary", "Game Info", "TeamAbbrev")


def _to_pandas(frame) -> pd.DataFrame:
    """Convert a Polars frame from nflreadpy to pandas."""
    return frame.to_pandas() if hasattr(frame, "to_pandas") else pd.DataFrame(frame)


# ---------------------------------------------------------------------------
# DraftKings salaries (the one file that stays manual)
# ---------------------------------------------------------------------------


def parse_game_info(game_info: object) -> tuple[object, object]:
    """Split a DraftKings ``Game Info`` cell into (away, home) teams."""
    if game_info is None or (isinstance(game_info, float) and pd.isna(game_info)):
        return pd.NA, pd.NA
    match = GAME_INFO_RE.match(str(game_info))
    if not match:
        return pd.NA, pd.NA
    return normalize_team(match.group(1)), normalize_team(match.group(2))


def load_dk_salaries(path: Path | str) -> pd.DataFrame:
    """Load a DraftKings salary export into the model's player pool.

    Handles both Classic and Showdown exports; Showdown captain rows are
    dropped so a player never appears twice at two different salaries.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"DraftKings salary file not found at {path}. Export the slate from "
            "draftkings.com (Contest -> Export to CSV) and save it there."
        )

    # DraftKings exports carry a UTF-8 BOM, which would otherwise turn the
    # first column into "﻿Position" and fail the check below.
    raw = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in DK_REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(
            f"{path} is missing expected DraftKings column(s): {missing}. "
            f"Found: {list(raw.columns)}"
        )

    df = raw.copy()

    # Showdown slates list every player twice (CPT at 1.5x salary, FLEX at base).
    if "Roster Position" in df.columns:
        roster = df["Roster Position"].astype(str).str.upper()
        if roster.eq("CPT").any():
            df = df[~roster.eq("CPT")].copy()

    df["player_name"] = df["Name"].astype(str).str.strip()
    df["position"] = df["Position"].astype(str).str.strip().str.upper()
    df["salary"] = pd.to_numeric(df["Salary"], errors="coerce")
    df["team"] = normalize_team_series(df["TeamAbbrev"])
    df["game_info"] = df["Game Info"].astype(str).str.strip()
    df["dk_id"] = df["ID"].astype(str) if "ID" in df.columns else pd.NA
    df["dk_avg_points"] = (
        pd.to_numeric(df["AvgPointsPerGame"], errors="coerce")
        if "AvgPointsPerGame" in df.columns
        else pd.NA
    )
    # DraftKings ships its own injury designation. It is often the only one
    # available -- nflverse publishes no injury report for a future season.
    df["dk_status"] = (
        df["Status"].astype(str).str.strip().replace({"": pd.NA, "nan": pd.NA})
        if "Status" in df.columns
        else pd.NA
    )

    parsed = df["Game Info"].map(parse_game_info)
    df["away_team"] = [p[0] for p in parsed]
    df["home_team"] = [p[1] for p in parsed]

    # Opponent is whichever side of the matchup the player's team is not.
    def _opponent(row: pd.Series) -> object:
        team, away, home = row["team"], row["away_team"], row["home_team"]
        if pd.isna(team) or pd.isna(away) or pd.isna(home):
            return pd.NA
        if team == away:
            return home
        if team == home:
            return away
        return pd.NA

    df["opponent"] = df.apply(_opponent, axis=1)
    df["is_home"] = df["team"] == df["home_team"]

    keep = [
        "player_name", "position", "team", "opponent", "salary", "game_info",
        "away_team", "home_team", "is_home", "dk_id", "dk_avg_points", "dk_status",
    ]
    out = df[keep].reset_index(drop=True)

    unresolved = int(out["opponent"].isna().sum())
    if unresolved:
        warnings.warn(
            f"{unresolved} DraftKings row(s) have an unresolvable opponent; "
            "they are kept and reported in the validation sheet.",
            stacklevel=2,
        )
    return out


# ---------------------------------------------------------------------------
# FantasyPros weekly points (manual current-season supplement)
# ---------------------------------------------------------------------------

#: "Caleb Williams   CHI" -> ("Caleb Williams", "CHI")
FANTASYPROS_PLAYER_RE = re.compile(r"^\s*(.*?)\s{2,}([A-Za-z]{2,4})\s*$")


def load_fantasypros_weekly(path: Path | str, season: int) -> pd.DataFrame:
    """Load a FantasyPros weekly points export into long, one-row-per-game form.

    The export has one column per week (``1``, ``2``, ...). ``BYE`` and blank
    cells are games not played and are dropped. Points are FantasyPros'
    scoring, stored in ``dk_points`` so the feature builders can read them.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"FantasyPros points file not found at {path}.")

    raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    missing = [c for c in ("PLAYER", "POS") if c not in raw.columns]
    if missing:
        raise ValueError(
            f"{path} is missing expected FantasyPros column(s): {missing}. "
            f"Found: {list(raw.columns)}"
        )
    week_cols = [c for c in raw.columns if str(c).strip().isdigit()]

    parsed = raw["PLAYER"].astype(str).str.extract(FANTASYPROS_PLAYER_RE)
    df = pd.DataFrame(
        {
            "player_name": parsed[0].str.strip(),
            "team": parsed[1].map(normalize_team),
            "position": raw["POS"].astype(str).str.strip().str.upper(),
        }
    )
    df = pd.concat([df, raw[week_cols]], axis=1)

    long = df.melt(
        id_vars=["player_name", "team", "position"],
        value_vars=week_cols,
        var_name="week",
        value_name="dk_points",
    )
    long["dk_points"] = pd.to_numeric(long["dk_points"], errors="coerce")
    long = long.dropna(subset=["dk_points", "player_name"])
    long["week"] = long["week"].astype(int)
    long["season"] = season
    long["season_type"] = "REG"
    long["points_source"] = "fantasypros"
    return long.reset_index(drop=True)


# ---------------------------------------------------------------------------
# nflverse
# ---------------------------------------------------------------------------


def load_weekly_stats(seasons: list[int]) -> pd.DataFrame:
    """Weekly player stat lines for the given seasons, with DK points added."""
    import nflreadpy as nfl

    df = _to_pandas(nfl.load_player_stats(seasons))

    # Tolerate either nflverse schema revision for the team columns.
    if "team" not in df.columns and "recent_team" in df.columns:
        df = df.rename(columns={"recent_team": "team"})
    if "opponent_team" not in df.columns and "opponent" in df.columns:
        df = df.rename(columns={"opponent": "opponent_team"})

    for col in ("team", "opponent_team"):
        if col in df.columns:
            df[col] = normalize_team_series(df[col])

    df["dk_points"] = dk_points(df)
    return df


def load_schedule(seasons: list[int]) -> pd.DataFrame:
    """Game schedule including Vegas ``spread_line`` and ``total_line``."""
    import nflreadpy as nfl

    df = _to_pandas(nfl.load_schedules())
    df = df[df["season"].isin(seasons)].copy()
    for col in ("home_team", "away_team"):
        df[col] = normalize_team_series(df[col])
    return df.reset_index(drop=True)


def load_team_stats(seasons: list[int]) -> pd.DataFrame:
    """Weekly team stat lines (defense, special teams, kicking) for DST scoring."""
    import nflreadpy as nfl

    df = _to_pandas(nfl.load_team_stats(seasons))
    for col in ("team", "opponent_team"):
        if col in df.columns:
            df[col] = normalize_team_series(df[col])
    return df


def load_injury_report(season: int, week: int) -> pd.DataFrame:
    """Injury designations for one week, keyed by ``gsis_id``."""
    import nflreadpy as nfl

    try:
        df = _to_pandas(nfl.load_injuries([season]))
    except Exception as exc:  # nflverse has no file for a future season yet
        warnings.warn(
            f"No nflverse injury report available for {season} ({exc}). Status and "
            "Injury will be blank; injury filters will not exclude anyone.",
            stacklevel=2,
        )
        return pd.DataFrame(columns=["gsis_id", "status", "injury"])

    df = df[df["week"] == week].copy()
    df["team"] = normalize_team_series(df["team"])
    df = df.rename(
        columns={"report_status": "status", "report_primary_injury": "injury"}
    )
    keep = ["gsis_id", "status", "injury", "team", "full_name"]
    df = df[[c for c in keep if c in df.columns]]
    # One row per player; keep the most severe designation if duplicated.
    return df.dropna(subset=["gsis_id"]).drop_duplicates(subset=["gsis_id"])


def load_player_ids() -> pd.DataFrame:
    """ffverse ID crosswalk, used to resolve DraftKings names to gsis_id."""
    import nflreadpy as nfl

    df = _to_pandas(nfl.load_ff_playerids())
    df["team"] = normalize_team_series(df["team"])
    return df


def load_nflverse_players() -> pd.DataFrame:
    """nflverse master player table (fallback for players missing from ffverse)."""
    import nflreadpy as nfl

    df = _to_pandas(nfl.load_players())
    if "latest_team" in df.columns:
        df["latest_team"] = normalize_team_series(df["latest_team"])
    return df


# ---------------------------------------------------------------------------
# odds-api.io (optional live-line override)
# ---------------------------------------------------------------------------


def _american_spread_from_markets(markets: list[dict]) -> tuple[float | None, float | None]:
    """Pull the main handicap and total from one bookmaker's market list."""
    spread = total = None
    for market in markets or []:
        name = str(market.get("name", "")).strip().lower()
        odds = market.get("odds") or []
        if not odds:
            continue
        if name == "spread" and spread is None:
            # The main line is the one with prices closest to even money.
            best = min(
                odds,
                key=lambda o: abs(_as_float(o.get("home")) - _as_float(o.get("away")))
                if _as_float(o.get("home")) and _as_float(o.get("away"))
                else 9e9,
            )
            spread = _as_float(best.get("hdp"))
        elif name == "totals" and total is None:
            best = min(
                odds,
                key=lambda o: abs(_as_float(o.get("over")) - _as_float(o.get("under")))
                if _as_float(o.get("over")) and _as_float(o.get("under"))
                else 9e9,
            )
            total = _as_float(best.get("hdp"))
    return spread, total


def _as_float(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def load_odds_api(config: ModelConfig, api_key: str | None = None) -> pd.DataFrame | None:
    """Fetch live spreads/totals from odds-api.io.

    Returns a frame of ``home/away/spread_line/total_line`` in **nflverse sign
    convention** (positive spread = home favoured), or ``None`` on any failure
    so the caller can fall back to nflverse lines. The API key is read from
    ``ODDS_API_KEY`` and never logged.
    """
    import requests

    api_key = api_key or os.environ.get("ODDS_API_KEY")
    if not api_key:
        warnings.warn(
            "use_odds_api is set but ODDS_API_KEY is not in the environment; "
            "falling back to nflverse schedule lines.",
            stacklevel=2,
        )
        return None

    base = config.odds_api_base_url.rstrip("/")
    try:
        events_resp = requests.get(
            f"{base}/events",
            params={
                "apiKey": api_key,
                "sport": config.odds_api_sport,
                "league": config.odds_api_league,
                "status": "pending",
            },
            timeout=config.odds_api_timeout,
        )
        events_resp.raise_for_status()
        events = events_resp.json()
    except Exception as exc:
        warnings.warn(f"odds-api.io event fetch failed ({exc}); using nflverse lines.", stacklevel=2)
        return None

    if not events:
        warnings.warn("odds-api.io returned no pending NFL events; using nflverse lines.", stacklevel=2)
        return None

    by_id = {str(e["id"]): e for e in events if "id" in e}
    ids = list(by_id)
    bookmakers = ",".join(config.odds_api_bookmakers)

    rows: list[dict[str, object]] = []
    for start in range(0, len(ids), 10):  # /odds/multi accepts 10 ids per call
        chunk = ids[start : start + 10]
        try:
            odds_resp = requests.get(
                f"{base}/odds/multi",
                params={"apiKey": api_key, "eventIds": ",".join(chunk), "bookmakers": bookmakers},
                timeout=config.odds_api_timeout,
            )
            odds_resp.raise_for_status()
            payload = odds_resp.json()
        except Exception as exc:
            warnings.warn(f"odds-api.io odds fetch failed ({exc}); using nflverse lines.", stacklevel=2)
            return None

        for event in payload or []:
            books = event.get("bookmakers") or {}
            spread = total = None
            for book in config.odds_api_bookmakers:  # first book that has both wins
                s, t = _american_spread_from_markets(books.get(book, []))
                spread = spread if spread is not None else s
                total = total if total is not None else t
                if spread is not None and total is not None:
                    break
            rows.append(
                {
                    "odds_event_id": str(event.get("id")),
                    "odds_home_name": event.get("home"),
                    "odds_away_name": event.get("away"),
                    # odds-api hdp is the HOME handicap (-3 = home favoured by 3);
                    # nflverse spread_line is positive when home is favoured.
                    "odds_spread_line": -spread if spread is not None else None,
                    "odds_total_line": total,
                }
            )

    if not rows:
        return None
    return pd.DataFrame(rows)
