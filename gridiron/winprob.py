"""NFL game-winner prediction -- an experiment.

Drives ``NFL_Game_Winner_Prediction.ipynb``. Built to the "NFL Game Winner
Prediction Model -- Requirements v2.0" spec, scoped to Phase 1 (core model)
plus the Phase 2/3 pieces nflverse provides for free (QB availability,
rest/travel, coaching, venue, sportsbook lines).

Leakage rule used throughout: every feature on a game row is computed from
games that finished *before* that game's date. Season-to-date means are
exclusive cumulative sums, rolling windows are ``shift(1)``-ed, and lookups
into QB / coach / home-field history use ``merge_asof(allow_exact_matches=False)``.
The sportsbook columns are carried along for comparison only and are never
model features.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .teams import normalize_team_series

CACHE_DIR = Path("data/cache")

PBP_COLUMNS = [
    "play_id", "game_id", "season", "week", "posteam", "defteam", "play_type",
    "two_point_attempt", "epa", "success", "yards_gained", "pass", "rush",
    "qb_dropback", "sack", "qb_hit", "interception", "fumble_lost",
    "complete_pass", "incomplete_pass", "passing_yards", "pass_touchdown",
    "passer_id", "passer_player_name", "game_seconds_remaining",
    "fixed_drive", "fixed_drive_result", "yardline_100",
]

# ---------------------------------------------------------------------------
# Stadiums: (lat, lon, UTC offset in standard time, elevation ft).
# Season-aware for the Rams / Chargers / Raiders relocations.
# ---------------------------------------------------------------------------
TEAM_SITES: dict[str, tuple[float, float, int, int]] = {
    "ARI": (33.528, -112.263, -7, 1070), "ATL": (33.755, -84.401, -5, 1050),
    "BAL": (39.278, -76.623, -5, 100), "BUF": (42.774, -78.787, -5, 600),
    "CAR": (35.226, -80.853, -5, 750), "CHI": (41.862, -87.617, -6, 600),
    "CIN": (39.095, -84.516, -5, 490), "CLE": (41.506, -81.700, -5, 580),
    "DAL": (32.748, -97.093, -6, 600), "DEN": (39.744, -105.020, -7, 5280),
    "DET": (42.340, -83.046, -5, 600), "GB": (44.501, -88.062, -6, 640),
    "HOU": (29.685, -95.411, -6, 50), "IND": (39.760, -86.164, -5, 715),
    "JAX": (30.324, -81.637, -5, 15), "KC": (39.049, -94.484, -6, 900),
    "LA": (33.953, -118.339, -8, 100), "LAC": (33.953, -118.339, -8, 100),
    "LV": (36.091, -115.184, -8, 2030), "MIA": (25.958, -80.239, -5, 10),
    "MIN": (44.974, -93.258, -6, 830), "NE": (42.091, -71.264, -5, 280),
    "NO": (29.951, -90.081, -6, 5), "NYG": (40.813, -74.074, -5, 10),
    "NYJ": (40.813, -74.074, -5, 10), "PHI": (39.901, -75.168, -5, 30),
    "PIT": (40.447, -80.016, -5, 730), "SEA": (47.595, -122.332, -8, 10),
    "SF": (37.403, -121.970, -8, 30), "TB": (27.976, -82.503, -5, 30),
    "TEN": (36.166, -86.771, -6, 430), "WAS": (38.908, -76.864, -5, 200),
}
#: (team, last season at the old site) -> old site
RELOCATIONS: dict[tuple[str, int], tuple[float, float, int, int]] = {
    ("LA", 2015): (38.633, -90.188, -6, 500),     # St. Louis
    ("LAC", 2016): (32.783, -117.120, -8, 60),    # San Diego
    ("LV", 2019): (37.752, -122.201, -8, 10),     # Oakland
}


def team_site(team: str, season: int) -> tuple[float, float, int, int] | None:
    for (t, last), site in RELOCATIONS.items():
        if team == t and season <= last:
            return site
    return TEAM_SITES.get(team)


def haversine_miles(lat1, lon1, lat2, lon2) -> float:
    r = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# ---------------------------------------------------------------------------
# Sportsbook math (comparison layer only)
# ---------------------------------------------------------------------------


def american_to_prob(odds) -> np.ndarray:
    """Implied probability of American odds (vig included)."""
    o = np.asarray(odds, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(o < 0, -o / (-o + 100.0), 100.0 / (o + 100.0))


def no_vig(p_home, p_away) -> tuple[np.ndarray, np.ndarray]:
    """Remove the overround proportionally so the two sides sum to 1."""
    ph, pa = np.asarray(p_home, float), np.asarray(p_away, float)
    total = ph + pa
    return ph / total, pa / total


def american_profit(odds) -> np.ndarray:
    """Profit per 1 unit staked if the bet wins."""
    o = np.asarray(odds, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(o < 0, 100.0 / -o, o / 100.0)


def expected_value(p_win, odds) -> np.ndarray:
    """Hypothetical EV per 1 unit staked at ``odds`` if ``p_win`` were true."""
    p = np.asarray(p_win, float)
    return p * american_profit(odds) - (1 - p)


CONFIDENCE_BANDS = [
    (0.70, "Very Strong Confidence"),
    (0.65, "Strong Confidence"),
    (0.60, "Moderate Confidence"),
    (0.55, "Slight Advantage"),
    (0.0, "Very Close"),
]


def confidence_label(p_selected: float) -> str:
    """Spec 11.2 label for the *selected* team's probability (>= 0.5)."""
    for floor, label in CONFIDENCE_BANDS:
        if p_selected >= floor:
            return label
    return "Very Close"


# ---------------------------------------------------------------------------
# Data retrieval
# ---------------------------------------------------------------------------


def load_schedules(first_season: int = 2003) -> pd.DataFrame:
    """All nflverse games since ``first_season`` (played and scheduled)."""
    import nflreadpy as nfl

    df = nfl.load_schedules().to_pandas()
    df = df[df["season"] >= first_season].copy()
    for col in ("home_team", "away_team"):
        df[col] = normalize_team_series(df[col])
    df["gameday"] = pd.to_datetime(df["gameday"])
    df["played"] = df["home_score"].notna() & df["away_score"].notna()
    df["neutral"] = df["location"].eq("Neutral").astype(int)
    return df.sort_values(["gameday", "game_id"]).reset_index(drop=True)


def load_pbp(seasons, current_season: int, cache_dir: Path = CACHE_DIR,
             refresh: bool = False) -> pd.DataFrame:
    """Play-by-play, reduced to ``PBP_COLUMNS``.

    Completed seasons are cached as parquet; the in-progress season is always
    re-downloaded so new weeks appear.
    """
    import nflreadpy as nfl

    frames = []
    for season in seasons:
        path = Path(cache_dir) / f"winprob_pbp_{season}.parquet"
        if season < current_season and path.exists() and not refresh:
            frames.append(pd.read_parquet(path))
            continue
        df = nfl.load_pbp([season]).to_pandas()[PBP_COLUMNS]
        for col in ("posteam", "defteam"):
            df[col] = normalize_team_series(df[col])
        if season < current_season:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Game-level team metrics (spec section 3)
# ---------------------------------------------------------------------------


def passer_rating(cmp, att, yds, td, ints) -> np.ndarray:
    """NFL passer rating; NaN when there were no attempts."""
    att = np.asarray(att, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.clip((np.asarray(cmp) / att - 0.3) * 5, 0, 2.375)
        b = np.clip((np.asarray(yds) / att - 3) * 0.25, 0, 2.375)
        c = np.clip(np.asarray(td) / att * 20, 0, 2.375)
        d = np.clip(2.375 - np.asarray(ints) / att * 25, 0, 2.375)
        rating = (a + b + c + d) / 6 * 100
    return np.where(att > 0, rating, np.nan)


def offense_game_metrics(pbp: pd.DataFrame) -> pd.DataFrame:
    """One row per (game_id, posteam) of offensive per-game metrics.

    Denominators:
      plays      = scrimmage pass + run plays (sacks and scrambles count as
                   pass), excluding two-point tries, kneels, spikes, no-plays.
      explosive  = pass >= 20 yards or rush >= 10 yards.
      sack_rate / pressure_rate = sacks (sacks + QB hits) per dropback.
      to_rate    = (interceptions + lost fumbles) per play.
      pace       = mean seconds between consecutive snaps in the same drive.
      rz_td      = TD drives / drives that reached the opponent 20
                   (NaN, not 0, when the team never got there).
    """
    p = pbp[pbp["posteam"].notna()]
    plays = p[
        p["play_type"].isin(["pass", "run"])
        & p["two_point_attempt"].fillna(0).eq(0)
        & p["epa"].notna()
    ].copy()
    plays = plays.sort_values(["game_id", "play_id"])
    for col in ("pass", "rush", "sack", "qb_hit", "interception", "fumble_lost",
                "complete_pass", "incomplete_pass", "pass_touchdown", "qb_dropback"):
        plays[col] = plays[col].fillna(0)
    plays["explosive"] = (
        ((plays["pass"] == 1) & (plays["yards_gained"] >= 20))
        | ((plays["rush"] == 1) & (plays["yards_gained"] >= 10))
    ).astype(float)
    plays["turnover"] = plays["interception"] + plays["fumble_lost"]
    plays["pass_epa"] = plays["epa"].where(plays["pass"] == 1)
    plays["rush_epa"] = plays["epa"].where(plays["rush"] == 1)
    plays["att"] = plays["complete_pass"] + plays["incomplete_pass"] + plays["interception"]
    plays["pass_yds"] = plays["passing_yards"].fillna(0)
    gap = -plays.groupby(["game_id", "posteam", "fixed_drive"])["game_seconds_remaining"].diff()
    plays["snap_gap"] = gap.where((gap > 0) & (gap <= 60))

    g = plays.groupby(["game_id", "posteam"])
    out = g.agg(
        plays=("epa", "size"), epa=("epa", "mean"), success=("success", "mean"),
        ypp=("yards_gained", "mean"), explosive=("explosive", "mean"),
        pass_epa=("pass_epa", "mean"), rush_epa=("rush_epa", "mean"),
        pass_rate=("pass", "mean"), dropbacks=("qb_dropback", "sum"),
        sacks=("sack", "sum"), qb_hits=("qb_hit", "sum"), turnovers=("turnover", "sum"),
        cmp=("complete_pass", "sum"), att=("att", "sum"), pass_yds=("pass_yds", "sum"),
        pass_td=("pass_touchdown", "sum"), ints=("interception", "sum"),
        pace=("snap_gap", "mean"),
    )
    db = out["dropbacks"].replace(0, np.nan)
    out["sack_rate"] = out["sacks"] / db
    out["pressure_rate"] = ((out["sacks"] + out["qb_hits"]) / db).clip(upper=1)
    out["to_rate"] = out["turnovers"] / out["plays"]
    out["passer_rating"] = passer_rating(out["cmp"], out["att"], out["pass_yds"],
                                         out["pass_td"], out["ints"])

    d = (
        p[p["fixed_drive"].notna()]
        .groupby(["game_id", "posteam", "fixed_drive"])
        .agg(result=("fixed_drive_result", "first"), min_yl=("yardline_100", "min"))
    )
    d["score"] = d["result"].isin(["Touchdown", "Field goal"])
    d["rz"] = d["min_yl"] <= 20
    d["rz_td"] = d["rz"] & d["result"].eq("Touchdown")
    dg = d.groupby(level=["game_id", "posteam"]).agg(
        drives=("score", "size"), scoring_pct=("score", "mean"),
        rz_trips=("rz", "sum"), rz_tds=("rz_td", "sum"),
    )
    dg["rz_td"] = dg["rz_tds"] / dg["rz_trips"].replace(0, np.nan)

    keep = ["plays", "epa", "success", "ypp", "explosive", "pass_epa", "rush_epa",
            "pass_rate", "sack_rate", "pressure_rate", "to_rate", "passer_rating",
            "pace", "scoring_pct", "rz_td", "drives"]
    out = out.join(dg[["drives", "scoring_pct", "rz_td"]], how="left")
    return out[keep].reset_index().rename(columns={"posteam": "team"})


def qb_game_table(pbp: pd.DataFrame) -> pd.DataFrame:
    """Dropbacks and EPA per (game, team, passer); ``is_starter`` = most dropbacks."""
    db = pbp[(pbp["qb_dropback"] == 1) & pbp["passer_id"].notna() & pbp["epa"].notna()
             & pbp["posteam"].notna()]
    q = (
        db.groupby(["game_id", "posteam", "passer_id"])
        .agg(dropbacks=("epa", "size"), epa_sum=("epa", "sum"),
             qb_name=("passer_player_name", "first"))
        .reset_index()
        .rename(columns={"posteam": "team", "passer_id": "qb_id"})
    )
    q["is_starter"] = q.groupby(["game_id", "team"])["dropbacks"].rank(
        method="first", ascending=False).eq(1)
    return q


# ---------------------------------------------------------------------------
# Team-game table and point-in-time features
# ---------------------------------------------------------------------------

METRICS = ["plays", "epa", "success", "ypp", "explosive", "pass_epa", "rush_epa",
           "pass_rate", "sack_rate", "pressure_rate", "to_rate", "passer_rating",
           "pace", "scoring_pct", "rz_td", "ppp"]


def build_team_games(sched: pd.DataFrame, off: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game (one per team) with off_* and def_* game metrics."""
    base_cols = ["game_id", "season", "week", "game_type", "gameday", "gametime",
                 "neutral", "played", "div_game", "roof", "surface"]
    s = sched
    home = s[base_cols].assign(
        team=s["home_team"], opp=s["away_team"], is_home=1, pf=s["home_score"],
        pa=s["away_score"], rest=s["home_rest"], coach=s["home_coach"],
        sched_qb_id=s["home_qb_id"])
    away = s[base_cols].assign(
        team=s["away_team"], opp=s["home_team"], is_home=0, pf=s["away_score"],
        pa=s["home_score"], rest=s["away_rest"], coach=s["away_coach"],
        sched_qb_id=s["away_qb_id"])
    tg = pd.concat([home, away], ignore_index=True)

    m = off.set_index(["game_id", "team"])
    offm = m.add_prefix("off_")
    defm = m.add_prefix("def_")
    defm.index = defm.index.set_names(["game_id", "opp"])
    tg = tg.join(offm, on=["game_id", "team"]).join(defm, on=["game_id", "opp"])

    tg["off_points"] = tg["pf"]
    tg["def_points"] = tg["pa"]
    tg["margin"] = tg["pf"] - tg["pa"]
    tg["off_ppp"] = tg["pf"] / tg["off_plays"]
    tg["def_ppp"] = tg["pa"] / tg["def_plays"]
    # Passer-rating differential per game (spec 3.1).
    tg["passer_rating_diff"] = tg["off_passer_rating"] - tg["def_passer_rating"]
    return tg.sort_values(["team", "gameday", "game_id"]).reset_index(drop=True)


def pregame_blend(tg: pd.DataFrame, cols, prior_games: float = 4.0,
                  regress: float = 1 / 3, windows=(3, 5, 8), roll_cols=()) -> pd.DataFrame:
    """Point-in-time feature columns for each team-game.

    ``<col>_pre``: season-to-date mean of games *before* this one, blended with
    a prior worth ``prior_games`` games. The prior is the team's previous-season
    mean regressed ``regress`` of the way to that season's league mean, so week
    1 starts from last year and the current season takes over as games pile up.

    ``<col>_r{N}``: mean of the team's previous N games (crosses seasons).

    ``tg`` must be sorted by team, gameday.
    """
    out = {}
    team, season = tg["team"], tg["season"]
    prev_idx = pd.MultiIndex.from_arrays([team, season - 1])
    for c in cols:
        v = tg[c].astype(float)
        has = v.notna().astype(float)
        v0 = v.fillna(0.0)
        cs = v0.groupby([team, season]).cumsum() - v0
        cn = has.groupby([team, season]).cumsum() - has

        team_season = tg.groupby(["team", "season"])[c].mean()
        lg_season = tg.groupby("season")[c].mean()
        prev_team = team_season.reindex(prev_idx).to_numpy()
        prev_lg = lg_season.reindex(season - 1).to_numpy()
        prior = np.where(np.isnan(prev_team), prev_lg,
                         prev_lg + (1 - regress) * (prev_team - prev_lg))
        out[f"{c}_pre"] = (cs.to_numpy() + prior_games * prior) / (cn.to_numpy() + prior_games)
        if c in roll_cols:
            for w in windows:
                out[f"{c}_r{w}"] = v.groupby(team).transform(
                    lambda x, w=w: x.shift().rolling(w, min_periods=1).mean()).to_numpy()
    out["games_pre"] = (
        tg["played"].astype(float).groupby([team, season]).cumsum() - tg["played"].astype(float)
    ).to_numpy()
    return pd.DataFrame(out, index=tg.index)


def add_opponent_adjusted_epa(tg: pd.DataFrame, **kw) -> pd.DataFrame:
    """Schedule-adjusted EPA (the free DVOA stand-in, spec 3.1).

    Each game's offensive EPA is credited for the opponent's *pre-game*
    defensive quality (relative to that week's league average), and vice
    versa. The adjusted game values are then rolled up with
    :func:`pregame_blend` like any other metric.
    """
    lookup = tg[["game_id", "team", "off_epa_pre", "def_epa_pre"]].rename(
        columns={"team": "opp", "off_epa_pre": "opp_off_epa_pre",
                 "def_epa_pre": "opp_def_epa_pre"})
    tg = tg.merge(lookup, on=["game_id", "opp"], how="left")
    wk = tg.groupby(["season", "week"])
    lg_off = wk["off_epa_pre"].transform("mean")
    lg_def = wk["def_epa_pre"].transform("mean")
    tg["off_epa_adj"] = tg["off_epa"] - (tg["opp_def_epa_pre"] - lg_def)
    tg["def_epa_adj"] = tg["def_epa"] - (tg["opp_off_epa_pre"] - lg_off)
    tg["net_epa_adj"] = tg["off_epa_adj"] - tg["def_epa_adj"]
    tg = tg.sort_values(["team", "gameday", "game_id"]).reset_index(drop=True)
    adj = pregame_blend(tg, ["off_epa_adj", "def_epa_adj", "net_epa_adj"],
                        roll_cols=("net_epa_adj",), **kw).drop(columns="games_pre")
    return pd.concat([tg, adj], axis=1)


def add_qb_features(tg: pd.DataFrame, qb_games: pd.DataFrame, k: float = 200.0,
                    prior: float = -0.10) -> pd.DataFrame:
    """Starting QB identity, starter changes, and a shrunk career EPA/dropback.

    The starter is nflverse's scheduled QB (``home_qb_id`` / ``away_qb_id``,
    named before kickoff); for future games without one, the team's most
    recent starter. Rating = (career EPA + k*prior) / (career dropbacks + k)
    using only games before this one, so rookies and backups start near
    replacement level (``prior``).
    """
    starters = qb_games[qb_games["is_starter"]][["game_id", "team", "qb_id", "qb_name"]]
    tg = tg.merge(starters.rename(columns={"qb_id": "pbp_qb_id"}),
                  on=["game_id", "team"], how="left")
    tg = tg.sort_values(["team", "gameday", "game_id"]).reset_index(drop=True)
    qb = tg["sched_qb_id"].where(tg["sched_qb_id"].notna(), tg["pbp_qb_id"])
    last_known = qb.groupby(tg["team"]).transform(lambda x: x.ffill().shift())
    tg["start_qb_id"] = qb.where(qb.notna(), last_known)
    tg["qb_changed"] = (tg["start_qb_id"] != last_known).astype(float).where(last_known.notna())

    names = qb_games.dropna(subset=["qb_name"]).drop_duplicates("qb_id").set_index("qb_id")["qb_name"]
    tg["start_qb_name"] = tg["start_qb_id"].map(names)

    hist = qb_games.merge(tg[["game_id", "gameday"]].drop_duplicates(), on="game_id")
    hist = hist.sort_values("gameday")
    hist = hist.groupby(["qb_id", "gameday"], as_index=False)[["dropbacks", "epa_sum"]].sum()
    hist["cum_n"] = hist.groupby("qb_id")["dropbacks"].cumsum()
    hist["cum_epa"] = hist.groupby("qb_id")["epa_sum"].cumsum()
    hist = hist.sort_values("gameday")

    req = (tg[["start_qb_id", "gameday"]].rename(columns={"start_qb_id": "qb_id"})
           .reset_index().dropna(subset=["qb_id"]).sort_values("gameday"))
    looked = pd.merge_asof(req, hist[["qb_id", "gameday", "cum_n", "cum_epa"]],
                           on="gameday", by="qb_id", allow_exact_matches=False)
    looked = looked.set_index("index")
    n = looked["cum_n"].fillna(0)
    rating = (looked["cum_epa"].fillna(0) + k * prior) / (n + k)
    tg["qb_rating"] = rating.reindex(tg.index)
    tg["qb_career_db"] = n.reindex(tg.index)
    return tg


def _long_schedule(sched: pd.DataFrame) -> pd.DataFrame:
    s = sched
    home = pd.DataFrame({"game_id": s["game_id"], "season": s["season"], "gameday": s["gameday"],
                         "team": s["home_team"], "coach": s["home_coach"], "is_home": 1,
                         "neutral": s["neutral"], "margin": s["home_score"] - s["away_score"],
                         "played": s["played"]})
    away = pd.DataFrame({"game_id": s["game_id"], "season": s["season"], "gameday": s["gameday"],
                         "team": s["away_team"], "coach": s["away_coach"], "is_home": 0,
                         "neutral": s["neutral"], "margin": s["away_score"] - s["home_score"],
                         "played": s["played"]})
    return pd.concat([home, away], ignore_index=True)


def coach_features(sched: pd.DataFrame, k: float = 16.0) -> pd.DataFrame:
    """Head coach's shrunk career win% and experience before each game."""
    lg = _long_schedule(sched)
    played = lg[lg["played"]].copy()
    played["win"] = np.sign(played["margin"]).map({1: 1.0, 0: 0.5, -1: 0.0})
    hist = played.groupby(["coach", "gameday"], as_index=False)["win"].agg(["sum", "count"])
    hist = hist.sort_values("gameday")
    hist["cum_w"] = hist.groupby("coach")["sum"].cumsum()
    hist["cum_g"] = hist.groupby("coach")["count"].cumsum()
    req = lg[["game_id", "team", "coach", "gameday"]].dropna(subset=["coach"]).sort_values("gameday")
    out = pd.merge_asof(req, hist[["coach", "gameday", "cum_w", "cum_g"]], on="gameday",
                        by="coach", allow_exact_matches=False)
    g = out["cum_g"].fillna(0)
    out["coach_pct"] = (out["cum_w"].fillna(0) + k * 0.5) / (g + k)
    out["coach_games"] = g
    return out[["game_id", "team", "coach_pct", "coach_games"]]


def team_hfa_features(sched: pd.DataFrame, window: int = 40, k: float = 300.0,
                      league_seasons: int = 3) -> pd.DataFrame:
    """Team-specific home-field advantage, shrunk hard toward the league (spec 4.1).

    raw  = (mean home margin - mean road margin) / 2 over each team's last
           ``window`` home and road games (non-neutral, before this game)
    lg   = mean home margin over the previous ``league_seasons`` seasons
    hfa  = lg + (raw - lg) * n / (n + k)

    k=300 reflects how noisy a 40-game margin is (SE ~1.5 pts) relative to
    real team-to-team HFA spread; it is a hypothesis to test, not a constant.
    """
    lg = _long_schedule(sched)
    played = lg[lg["played"] & lg["neutral"].eq(0)].sort_values("gameday")
    pieces = {}
    for flag, name in ((1, "home"), (0, "road")):
        sub = played[played["is_home"].eq(flag)].copy()
        sub[f"{name}_mean"] = sub.groupby("team")["margin"].transform(
            lambda x: x.rolling(window, min_periods=1).mean())
        sub[f"{name}_n"] = sub.groupby("team")["margin"].transform(
            lambda x: x.rolling(window, min_periods=1).count())
        pieces[name] = sub[["team", "gameday", f"{name}_mean", f"{name}_n"]]

    season_hfa = (played[played["is_home"].eq(1)].groupby("season")["margin"].mean())
    lg_by_season = {s: season_hfa[(season_hfa.index < s) & (season_hfa.index >= s - league_seasons)].mean()
                    for s in sorted(lg["season"].unique())}

    req = lg[["game_id", "team", "gameday", "season"]].sort_values("gameday")
    for name, piece in pieces.items():
        req = pd.merge_asof(req, piece.sort_values("gameday"), on="gameday", by="team",
                            allow_exact_matches=False)
    league = req["season"].map(lg_by_season)
    raw = (req["home_mean"] - req["road_mean"]) / 2
    n = np.minimum(req["home_n"].fillna(0), req["road_n"].fillna(0))
    req["team_hfa"] = np.where(raw.notna(), league + (raw - league) * n / (n + k), league)
    req["league_hfa"] = league
    return req[["game_id", "team", "team_hfa", "league_hfa"]]


def add_schedule_context(tg: pd.DataFrame) -> pd.DataFrame:
    """Travel, time zones, body clock, consecutive road games (spec 5)."""
    tg = tg.sort_values(["team", "gameday", "game_id"]).reset_index(drop=True)
    prev_home = tg.groupby("team")["is_home"].shift()
    prev_season = tg.groupby("team")["season"].shift()
    tg["consec_road"] = ((tg["is_home"] == 0) & (prev_home == 0)
                         & (prev_season == tg["season"])).astype(int)

    miles, tz_shift, early = [], [], []
    for team, opp, is_home, neutral, season, gt in zip(
            tg["team"], tg["opp"], tg["is_home"], tg["neutral"], tg["season"], tg["gametime"]):
        own = team_site(team, season)
        venue = team_site(team if is_home else opp, season)
        if neutral or own is None or venue is None:
            miles.append(np.nan); tz_shift.append(np.nan); early.append(np.nan)
            continue
        miles.append(haversine_miles(own[0], own[1], venue[0], venue[1]))
        tz_shift.append(venue[2] - own[2])        # + = travelling east
        hour = int(str(gt)[:2]) if isinstance(gt, str) and gt[:2].isdigit() else np.nan
        # Kickoff at or before ~1pm ET for a Pacific/Mountain team playing in the East.
        early.append(float(own[2] <= -7 and venue[2] == -5 and hour <= 13) if hour == hour else np.nan)
    tg["travel_miles"] = miles
    tg["tz_shift"] = tz_shift
    tg["early_body_clock"] = early
    tg["off_bye"] = (tg["rest"] >= 13).astype(float).where(tg["rest"].notna())
    tg["short_week"] = (tg["rest"] <= 5).astype(float).where(tg["rest"].notna())
    return tg


# ---------------------------------------------------------------------------
# Game-level matchup table
# ---------------------------------------------------------------------------

#: Team-level columns carried into the game row as home_* / away_*.
TEAM_FEATURE_COLS = (
    [f"off_{m}_pre" for m in METRICS] + [f"def_{m}_pre" for m in METRICS]
    + ["off_points_pre", "def_points_pre", "margin_pre", "passer_rating_diff_pre",
       "off_epa_adj_pre", "def_epa_adj_pre", "net_epa_adj_pre",
       "net_epa_adj_r3", "net_epa_adj_r5", "net_epa_adj_r8",
       "off_epa_r3", "off_epa_r5", "off_epa_r8", "def_epa_r3", "def_epa_r5", "def_epa_r8",
       "games_pre", "start_qb_id", "start_qb_name", "qb_rating", "qb_career_db", "qb_changed",
       "coach_pct", "coach_games", "team_hfa", "league_hfa",
       "off_bye", "short_week", "travel_miles", "tz_shift",
       "early_body_clock", "consec_road"]
)

TEAM_STRENGTH_FEATURES = [  # layer 1 (home minus away)
    "d_net_epa_adj", "d_off_epa_adj", "d_def_epa_adj",
    "d_off_success", "d_def_success", "d_off_ypp", "d_def_ypp",
    "d_margin", "d_off_scoring_pct", "d_def_scoring_pct",
    "d_off_to_rate", "d_def_to_rate", "d_passer_rating_diff",
    "d_off_explosive", "d_def_explosive", "d_off_rz_td", "d_def_rz_td",
    "d_form_r3", "d_form_r8",
]
MATCHUP_FEATURES = [  # layer 2
    "pass_matchup_edge", "rush_matchup_edge", "los_pass_edge", "los_run_edge",
    "d_qb_rating", "home_qb_changed", "away_qb_changed",
]
SITUATIONAL_FEATURES = [  # layer 3 -- candidates
    "neutral", "home_team_hfa", "div_game", "rest_diff", "home_off_bye", "away_off_bye",
    "home_short_week", "away_short_week", "away_travel_miles", "away_tz_shift",
    "away_early_body_clock", "away_consec_road", "dome", "turf", "altitude",
    "d_coach_pct",
]
#: Situational features that lowered walk-forward log loss (2018-2026, logistic
#: regression) when added one at a time to layers 1+2 -- see the notebook's
#: ablation section. ``neutral`` is kept regardless so neutral-site games get no
#: home edge. Chosen on the backtest window itself, so re-check as seasons accrue.
SELECTED_SITUATIONAL = ["neutral", "rest_diff", "home_off_bye", "dome", "altitude", "d_coach_pct"]

CANDIDATE_FEATURES = TEAM_STRENGTH_FEATURES + MATCHUP_FEATURES + SITUATIONAL_FEATURES
WIN_FEATURES = TEAM_STRENGTH_FEATURES + MATCHUP_FEATURES + SELECTED_SITUATIONAL

TOTAL_FEATURES = [
    "sum_off_ppp", "sum_def_ppp", "sum_plays", "sum_pace", "sum_explosive",
    "sum_off_epa", "sum_def_epa", "sum_points", "sum_rz_td", "sum_scoring_pct",
    "dome", "neutral", "altitude",
]

WEATHER_FEATURES = ["wind", "temp", "wind_15plus"]


def build_games(sched: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """One row per game: targets, market lines, home_/away_ team features, matchup features."""
    cols = [c for c in TEAM_FEATURE_COLS if c in tg.columns]
    h = tg[tg["is_home"] == 1][["game_id"] + cols].set_index("game_id").add_prefix("home_")
    a = tg[tg["is_home"] == 0][["game_id"] + cols].set_index("game_id").add_prefix("away_")
    g = sched.join(h, on="game_id").join(a, on="game_id")

    H = lambda c: g[f"home_{c}"]  # noqa: E731
    A = lambda c: g[f"away_{c}"]  # noqa: E731

    g["home_win"] = np.where(g["result"] > 0, 1.0, np.where(g["result"] < 0, 0.0, np.nan))
    g["margin"] = g["result"]

    for c in ["net_epa_adj", "off_epa_adj", "def_epa_adj", "off_success", "def_success",
              "off_ypp", "def_ypp", "margin", "off_scoring_pct", "def_scoring_pct",
              "off_to_rate", "def_to_rate", "passer_rating_diff", "off_explosive",
              "def_explosive", "off_rz_td", "def_rz_td"]:
        g[f"d_{c}"] = H(f"{c}_pre") - A(f"{c}_pre")
    g["d_form_r3"] = H("net_epa_adj_r3") - A("net_epa_adj_r3")
    g["d_form_r8"] = H("net_epa_adj_r8") - A("net_epa_adj_r8")

    # Unit-vs-unit matchups: + favours home.
    g["pass_matchup_edge"] = ((H("off_pass_epa_pre") + A("def_pass_epa_pre"))
                              - (A("off_pass_epa_pre") + H("def_pass_epa_pre")))
    g["rush_matchup_edge"] = ((H("off_rush_epa_pre") + A("def_rush_epa_pre"))
                              - (A("off_rush_epa_pre") + H("def_rush_epa_pre")))
    # Line of scrimmage (spec 4.3): expected pressure each QB faces.
    home_qb_pressure = (H("off_pressure_rate_pre") + A("def_pressure_rate_pre")) / 2
    away_qb_pressure = (A("off_pressure_rate_pre") + H("def_pressure_rate_pre")) / 2
    g["home_exp_pressure"], g["away_exp_pressure"] = home_qb_pressure, away_qb_pressure
    g["los_pass_edge"] = away_qb_pressure - home_qb_pressure
    g["los_run_edge"] = g["rush_matchup_edge"]
    g["d_qb_rating"] = H("qb_rating") - A("qb_rating")
    g["home_qb_changed"], g["away_qb_changed"] = H("qb_changed"), A("qb_changed")

    g["home_team_hfa"] = np.where(g["neutral"] == 1, 0.0, H("team_hfa"))
    g["rest_diff"] = g["home_rest"] - g["away_rest"]
    g["dome"] = g["roof"].isin(["dome", "closed"]).astype(int)
    g["turf"] = (~g["surface"].fillna("").str.strip().isin(["grass", ""])).astype(float).where(
        g["surface"].fillna("").str.strip().ne(""))
    g["altitude"] = ((g["home_team"] == "DEN") & (g["neutral"] == 0)).astype(int)
    g["d_coach_pct"] = H("coach_pct") - A("coach_pct")

    # Totals (spec 3.2)
    g["sum_off_ppp"] = H("off_ppp_pre") + A("off_ppp_pre")
    g["sum_def_ppp"] = H("def_ppp_pre") + A("def_ppp_pre")
    g["sum_plays"] = H("off_plays_pre") + A("off_plays_pre")
    g["sum_pace"] = H("off_pace_pre") + A("off_pace_pre")
    g["sum_explosive"] = (H("off_explosive_pre") + A("off_explosive_pre")
                          + H("def_explosive_pre") + A("def_explosive_pre"))
    g["sum_off_epa"] = H("off_epa_pre") + A("off_epa_pre")
    g["sum_def_epa"] = H("def_epa_pre") + A("def_epa_pre")
    g["sum_points"] = (H("off_points_pre") + A("off_points_pre")
                       + H("def_points_pre") + A("def_points_pre")) / 2
    g["sum_rz_td"] = H("off_rz_td_pre") + A("off_rz_td_pre")
    g["sum_scoring_pct"] = H("off_scoring_pct_pre") + A("off_scoring_pct_pre")

    # Weather -- nflverse temp/wind are game-day observations, not archived
    # forecasts, so they're off by default (spec 2 data-integrity rule).
    indoor = g["dome"] == 1
    g["wind"] = g["wind"].where(~indoor, 0.0)
    g["temp"] = g["temp"].where(~indoor, 70.0)
    g["wind_15plus"] = (g["wind"] >= 15).astype(float).where(g["wind"].notna())

    # Market (comparison only, never a feature)
    ph, pa = american_to_prob(g["home_moneyline"]), american_to_prob(g["away_moneyline"])
    g["mkt_home_prob"], g["mkt_away_prob"] = no_vig(ph, pa)
    g["mkt_overround"] = ph + pa - 1
    return g


def build_feature_table(sched: pd.DataFrame, pbp: pd.DataFrame, first_season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """End-to-end: schedule + pbp -> (team-game table, game table)."""
    s = sched[sched["season"] >= first_season]
    off = offense_game_metrics(pbp)
    tg = build_team_games(s, off)
    metric_cols = ([f"off_{m}" for m in METRICS] + [f"def_{m}" for m in METRICS]
                   + ["off_points", "def_points", "margin", "passer_rating_diff"])
    pre = pregame_blend(tg, metric_cols, roll_cols=("off_epa", "def_epa"))
    tg = pd.concat([tg, pre], axis=1)
    tg = add_opponent_adjusted_epa(tg)
    tg = add_qb_features(tg, qb_game_table(pbp))
    tg = tg.merge(coach_features(sched), on=["game_id", "team"], how="left")
    tg = tg.merge(team_hfa_features(sched), on=["game_id", "team"], how="left")
    tg = add_schedule_context(tg)
    games = build_games(s.copy(), tg)
    return tg, games


# ---------------------------------------------------------------------------
# Models (spec 8)
# ---------------------------------------------------------------------------


def make_classifiers(seed: int = 7, only=None) -> dict:
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def imp():
        return SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)

    models = {
        "Logistic Regression": make_pipeline(imp(), StandardScaler(),
                                             LogisticRegression(C=0.05, max_iter=5000)),
        "Random Forest": make_pipeline(imp(), RandomForestClassifier(
            n_estimators=400, min_samples_leaf=30, max_features=0.3, n_jobs=-1, random_state=seed)),
        "Gradient Boosting": make_pipeline(imp(), GradientBoostingClassifier(
            n_estimators=250, learning_rate=0.02, max_depth=2, subsample=0.8, random_state=seed)),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.02, max_depth=2, subsample=0.8,
            colsample_bytree=0.7, min_child_weight=20, reg_lambda=5.0,
            eval_metric="logloss", random_state=seed, n_jobs=4)
    except Exception as exc:  # libomp missing etc.
        warnings.warn(f"XGBoost unavailable ({exc}); continuing without it.", stacklevel=2)
    if only is not None:
        models = {k: v for k, v in models.items() if k in only}
    return models


def make_regressor():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                         StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3.5, 20)))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_ensemble_weights(P: np.ndarray, y: np.ndarray, shrink: float = 0.5) -> np.ndarray:
    """Simplex weights minimising validation log loss, shrunk ``shrink`` of
    the way toward equal weights (one season of validation is ~270 games, so
    the raw optimum swings from year to year)."""
    from scipy.optimize import minimize

    def loss(theta):
        w = np.exp(theta - theta.max()); w /= w.sum()
        p = np.clip(P @ w, 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    res = minimize(loss, np.zeros(P.shape[1]), method="Nelder-Mead",
                   options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-7})
    w = np.exp(res.x - res.x.max())
    w = w / w.sum()
    return (1 - shrink) * w + shrink / len(w)


@dataclass
class FittedModel:
    features: list
    classifiers: dict
    weights: np.ndarray
    calibrator: object
    margin_model: object
    total_model: object
    total_features: list
    train_seasons: tuple
    cal_seasons: tuple
    use_calibration: bool = False
    extra: dict = field(default_factory=dict)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        P = []
        for name, model in self.classifiers.items():
            p = model.predict_proba(X[self.features])[:, 1]
            out[f"p_{name}"] = p
            P.append(p)
        ens = np.column_stack(P) @ self.weights
        out["p_ensemble_raw"] = ens
        out["p_calibrated"] = self.calibrator.predict_proba(_logit(ens).reshape(-1, 1))[:, 1]
        out["p_home"] = out["p_calibrated"] if self.use_calibration else ens
        out["pred_margin"] = self.margin_model.predict(X[self.features])
        out["pred_total"] = self.total_model.predict(X[self.total_features])
        return out


def fit_model(train: pd.DataFrame, cal: pd.DataFrame, features: list, total_features: list,
              seed: int = 7, only=None, calibrate: bool = False) -> FittedModel:
    """Fit base learners on ``train``; learn ensemble weights + Platt scaling on
    ``cal`` (a later, held-out period); then refit base learners on train+cal.

    The Platt calibrator is always fitted (``p_calibrated``); ``calibrate``
    decides whether it drives ``p_home``. In the 2018-2026 backtest the
    weighted ensemble was already well calibrated and one season of Platt
    fitting added noise, hence off by default.
    """
    from sklearn.linear_model import LogisticRegression

    tr = train.dropna(subset=["home_win"])
    ca = cal.dropna(subset=["home_win"])
    stage1 = make_classifiers(seed, only)
    P = []
    for model in stage1.values():
        model.fit(tr[features], tr["home_win"])
        P.append(model.predict_proba(ca[features])[:, 1])
    P = np.column_stack(P)
    weights = fit_ensemble_weights(P, ca["home_win"].to_numpy())
    calibrator = LogisticRegression(C=1e6).fit(_logit(P @ weights).reshape(-1, 1), ca["home_win"])

    full = pd.concat([tr, ca])
    final = make_classifiers(seed, only)
    for model in final.values():
        model.fit(full[features], full["home_win"])
    full_m = pd.concat([train, cal]).dropna(subset=["margin"])
    margin_model = make_regressor().fit(full_m[features], full_m["margin"])
    total_model = make_regressor().fit(full_m[total_features], full_m["total"])
    return FittedModel(features, final, weights, calibrator, margin_model, total_model,
                       total_features, tuple(sorted(full["season"].unique())),
                       tuple(sorted(ca["season"].unique())), calibrate)


def walk_forward(games: pd.DataFrame, features: list, total_features: list,
                 test_seasons, first_train_season: int, only=None,
                 calibrate: bool = False) -> tuple[pd.DataFrame, dict]:
    """Season-level walk-forward backtest.

    For test season S: base models train on [first_train_season, S-2], the
    ensemble weights and calibration learn on S-1, then everything is refit on
    [first, S-1] and scores S. Features themselves are already point-in-time,
    so S's week-12 row only knows weeks 1-11 of S.
    """
    played = games[games["played"]]
    preds, fits = [], {}
    for S in test_seasons:
        train = played[(played["season"] >= first_train_season) & (played["season"] <= S - 2)]
        cal = played[played["season"] == S - 1]
        test = played[played["season"] == S]
        if train.empty or cal.empty or test.empty:
            continue
        fm = fit_model(train, cal, features, total_features, only=only, calibrate=calibrate)
        p = fm.predict(test)
        preds.append(pd.concat([test, p], axis=1))
        fits[S] = fm
    return pd.concat(preds), fits


# ---------------------------------------------------------------------------
# Evaluation (spec 9)
# ---------------------------------------------------------------------------


def prob_metrics(y, p) -> dict:
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    mask = ~(np.isnan(y) | np.isnan(p))
    y, p = y[mask], p[mask]
    return {
        "n": int(mask.sum()),
        "accuracy": float(np.mean((p >= 0.5) == (y == 1))),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
    }


def margin_metrics(actual, pred) -> dict:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    m = ~(np.isnan(a) | np.isnan(p))
    err = a[m] - p[m]
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2)))}


# ---------------------------------------------------------------------------
# Explanations (spec 11.3)
# ---------------------------------------------------------------------------

FEATURE_LABELS = {
    "d_net_epa_adj": "Schedule-adjusted net EPA/play",
    "d_off_epa_adj": "Schedule-adjusted offensive EPA/play",
    "d_def_epa_adj": "Schedule-adjusted defensive EPA/play allowed",
    "d_off_success": "Offensive success rate", "d_def_success": "Defensive success rate allowed",
    "d_off_ypp": "Offensive yards/play", "d_def_ypp": "Defensive yards/play allowed",
    "d_margin": "Points-per-game differential",
    "d_off_scoring_pct": "Offensive scoring-drive %", "d_def_scoring_pct": "Scoring-drive % allowed",
    "d_off_to_rate": "Offensive turnover rate", "d_def_to_rate": "Takeaway rate",
    "d_passer_rating_diff": "Passer rating differential",
    "d_off_explosive": "Explosive-play rate", "d_def_explosive": "Explosive plays allowed",
    "d_off_rz_td": "Red-zone TD %", "d_def_rz_td": "Red-zone TD % allowed",
    "d_form_r3": "Recent form (last 3, adj. net EPA)", "d_form_r8": "Form (last 8, adj. net EPA)",
    "pass_matchup_edge": "Pass offense vs pass defense", "rush_matchup_edge": "Run offense vs run defense",
    "los_pass_edge": "Pass-rush vs pass-pro (pressure)", "los_run_edge": "Run blocking vs run defense",
    "d_qb_rating": "Starting QB quality (career EPA/dropback)",
    "home_qb_changed": "Home QB change", "away_qb_changed": "Away QB change",
    "neutral": "Neutral site", "home_team_hfa": "Home-field advantage", "div_game": "Divisional game",
    "rest_diff": "Rest differential", "home_off_bye": "Home off bye", "away_off_bye": "Away off bye",
    "home_short_week": "Home short week", "away_short_week": "Away short week",
    "away_travel_miles": "Away travel distance", "away_tz_shift": "Away time-zone change",
    "away_early_body_clock": "Away early body-clock kickoff", "away_consec_road": "Away consecutive road games",
    "dome": "Dome", "turf": "Artificial turf", "altitude": "Altitude (Denver)",
    "d_coach_pct": "Head coach career win %",
    "wind": "Wind", "temp": "Temperature", "wind_15plus": "Wind 15+ mph",
}


def logistic_contributions(fm: FittedModel, X: pd.DataFrame) -> pd.DataFrame:
    """Per-game, per-feature log-odds contributions toward the HOME team from
    the logistic model (standardised value x coefficient)."""
    pipe = fm.classifiers["Logistic Regression"]
    imp, scaler, clf = pipe.steps[0][1], pipe.steps[1][1], pipe.steps[2][1]
    Z = scaler.transform(imp.transform(X[fm.features]))
    k = len(fm.features)
    contrib = Z[:, :k] * clf.coef_[0][:k]
    return pd.DataFrame(contrib, index=X.index, columns=fm.features)


def top_factors(contrib_row: pd.Series, home: str, away: str, n: int = 3) -> list[str]:
    s = contrib_row.reindex(contrib_row.abs().sort_values(ascending=False).index)[:n]
    out = []
    for feat, val in s.items():
        team = home if val > 0 else away
        out.append(f"{FEATURE_LABELS.get(feat, feat)} -> {team} ({val:+.2f} log-odds)")
    return out
