"""DraftKings NFL Showdown: prime-time slate history and hindsight-optimal lineups.

Showdown is a single-game format: one Captain (CPT) and five FLEX players
under a $50,000 cap. The Captain scores 1.5x points and costs 1.5x salary,
and the lineup must include at least one player from each team.

For every Thursday, Sunday and Monday night regular-season game this module

1. finds the historical DraftKings Showdown draft group and its salaries,
2. scores every player in it from nflverse stat lines (QB/RB/WR/TE via
   :func:`gridiron.scoring.dk_points`, plus kickers and DSTs here), and
3. solves for the top-N highest-scoring legal lineups -- a small integer
   program, run with SciPy's bundled HiGHS solver.

These are *hindsight-optimal* lineups -- the best that could have been
built with the real salaries once the real scores were known -- not the
lineups people actually entered. DraftKings publishes no contest-result
archive.

Salaries come from DraftKings' public draft-group API. It has no search by
date, so draft-group IDs are discovered by probing (see
:meth:`DraftKingsClient.find_showdown_groups`) and every response is cached
on disk; only the first run is slow.
"""

from __future__ import annotations

import json
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .teams import normalize_team

SALARY_CAP = 50_000
CPT_MULTIPLIER = 1.5
FLEX_SLOTS = 5

#: DraftKings ``contestTypeId`` for NFL "Showdown Captain Mode".
SHOWDOWN_CONTEST_TYPE_ID = 96

DK_API = "https://api.draftkings.com/draftgroups/v1"
DEFAULT_CACHE_DIR = Path("data/cache/dk")

#: Night-game windows that get their own national TV slot.
PRIMETIME_SLOTS = {"Thursday": "TNF", "Sunday": "SNF", "Monday": "MNF"}
#: Earliest Eastern kickoff that counts as a night game. Early MNF
#: doubleheader games start at 7:15 PM ET; Sunday afternoons end by 4:25.
PRIMETIME_EARLIEST_KICKOFF = "19:00"


# ---------------------------------------------------------------------------
# Prime-time games
# ---------------------------------------------------------------------------


def primetime_games(schedule: pd.DataFrame, played_only: bool = True) -> pd.DataFrame:
    """Regular-season Thursday, Sunday and Monday night games, with results and lines.

    ``schedule`` is nflverse's schedule (:func:`gridiron.sources.load_schedule`).
    Saturday, holiday (Wednesday/Friday) and playoff games are excluded.

    Vegas columns are closing lines; nflverse's ``spread_line`` is positive
    when the *home* team is favoured.
    """
    df = schedule[
        schedule["game_type"].eq("REG")
        & schedule["weekday"].isin(PRIMETIME_SLOTS)
        & (schedule["gametime"].astype(str) >= PRIMETIME_EARLIEST_KICKOFF)
    ].copy()
    if played_only:
        df = df[df["home_score"].notna() & df["away_score"].notna()]

    df["slot"] = df["weekday"].map(PRIMETIME_SLOTS)
    df["kickoff_utc"] = (
        pd.to_datetime(df["gameday"].astype(str) + " " + df["gametime"].astype(str))
        .dt.tz_localize("America/New_York")
        .dt.tz_convert("UTC")
    )
    df["matchup"] = df["away_team"] + " @ " + df["home_team"]

    away, home = df["away_score"], df["home_score"]
    margin = home - away
    df["final_score"] = [
        f"{a} {int(x)} - {h} {int(y)}" if pd.notna(x) else ""
        for a, x, h, y in zip(df["away_team"], away, df["home_team"], home)
    ]
    df["winner"] = np.select([margin > 0, margin < 0], [df["home_team"], df["away_team"]], "TIE")
    df["actual_total"] = away + home

    spread, total = df["spread_line"], df["total_line"]
    df["favorite"] = np.select([spread > 0, spread < 0], [df["home_team"], df["away_team"]], "PK")
    df["home_implied"] = total / 2 + spread / 2
    df["away_implied"] = total / 2 - spread / 2
    # Favourite covers when it wins by more than the spread.
    fav_margin = np.where(spread >= 0, margin, -margin)
    df["ats_result"] = np.select(
        [spread.isna() | margin.isna(), fav_margin > spread.abs(), fav_margin < spread.abs()],
        ["", "Fav covered", "Dog covered"],
        "Push",
    )
    df["ou_result"] = np.select(
        [total.isna() | df["actual_total"].isna(), df["actual_total"] > total, df["actual_total"] < total],
        ["", "Over", "Under"],
        "Push",
    )

    keep = [
        "game_id", "season", "week", "slot", "gameday", "gametime", "kickoff_utc",
        "away_team", "home_team", "matchup", "away_score", "home_score", "final_score",
        "winner", "actual_total", "spread_line", "total_line", "favorite",
        "away_implied", "home_implied", "ats_result", "ou_result",
    ]
    return df[keep].sort_values("kickoff_utc", ignore_index=True)


# ---------------------------------------------------------------------------
# DraftKings draft-group API
# ---------------------------------------------------------------------------


class DraftKingsClient:
    """Cached, throttled reader for DraftKings' public draft-group endpoints.

    ``GET {DK_API}/{id}`` describes a draft group (sport, contest type, games,
    start time). ``GET {DK_API}/draftgroups/{id}/draftables`` lists its
    players; in Showdown every player appears twice, once per roster slot,
    with the Captain row at 1.5x salary.

    The API sits behind Akamai bot protection. Plain ``requests`` gets
    through; a spoofed browser User-Agent does not. Requests are spaced by
    ``min_interval`` seconds and retried with backoff when blocked.
    """

    def __init__(
        self,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        min_interval: float = 0.12,
        workers: int = 4,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "draftables").mkdir(exist_ok=True)
        self.min_interval = min_interval
        self.workers = workers
        self.requests_made = 0
        self._local = threading.local()
        self._lock = threading.Lock()
        self._next_slot = 0.0
        self._meta_path = self.cache_dir / "draftgroup_meta.json"
        self._meta: dict[str, dict | None] = (
            json.loads(self._meta_path.read_text()) if self._meta_path.exists() else {}
        )
        self._meta_dirty = 0

    # -- transport -----------------------------------------------------------

    def _session(self):
        """One ``requests.Session`` per thread; sessions are not thread-safe."""
        if not hasattr(self._local, "session"):
            import requests

            self._local.session = requests.Session()
        return self._local.session

    def _throttle(self) -> None:
        """Space requests across all threads by at least ``min_interval``."""
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.min_interval
            self.requests_made += 1
        if slot > now:
            time.sleep(slot - now)

    def _get(self, url: str) -> dict | None:
        """GET JSON; ``None`` on a genuine 404, exception if persistently blocked."""
        for attempt in range(6):
            self._throttle()
            try:
                resp = self._session().get(url, timeout=20)
            except Exception:  # network blip: back off and retry
                time.sleep(2 ** attempt)
                continue
            if resp.status_code == 404:
                return None
            if resp.ok and resp.headers.get("content-type", "").startswith("application/json"):
                return resp.json()
            # Akamai answers a block with an HTML "Access Denied" page.
            time.sleep(2 ** attempt)
        raise RuntimeError(f"DraftKings API kept refusing {url}; try again later.")

    # -- draft-group metadata -----------------------------------------------

    def group_meta(self, group_id: int) -> dict | None:
        """Compact description of a draft group, or ``None`` if it does not exist."""
        key = str(group_id)
        if key in self._meta:
            return self._meta[key]
        raw = self._get(f"{DK_API}/{group_id}")
        meta = None
        if raw and "draftGroup" in raw:
            dg = raw["draftGroup"]
            ct = dg.get("contestType", {})
            meta = {
                "sport": ct.get("sport"),
                "contest_type_id": ct.get("contestTypeId"),
                "start": dg.get("minStartTime"),
                "games": [g.get("description") for g in dg.get("games", [])],
            }
        with self._lock:
            self._meta[key] = meta
            self._meta_dirty += 1
            if self._meta_dirty >= 200:
                self._flush_locked()
        return meta

    def prefetch(self, group_ids, progress: bool = False) -> None:
        """Fetch metadata for many draft groups in parallel, skipping cached ones."""
        todo = [g for g in group_ids if str(g) not in self._meta]
        if not todo:
            return
        if progress:
            print(f"  fetching {len(todo):,} DraftKings draft-group headers ...", flush=True)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for done, _ in enumerate(pool.map(self.group_meta, todo), start=1):
                if progress and done % 1000 == 0:
                    print(f"    {done:,}/{len(todo):,}", flush=True)
        self.flush()

    def cached_meta(self) -> dict[int, dict]:
        """Every existing draft group seen so far, keyed by integer ID."""
        return {int(k): v for k, v in self._meta.items() if v}

    # -- discovery -----------------------------------------------------------

    def _creation_estimate(self, group_id: int) -> pd.Timestamp | None:
        """Approximate when ``group_id`` was created, or ``None`` past the newest ID.

        A draft group can only be created *before* its games start, so the
        earliest start among a few neighbouring groups is a tight upper
        bound on when that stretch of IDs was issued. Groups for far-off
        events (a golf major, a season opener) only ever push it later,
        which errs towards scanning a little more, never less.
        """
        starts = []
        for gid in range(group_id, group_id + 40):
            meta = self.group_meta(gid)
            if meta and meta.get("start"):
                starts.append(pd.Timestamp(meta["start"]))
                if len(starts) == 5:
                    break
        return min(starts) if starts else None

    def id_at(self, when: pd.Timestamp, lo: int = 90_000, hi: int = 400_000) -> int:
        """Smallest draft-group ID created at or after ``when`` (binary search)."""
        when = pd.Timestamp(when).tz_convert("UTC") if pd.Timestamp(when).tzinfo else pd.Timestamp(when, tz="UTC")
        while hi - lo > 40:
            mid = (lo + hi) // 2
            created = self._creation_estimate(mid)
            if created is None or created >= when:
                hi = mid
            else:
                lo = mid
        return lo

    def find_showdown_groups(
        self,
        games: pd.DataFrame,
        lead_days: int = 21,
        extended_lead_days: int = 45,
        trail_days: int = 3,
        progress: bool = True,
    ) -> pd.DataFrame:
        """Map each game to its DraftKings Showdown draft group.

        ``games`` needs ``game_id``, ``season``, ``away_team``, ``home_team``
        and ``kickoff_utc`` (as produced by :func:`primetime_games`).

        Every draft-group ID issued from ``lead_days`` before a season's
        first game to ``trail_days`` after its last kickoff is read. A dense
        scan is deliberate: Sunday/Monday Showdowns arrive in one contiguous
        weekly block, but Thursday games are often created on their own,
        days earlier, with no NFL neighbours a strided scan could latch onto.

        The trailing pad matters because :meth:`id_at` estimates when an ID
        was issued from the start times of nearby groups, which runs late --
        so the ID it returns for a kickoff can fall short of a batch issued
        just before it. Anything still unmatched (typically a season opener,
        released weeks early) gets a deeper pass back to
        ``extended_lead_days`` and forward to twice ``trail_days``.

        Returns ``game_id``, ``draft_group_id`` (``<NA>`` when not found) and
        ``alt_group_ids`` (other Showdown groups for the same game).
        """
        for season, chunk in games.groupby("season"):
            first, last = chunk["kickoff_utc"].min(), chunk["kickoff_utc"].max()
            start = self.id_at(first - pd.Timedelta(days=lead_days))
            end = self.id_at(last + pd.Timedelta(days=trail_days)) + 200
            if progress:
                print(f"{season}: scanning draft groups {start:,}-{end:,}", flush=True)
            self.prefetch(range(start, end), progress=progress)

        found = _match_groups(games, self.cached_meta())
        missing = games[found["draft_group_id"].isna().to_numpy()]
        for _, game in missing.iterrows():
            kickoff = game["kickoff_utc"]
            deep_start = self.id_at(kickoff - pd.Timedelta(days=extended_lead_days))
            deep_end = self.id_at(kickoff + pd.Timedelta(days=2 * trail_days)) + 400
            if progress:
                print(f"{game['game_id']}: deeper scan {deep_start:,}-{deep_end:,}", flush=True)
            self.prefetch(range(deep_start, deep_end), progress=progress)
        if len(missing):
            found = _match_groups(games, self.cached_meta())
        self.flush()
        return found


    def flush(self) -> None:
        """Persist the metadata cache."""
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if self._meta_dirty:
            tmp = self._meta_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._meta, separators=(",", ":")))
            tmp.replace(self._meta_path)
            self._meta_dirty = 0

    # -- draftables ----------------------------------------------------------

    def draftables(self, group_id: int) -> pd.DataFrame:
        """One row per player with FLEX and CPT salary, from a Showdown group."""
        path = self.cache_dir / "draftables" / f"{group_id}.json"
        if path.exists():
            payload = json.loads(path.read_text())
        else:
            raw = self._get(f"{DK_API}/draftgroups/{group_id}/draftables")
            if raw is None:
                raise LookupError(f"DraftKings draft group {group_id} has no draftables")
            # The full payload carries images, news and stat blurbs; keep
            # only what the salary table needs.
            payload = {"draftables": [{k: d.get(k) for k in DRAFTABLE_FIELDS} for d in raw.get("draftables", [])]}
            path.write_text(json.dumps(payload, separators=(",", ":")))
        return parse_showdown_draftables(payload)


#: Draftable fields kept in the on-disk cache.
DRAFTABLE_FIELDS = ("playerId", "displayName", "position", "teamAbbreviation", "rosterSlotId", "salary", "status")

DEFAULT_GROUP_MAP = Path("data/showdown_draftgroups.csv")


def resolve_draft_groups(
    games: pd.DataFrame,
    client: DraftKingsClient,
    path: Path | str = DEFAULT_GROUP_MAP,
    progress: bool = True,
) -> pd.DataFrame:
    """``game_id`` -> ``draft_group_id`` for every game, discovering only what is new.

    The map is kept in ``path``. Rows already there win, so a hand-edited
    ``draft_group_id`` is an override; games missing from it (or recorded
    as not found) are looked up with :meth:`DraftKingsClient.find_showdown_groups`
    and appended.
    """
    path = Path(path)
    known = (
        pd.read_csv(path, dtype={"game_id": str, "alt_group_ids": str}).fillna({"alt_group_ids": ""})
        if path.exists()
        else pd.DataFrame(columns=["game_id", "draft_group_id", "alt_group_ids"])
    )
    known["draft_group_id"] = pd.to_numeric(known["draft_group_id"], errors="coerce").astype("Int64")
    known = known[known["draft_group_id"].notna()]

    todo = games[~games["game_id"].isin(known["game_id"])]
    if len(todo):
        found = client.find_showdown_groups(todo, progress=progress)
        known = pd.concat([known, found], ignore_index=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        known.sort_values("game_id").to_csv(path, index=False)

    return games[["game_id"]].merge(known, on="game_id", how="left")


def _match_groups(games: pd.DataFrame, meta: dict[int, dict]) -> pd.DataFrame:
    """Pick the Showdown draft group for each game out of the scanned headers."""
    candidates: dict[tuple[str, str], list[tuple[int, pd.Timestamp]]] = {}
    for gid, m in meta.items():
        if m.get("sport") != "NFL" or m.get("contest_type_id") != SHOWDOWN_CONTEST_TYPE_ID:
            continue
        if len(m.get("games") or []) != 1 or " @ " not in m["games"][0]:
            continue
        away, home = (normalize_team(t) for t in m["games"][0].split(" @ "))
        candidates.setdefault((away, home), []).append((gid, pd.Timestamp(m["start"])))

    rows = []
    for _, g in games.iterrows():
        kickoff = g["kickoff_utc"]
        hits = sorted(
            gid
            for gid, start in candidates.get((g["away_team"], g["home_team"]), [])
            # DK's start can drift from the schedule by minutes; a rematch
            # of the same pairing is never within days.
            if abs(start - kickoff) <= pd.Timedelta(hours=36)
        )
        rows.append(
            {
                "game_id": g["game_id"],
                # The first-issued group carries the original salary release.
                "draft_group_id": hits[0] if hits else pd.NA,
                "alt_group_ids": ",".join(map(str, hits[1:])),
            }
        )
    out = pd.DataFrame(rows)
    out["draft_group_id"] = out["draft_group_id"].astype("Int64")
    return out


def parse_showdown_draftables(payload: dict) -> pd.DataFrame:
    """Collapse a Showdown draftables payload to one row per player.

    Each player is listed once per roster slot. Rather than trust the slot
    IDs (511 = CPT, 512 = FLEX today), the cheaper row is taken as FLEX and
    the dearer as CPT, which is what the slots mean by definition.
    """
    rows = [
        {
            "dk_player_id": d["playerId"],
            "player_name": str(d.get("displayName", "")).strip(),
            "position": str(d.get("position", "")).strip().upper(),
            "team": normalize_team(d.get("teamAbbreviation")),
            "salary": int(d["salary"]),
            "dk_status": d.get("status"),
        }
        for d in payload.get("draftables", [])
    ]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(
            columns=["dk_player_id", "player_name", "position", "team", "salary", "cpt_salary", "dk_status"]
        )
    grouped = df.groupby("dk_player_id", sort=False)
    out = grouped.agg(
        player_name=("player_name", "first"),
        position=("position", "first"),
        team=("team", "first"),
        salary=("salary", "min"),
        cpt_salary=("salary", "max"),
        dk_status=("dk_status", "first"),
    ).reset_index()
    # A player listed only once (rare data glitch) gets the standard CPT price.
    single = grouped.size().to_numpy() == 1
    out.loc[single, "cpt_salary"] = (out.loc[single, "salary"] * CPT_MULTIPLIER).round().astype(int)
    return out.sort_values("salary", ascending=False, ignore_index=True)


# ---------------------------------------------------------------------------
# Kicker and DST scoring
# ---------------------------------------------------------------------------

#: DraftKings kicker scoring: (stat columns, points each).
KICKER_SCORING = (
    (("pat_made",), 1.0),
    (("fg_made_0_19", "fg_made_20_29", "fg_made_30_39"), 3.0),
    (("fg_made_40_49",), 4.0),
    (("fg_made_50_59", "fg_made_60_"), 5.0),
)

#: DraftKings DST points-allowed tiers: (most points allowed, DK points).
POINTS_ALLOWED_TIERS = ((0, 10.0), (6, 7.0), (13, 4.0), (20, 1.0), (27, 0.0), (34, -1.0))
POINTS_ALLOWED_FLOOR = -4.0  # 35+

DST_SACK = 1.0
DST_TAKEAWAY = 2.0  # interception or fumble recovery
DST_TD = 6.0
DST_SAFETY = 2.0
DST_BLOCKED_KICK = 2.0
DST_2PT_RETURN = 2.0

#: Position groups nflverse uses for defensive players.
DEFENSIVE_GROUPS = ("DL", "LB", "DB")


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(0.0, index=df.index)
    return pd.to_numeric(df[col], errors="coerce").fillna(0.0)


def dk_kicker_points(df: pd.DataFrame) -> pd.Series:
    """DraftKings kicker points: PAT 1; FG 0-39 yd 3, 40-49 yd 4, 50+ yd 5."""
    points = pd.Series(0.0, index=df.index)
    for cols, each in KICKER_SCORING:
        for col in cols:
            points += _num(df, col) * each
    return points.rename("kicker_points")


def points_allowed_score(points_allowed: pd.Series | float) -> pd.Series | float:
    """Map points allowed onto DraftKings' DST tier score."""
    def tier(pa: float) -> float:
        for ceiling, score in POINTS_ALLOWED_TIERS:
            if pa <= ceiling:
                return score
        return POINTS_ALLOWED_FLOOR

    if isinstance(points_allowed, pd.Series):
        return points_allowed.map(tier)
    return tier(points_allowed)


def dk_dst_points(team_games: pd.DataFrame) -> pd.Series:
    """DraftKings DST points for each team-game row.

    Expects nflverse ``load_team_stats`` columns plus ``points_allowed`` and
    ``def_fumble_tds`` (fumble-return TDs by defensive players -- nflverse's
    team ``fumble_recovery_tds`` also counts offensive players falling on
    their own fumble in the end zone, which DraftKings does not credit to
    the DST).

    ``points_allowed`` is the opponent's final score. DraftKings only counts
    points scored while the DST is on the field, so a pick-six or return TD
    given up by the offense can leave this one tier low.
    """
    tds = _num(team_games, "def_tds") + _num(team_games, "def_fumble_tds") + _num(team_games, "special_teams_tds")
    blocks = _num(team_games, "def_punt_blocks") + _num(team_games, "def_fg_blocks") + _num(team_games, "def_pat_blocks")
    points = (
        _num(team_games, "def_sacks") * DST_SACK
        + (_num(team_games, "def_interceptions") + _num(team_games, "fumble_recovery_opp")) * DST_TAKEAWAY
        + tds * DST_TD
        + _num(team_games, "def_safeties") * DST_SAFETY
        + blocks * DST_BLOCKED_KICK
        + _num(team_games, "def_2pt_made") * DST_2PT_RETURN
        + points_allowed_score(_num(team_games, "points_allowed"))
    )
    return points.astype(float).rename("dst_points")


# ---------------------------------------------------------------------------
# Actual points for a game's player pool
# ---------------------------------------------------------------------------


def game_player_points(player_stats: pd.DataFrame, game_id: str) -> pd.DataFrame:
    """Every individual stat line from one game with its DK points.

    ``player_stats`` is :func:`gridiron.sources.load_weekly_stats` output
    (which already carries ``dk_points`` for offense); kicker points are
    added here.
    """
    rows = player_stats[player_stats["game_id"] == game_id].copy()
    rows["points"] = rows["dk_points"] + dk_kicker_points(rows)
    return rows


def dst_game_points(team_stats: pd.DataFrame, player_stats: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """``game_id``, ``team``, ``points`` for both DSTs in each game."""
    sides = pd.concat(
        [
            games.assign(team=games["home_team"], points_allowed=games["away_score"]),
            games.assign(team=games["away_team"], points_allowed=games["home_score"]),
        ]
    )[["game_id", "season", "week", "team", "points_allowed"]]

    ts = team_stats.copy()
    ts["team"] = ts["team"].map(normalize_team)
    keys = ["game_id", "team"] if "game_id" in ts.columns else ["season", "week", "team"]
    ts = ts.drop(columns=[c for c in ("game_id", "season", "week") if c in ts.columns and c not in keys])
    merged = sides.merge(ts, on=keys, how="left")

    defenders = player_stats[player_stats["position_group"].isin(DEFENSIVE_GROUPS)]
    fumble_tds = (
        defenders.groupby(["game_id", "team"])["fumble_recovery_tds"].sum().rename("def_fumble_tds").reset_index()
    )
    merged = merged.merge(fumble_tds, on=["game_id", "team"], how="left")
    merged["points"] = dk_dst_points(merged)
    return merged[["game_id", "team", "points"]]


def attach_points(
    pool: pd.DataFrame,
    stat_lines: pd.DataFrame,
    dst_points: pd.DataFrame,
    overrides: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give each DraftKings player in ``pool`` their actual points from ``stat_lines``.

    Matching only ever looks at the ~40 stat lines from this one game, so
    loose keys stay safe. Tiers, each applied only to players and stat
    lines not yet matched, and only where the key is unique on *both*
    sides:

    1. ``overrides`` (DK name -> nflverse ``player_id``), from
       ``data/name_overrides.csv``;
    2. cleaned full name + team (accents folded: "Estimé" = "Estime");
    3. first initial + last name + team ("Cam Ward" = "Cameron Ward");
    4. last name + position + team ("Parker Romo" = "John Parker Romo",
       "Zonovan Knight" = "Bam Knight").

    DSTs match on team. Players with no stat line did not record a stat
    and score 0.

    Returns the pool with ``points`` and ``player_id``, plus stat lines
    worth at least one point at a DK-eligible position that no DK player
    claimed -- either a name that failed to match (add it to the overrides
    file) or a player DraftKings never listed, such as a late signing.
    Defenders' points are not individual DK scores (their TDs count toward
    the DST), so they are never reported.
    """
    out = pool.copy()
    out["player_id"] = pd.NA
    lines = stat_lines.copy()
    lines["team"] = lines["team"].map(normalize_team)
    for df, name_col in ((lines, "player_display_name"), (out, "player_name")):
        df["clean_name"] = df[name_col].map(_clean_ascii)
        df["short_key"] = df["clean_name"].map(_short_key)
        df["last_name"] = df["clean_name"].str.split().str[-1].fillna("")
    lines["match_position"] = lines["position"].map(lambda p: MATCH_POSITION.get(p, p))
    out["match_position"] = out["position"]
    is_dst = out["position"].eq("DST")

    if overrides:
        cleaned = {_clean_ascii(k): v for k, v in overrides.items()}
        out.loc[~is_dst, "player_id"] = out.loc[~is_dst, "clean_name"].map(cleaned)

    for keys in (["clean_name", "team"], ["short_key", "team"], ["last_name", "match_position", "team"]):
        free_lines = lines[~lines["player_id"].isin(set(out["player_id"].dropna()))]
        free_lines = free_lines.drop_duplicates(subset=keys, keep=False)
        pending = out[out["player_id"].isna() & ~is_dst]
        pending = pending[~pending.duplicated(subset=keys, keep=False)]
        hits = pending.reset_index().merge(free_lines[keys + ["player_id"]], on=keys, suffixes=("_x", ""))
        out.loc[hits["index"], "player_id"] = hits["player_id"].to_numpy()

    by_id = lines.drop_duplicates("player_id").set_index("player_id")["points"]
    out["points"] = out["player_id"].map(by_id).astype(float).fillna(0.0)
    dst = dst_points.set_index("team")["points"]
    out.loc[is_dst, "points"] = out.loc[is_dst, "team"].map(dst).fillna(0.0)
    out["points"] = out["points"].round(2)

    claimed = set(out["player_id"].dropna())
    unclaimed = lines[
        ~lines["player_id"].isin(claimed)
        & lines["match_position"].isin(DK_POSITIONS)
        & (lines["points"].abs() >= 1)
    ]
    helper = ["clean_name", "short_key", "last_name", "match_position"]
    return out.drop(columns=helper), unclaimed[["player_id", "player_display_name", "position", "team", "points"]]


#: Positions DraftKings lists as individual players in Showdown.
DK_POSITIONS = ("QB", "RB", "WR", "TE", "K")
#: nflverse positions that DraftKings files under another label.
MATCH_POSITION = {"FB": "RB", "PK": "K"}


def _clean_ascii(name: object) -> str:
    """:func:`gridiron.matching.clean_name` after folding accents to ASCII."""
    from .matching import clean_name

    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    folded = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return clean_name(folded)


def _short_key(name: str) -> str:
    """First initial + last token: 'cameron ward' -> 'c ward', matching 'cam ward'."""
    parts = name.split()
    return f"{parts[0][0]} {parts[-1]}" if len(parts) >= 2 else name


# ---------------------------------------------------------------------------
# Lineup optimiser
# ---------------------------------------------------------------------------


def top_lineups(pool: pd.DataFrame, n: int = 5, cap: int = SALARY_CAP) -> pd.DataFrame:
    """The ``n`` highest-scoring legal Showdown lineups, each a distinct set of six players.

    ``pool`` needs ``player_name``, ``position``, ``team``, ``salary``,
    ``cpt_salary`` and ``points``. Rules: one CPT (1.5x points, CPT salary),
    five FLEX, total salary within ``cap``, at least one player from each
    team.

    Solved as a binary integer program with ``scipy.optimize.milp``. After
    each solve a cut forbids that exact set of six players, so the next
    solve must change at least one player; the solver still picks the best
    Captain within each set.

    Returns one row per player per lineup: ``lineup`` (1 = best), ``slot``
    (CPT/FLEX), the player columns, ``slot_salary`` and ``slot_points``.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp

    pool = pool.reset_index(drop=True)
    m = len(pool)
    teams = pool["team"].dropna().unique()
    if m < FLEX_SLOTS + 1 or len(teams) != 2:
        raise ValueError(f"Showdown pool needs 6+ players from exactly two teams, got {m} players, teams {list(teams)}")

    pts = pool["points"].to_numpy(dtype=float)
    sal = pool["salary"].to_numpy(dtype=float)
    cpt_sal = pool["cpt_salary"].to_numpy(dtype=float)

    # x = [cpt_0..cpt_{m-1}, flex_0..flex_{m-1}]. A vanishing salary term
    # breaks exact-point ties toward the cheaper lineup, so results are
    # reproducible; at 1e-7/$ it can never outweigh 0.01 points.
    c = -np.concatenate([CPT_MULTIPLIER * pts, pts]) + 1e-7 * np.concatenate([cpt_sal, sal])
    eye = np.eye(m)
    rows, lb, ub = [], [], []

    def add(row, lo, hi):
        rows.append(row)
        lb.append(lo)
        ub.append(hi)

    add(np.concatenate([np.ones(m), np.zeros(m)]), 1, 1)  # one captain
    add(np.concatenate([np.zeros(m), np.ones(m)]), FLEX_SLOTS, FLEX_SLOTS)  # five flex
    for i in range(m):  # nobody in both slots
        add(np.concatenate([eye[i], eye[i]]), 0, 1)
    add(np.concatenate([cpt_sal, sal]), 0, cap)
    for team in teams:  # both teams represented
        on = pool["team"].eq(team).to_numpy(dtype=float)
        add(np.concatenate([on, on]), 1, np.inf)

    lineups = []
    for rank in range(1, n + 1):
        result = milp(
            c,
            constraints=LinearConstraint(np.array(rows), lb, ub),
            integrality=np.ones(2 * m),
            bounds=Bounds(0, 1),
            options={"mip_rel_gap": 0},
        )
        if not result.success:
            break
        x = np.round(result.x).astype(int)
        cpt, flex = np.flatnonzero(x[:m]), np.flatnonzero(x[m:])
        chosen = pool.iloc[np.concatenate([cpt, flex])].copy()
        chosen.insert(0, "slot", ["CPT"] + ["FLEX"] * len(flex))
        chosen.insert(0, "lineup", rank)
        chosen["slot_salary"] = np.where(chosen["slot"].eq("CPT"), chosen["cpt_salary"], chosen["salary"])
        chosen["slot_points"] = np.where(chosen["slot"].eq("CPT"), chosen["points"] * CPT_MULTIPLIER, chosen["points"])
        lineups.append(chosen)

        # Forbid this six-player set from coming back under any captain.
        used = np.zeros(m)
        used[cpt] = used[flex] = 1
        add(np.concatenate([used, used]), 0, FLEX_SLOTS)

    if not lineups:
        return pd.DataFrame()
    out = pd.concat(lineups, ignore_index=True)
    # Within a lineup: CPT first, then FLEX by points.
    out["_order"] = out["slot"].eq("FLEX").astype(int)
    out = out.sort_values(["lineup", "_order", "slot_points"], ascending=[True, True, False])
    return out.drop(columns="_order").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Whole-season driver
# ---------------------------------------------------------------------------


def analyze_games(
    games: pd.DataFrame,
    client: DraftKingsClient,
    player_stats: pd.DataFrame,
    team_stats: pd.DataFrame,
    n: int = 5,
    cap: int = SALARY_CAP,
    overrides_path: Path | str | None = "data/name_overrides.csv",
    group_map_path: Path | str = DEFAULT_GROUP_MAP,
    progress: bool = True,
) -> dict[str, pd.DataFrame]:
    """Salaries, actual points and top-``n`` lineups for every game.

    Returns a dict of frames:

    - ``games``: ``games`` plus ``draft_group_id`` and a ``status`` column
      ("ok", "no DK salaries", "no stats yet").
    - ``pools``: every DK player in every analysed game, with salary and points.
    - ``lineups``: long format, one row per player per lineup (see :func:`top_lineups`).
    - ``unmatched``: stat lines worth 1+ point that no DK player claimed.
    """
    groups = resolve_draft_groups(games, client, path=group_map_path, progress=progress)
    games = games.merge(groups, on="game_id", how="left")
    dst = dst_game_points(team_stats, player_stats, games)
    overrides = _load_name_overrides(overrides_path)

    status, pools, lineups, unmatched = [], [], [], []
    for _, game in games.iterrows():
        if pd.isna(game["draft_group_id"]):
            status.append("no DK salaries")
            continue
        lines = game_player_points(player_stats, game["game_id"])
        if lines.empty:
            status.append("no stats yet")
            continue
        pool = _first_nonempty_pool(client, game)
        if pool is None:
            status.append("empty DK pool")
            continue
        pool, missed = attach_points(pool, lines, dst[dst["game_id"] == game["game_id"]], overrides)
        pool = pool.assign(result=result_tags(pool["team"], game["winner"]))
        best = top_lineups(pool, n=n, cap=cap)
        tag = {"game_id": game["game_id"], "matchup": game["matchup"]}
        pools.append(pool.assign(**tag))
        lineups.append(best.assign(**tag))
        unmatched.append(missed.assign(**tag))
        status.append("ok")
        if progress:
            top = best["slot_points"][best["lineup"] == 1].sum() if len(best) else float("nan")
            print(f"  {game['game_id']:<18} {game['final_score']:<18} best lineup {top:6.2f}", flush=True)

    games = games.assign(status=status)
    return {
        "games": games,
        "pools": pd.concat(pools, ignore_index=True) if pools else pd.DataFrame(),
        "lineups": pd.concat(lineups, ignore_index=True) if lineups else pd.DataFrame(),
        "unmatched": pd.concat(unmatched, ignore_index=True) if unmatched else pd.DataFrame(),
    }


def _first_nonempty_pool(client: DraftKingsClient, game: pd.Series) -> pd.DataFrame | None:
    """The game's player pool from its first draft group that actually has players.

    DraftKings occasionally leaves a Showdown group empty (a voided or
    re-issued slate, e.g. 2025 Wk 6 PHI @ NYG), so the alternates found
    during discovery are tried in order.
    """
    alts = str(game.get("alt_group_ids") or "")
    ids = [int(game["draft_group_id"])] + [int(a) for a in alts.split(",") if a.strip().isdigit()]
    teams = [game["away_team"], game["home_team"]]
    for gid in ids:
        pool = client.draftables(gid)
        pool = pool[pool["team"].isin(teams)]
        if len(pool) > FLEX_SLOTS and pool["team"].nunique() == 2:
            return pool
    return None


def _load_name_overrides(path: Path | str | None) -> dict[str, str]:
    """``data/name_overrides.csv`` (dk_name, gsis_id) as a dict, if present."""
    if path is None or not Path(path).exists():
        return {}
    df = pd.read_csv(path, dtype=str).dropna(subset=["dk_name", "gsis_id"])
    return dict(zip(df["dk_name"], df["gsis_id"]))


#: Display order for positions in construction strings and summaries.
POSITION_ORDER = ("QB", "RB", "WR", "TE", "K", "DST")
#: Game-result tags: player's team Won, Lost, or the game was a Tie.
RESULT_ORDER = ("W", "L", "T")


def result_tags(teams: pd.Series, winner: str) -> pd.Series:
    """'W' for players on the winning team, 'L' for the losing team, 'T' after a tie."""
    if winner == "TIE":
        return pd.Series("T", index=teams.index)
    return pd.Series(np.where(teams.eq(winner), "W", "L"), index=teams.index)


def _tag_sort_key(tag: str) -> tuple[int, int]:
    """Order 'POS-R' tags by position, then W before L before T."""
    pos, result = tag.rsplit("-", 1)
    return (POSITION_ORDER.index(pos) if pos in POSITION_ORDER else 99, RESULT_ORDER.index(result))


def lineup_table(lineups: pd.DataFrame, games: pd.DataFrame, pools: pd.DataFrame) -> pd.DataFrame:
    """One row per lineup: captain, five FLEX, totals and construction tags.

    Every player carries a one-letter game result: **W** (their team won),
    **L** (lost) or **T** (tie). FLEX columns read "Name (WR-W KC) 20.8".

    Construction tags:

    - ``cpt_wl``: the captain's W/L.
    - ``wl_split``: players from the winner vs the loser, e.g. "4W-2L" ("tie").
    - ``build``: position + W/L for the whole lineup, e.g.
      "TE-L CPT + QB-L QB-W RB-W WR-W WR-W"; ``flex_build`` is the FLEX half.
    - ``stack``: players per team, larger side first, e.g. "4-2".
    - ``heavy_team``: the team with more players ("even" for 3-3).
    - ``cpt_on_winner`` / ``cpt_on_favorite``: captain's team won / was favoured.
    - ``cpt_salary_rank``: captain's salary rank in the whole pool (1 = priciest).
    - ``n_qb`` / ``has_k`` / ``has_dst``: position usage.
    """
    if lineups.empty:
        return pd.DataFrame()
    info = games.set_index("game_id")
    pools = pools.copy()
    pools["salary_rank"] = pools.groupby("game_id")["salary"].rank(ascending=False, method="min").astype(int)
    rank = pools.set_index(["game_id", "dk_player_id"])["salary_rank"]

    rows = []
    for (game_id, lineup), lu in lineups.groupby(["game_id", "lineup"], sort=False):
        g = info.loc[game_id]
        lu = lu.assign(result=result_tags(lu["team"], g["winner"]))
        lu = lu.assign(tag=lu["position"] + "-" + lu["result"])
        cpt = lu[lu["slot"] == "CPT"].iloc[0]
        flex = lu[lu["slot"] == "FLEX"]
        counts = lu["team"].value_counts()
        wins = int(lu["result"].eq("W").sum())
        flex_build = " ".join(sorted(flex["tag"], key=_tag_sort_key))
        row = {
            "game_id": game_id,
            "season": g["season"],
            "week": g["week"],
            "slot": g["slot"],
            "matchup": g["matchup"],
            "final_score": g["final_score"],
            "lineup": lineup,
            "total_points": round(lu["slot_points"].sum(), 2),
            "salary_used": int(lu["slot_salary"].sum()),
            "cpt": cpt["player_name"],
            "cpt_pos": cpt["position"],
            "cpt_team": cpt["team"],
            "cpt_wl": cpt["result"],
            "cpt_salary": int(cpt["cpt_salary"]),
            "cpt_points": round(cpt["slot_points"], 2),
        }
        for i, (_, f) in enumerate(flex.iterrows(), start=1):
            row[f"flex{i}"] = f"{f['player_name']} ({f['tag']} {f['team']}) {f['points']:.1f}"
        row.update(
            {
                "wl_split": "tie" if g["winner"] == "TIE" else f"{wins}W-{len(lu) - wins}L",
                "build": f"{cpt['tag']} CPT + {flex_build}",
                "flex_build": flex_build,
                "stack": f"{counts.max()}-{counts.min()}",
                "heavy_team": "even" if counts.max() == counts.min() else counts.idxmax(),
                "heavy_team_won": counts.max() != counts.min() and counts.idxmax() == g["winner"],
                "cpt_on_winner": cpt["team"] == g["winner"],
                "cpt_on_favorite": cpt["team"] == g["favorite"],
                "cpt_salary_rank": int(rank.get((game_id, cpt["dk_player_id"]), 0)),
                "n_qb": int(lu["position"].eq("QB").sum()),
                "has_k": bool(lu["position"].eq("K").any()),
                "has_dst": bool(lu["position"].eq("DST").any()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def construction_summary(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """How the optimal lineups were built, for the #1 lineup and for all top-N.

    ``table`` is :func:`lineup_table` output. Each frame has a ``#1 lineup``
    and an ``all top-N`` column (shares are 0-1 fractions). W/L tables:

    - ``cpt_position_by_result``: captain position and side, e.g. "WR-W".
    - ``win_loss_split``: winners vs losers in the lineup, e.g. "4W-2L".
    - ``flex_by_result``: share of lineups with at least one FLEX of that
      position from that side.
    """
    table = table.assign(cpt_tag=table["cpt_pos"] + "-" + table["cpt_wl"])
    scopes = {"#1 lineup": table[table["lineup"] == 1], f"all top {table['lineup'].max()}": table}

    def shares(col: str, order: list | None = None) -> pd.DataFrame:
        out = pd.DataFrame({name: df[col].value_counts(normalize=True) for name, df in scopes.items()}).fillna(0.0)
        if order:
            out = out.reindex([o for o in order if o in out.index])
        else:
            out = out.sort_values(next(iter(scopes)), ascending=False)
        out.index.name = col
        return out

    def rates(exprs: dict[str, str]) -> pd.DataFrame:
        """Share of lineups where each boolean expression holds."""
        return pd.DataFrame(
            {name: {label: float(df.eval(expr).mean()) for label, expr in exprs.items()} for name, df in scopes.items()}
        )

    def rank_bucket(df: pd.DataFrame) -> pd.Series:
        return pd.cut(df["cpt_salary_rank"], [0, 1, 3, 6, 10, np.inf], labels=["1st", "2-3", "4-6", "7-10", "11+"])

    salary_rank = pd.DataFrame(
        {name: rank_bucket(df).value_counts(normalize=True, sort=False) for name, df in scopes.items()}
    )
    salary_rank.index.name = "cpt_salary_rank"

    tags = [f"{pos}-{r}" for pos in POSITION_ORDER for r in RESULT_ORDER]
    flex_by_result = pd.DataFrame(
        {name: {t: float(df["flex_build"].str.split().map(lambda f, t=t: t in f).mean()) for t in tags}
         for name, df in scopes.items()}
    )
    flex_by_result = flex_by_result[flex_by_result.sum(axis=1) > 0]
    flex_by_result.index.name = "FLEX has 1+"

    return {
        "cpt_position": shares("cpt_pos", list(POSITION_ORDER)),
        "cpt_position_by_result": shares("cpt_tag", tags),
        "win_loss_split": shares("wl_split", ["5W-1L", "4W-2L", "3W-3L", "2W-4L", "1W-5L", "tie"]),
        "flex_by_result": flex_by_result,
        "cpt_salary_rank": salary_rank,
        "stack": shares("stack", ["5-1", "4-2", "3-3"]),
        "captain_and_stack": rates({
            "CPT on winning team": "cpt_on_winner",
            "CPT on Vegas favorite": "cpt_on_favorite",
            "Heavier side is the winner": "heavy_team_won",
        }),
        "position_usage": rates({
            "Any QB": "n_qb >= 1",
            "Both QBs": "n_qb == 2",
            "Kicker": "has_k",
            "DST": "has_dst",
        }),
        "salary_used": pd.DataFrame(
            {name: df["salary_used"].describe(percentiles=[0.1, 0.5, 0.9])[["mean", "min", "10%", "50%", "90%", "max"]]
             for name, df in scopes.items()}
        ),
    }
