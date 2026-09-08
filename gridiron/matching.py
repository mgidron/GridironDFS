"""Resolve DraftKings player names to nflverse ``gsis_id``.

nflverse carries crosswalks for ~20 fantasy platforms but *not* DraftKings,
so the join has to go through normalised names. The strategy, in order:

1. an explicit override file, for anything the automation gets wrong;
2. the ffverse ``merge_name`` crosswalk on (name, position);
3. the nflverse master player table, which picks up rookies ffverse lags on.

Anything still unresolved is returned unmatched rather than dropped, so it
shows up in the validation sheet instead of vanishing from the slate.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

SUFFIX_RE = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b\.?$")
PUNCT_RE = re.compile(r"[^a-z0-9 ]")
WS_RE = re.compile(r"\s+")

#: DraftKings position labels that map onto a different nflverse position.
POSITION_ALIASES = {"DST": "DEF", "D": "DEF", "PK": "K", "FB": "RB"}


def clean_name(value: object) -> str:
    """Normalise a player name the same way ffverse's ``merge_name`` does."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).lower().strip()
    text = text.replace(".", "").replace("'", "").replace("`", "")
    text = PUNCT_RE.sub(" ", text)
    text = WS_RE.sub(" ", text).strip()
    # Strip generational suffixes, possibly more than one token deep.
    prev = None
    while prev != text:
        prev = text
        text = SUFFIX_RE.sub("", text).strip()
    return text


def normalize_position(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip().upper()
    return POSITION_ALIASES.get(text, text)


def _load_overrides(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=["clean_name", "gsis_id"])
    df = pd.read_csv(path, dtype=str)
    if not {"dk_name", "gsis_id"} <= set(df.columns):
        raise ValueError(f"{path} must have columns: dk_name, gsis_id")
    df["clean_name"] = df["dk_name"].map(clean_name)
    return df[["clean_name", "gsis_id"]].dropna().drop_duplicates(subset=["clean_name"])


def _unique_lookup(df: pd.DataFrame, keys: list[str], value: str) -> pd.DataFrame:
    """Collapse to rows whose key is unambiguous, so merges stay many-to-one."""
    trimmed = df[keys + [value]].dropna(subset=keys + [value]).drop_duplicates()
    counts = trimmed.groupby(keys, dropna=False)[value].transform("nunique")
    return trimmed[counts == 1].drop_duplicates(subset=keys)


def resolve_players(
    pool: pd.DataFrame,
    player_ids: pd.DataFrame,
    nflverse_players: pd.DataFrame,
    overrides_path: Path | str | None = None,
) -> pd.DataFrame:
    """Attach ``gsis_id`` and ``match_source`` to the DraftKings pool."""
    out = pool.copy()
    out["clean_name"] = out["player_name"].map(clean_name)
    out["match_position"] = out["position"].map(normalize_position)
    out["gsis_id"] = pd.NA
    out["match_source"] = pd.NA

    def _apply(lookup: pd.DataFrame, on: list[str], label: str) -> None:
        """Fill still-missing gsis_ids from a lookup table."""
        pending = out["gsis_id"].isna()
        if not pending.any() or lookup.empty:
            return
        merged = out.loc[pending, on].merge(lookup, on=on, how="left", validate="many_to_one")
        found = merged["gsis_id"].to_numpy()
        idx = out.index[pending]
        out.loc[idx, "gsis_id"] = found
        newly = out.loc[idx, "gsis_id"].notna()
        out.loc[idx[newly], "match_source"] = label

    # 1. Manual overrides win outright.
    if overrides_path is not None:
        overrides = _load_overrides(overrides_path)
        if not overrides.empty:
            _apply(overrides, ["clean_name"], "override")

    # 2. ffverse crosswalk. Team first, because names like "Kyle Williams"
    #    are ambiguous league-wide but unique once the team is pinned.
    ids = player_ids.copy()
    ids["clean_name"] = ids["merge_name"].map(clean_name)
    ids["match_position"] = ids["position"].map(normalize_position)
    _apply(
        _unique_lookup(ids, ["clean_name", "match_position", "team"], "gsis_id"),
        ["clean_name", "match_position", "team"],
        "ff_playerids:name+pos+team",
    )
    _apply(
        _unique_lookup(ids, ["clean_name", "match_position"], "gsis_id"),
        ["clean_name", "match_position"],
        "ff_playerids:name+pos",
    )
    _apply(_unique_lookup(ids, ["clean_name"], "gsis_id"), ["clean_name"], "ff_playerids:name")

    # 3. nflverse master table, for players ffverse has not picked up yet.
    players = nflverse_players.copy()
    players["clean_name"] = players["display_name"].map(clean_name)
    players["match_position"] = players["position"].map(normalize_position)
    if "last_season" in players.columns:  # prefer currently-active players
        players = players.sort_values("last_season", ascending=False)
    if "latest_team" in players.columns:
        players["team"] = players["latest_team"]
        _apply(
            _unique_lookup(players, ["clean_name", "match_position", "team"], "gsis_id"),
            ["clean_name", "match_position", "team"],
            "nflverse_players:name+pos+team",
        )
    _apply(
        _unique_lookup(players, ["clean_name", "match_position"], "gsis_id"),
        ["clean_name", "match_position"],
        "nflverse_players:name+pos",
    )
    _apply(_unique_lookup(players, ["clean_name"], "gsis_id"), ["clean_name"], "nflverse_players:name")

    return out


def match_rate(pool: pd.DataFrame) -> float:
    """Share of the pool that resolved to a gsis_id, as a 0-1 fraction."""
    if pool.empty:
        return 0.0
    return float(pool["gsis_id"].notna().mean())
