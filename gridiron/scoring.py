"""DraftKings NFL Classic scoring.

nflverse ships ``fantasy_points_ppr``, but that is plain full-PPR: it has
none of DraftKings' yardage bonuses. For a DFS model the bonuses matter a
lot at the top of the range, so points are recomputed here from raw stats.

DraftKings NFL Classic rules encoded below::

    Passing TD                    +4      Rushing TD               +6
    Passing yard                  +0.04   Rushing yard             +0.1
    300+ passing yards            +3      100+ rushing yards       +3
    Interception thrown           -1
    Reception                     +1      Receiving TD             +6
    Receiving yard                +0.1    100+ receiving yards     +3
    Punt/kick/FG return TD        +6      Fumble lost              -1
    2pt conversion (pass/run/rec) +2      Off. fumble recovery TD  +6
"""

from __future__ import annotations

import pandas as pd

PASSING_YARD_POINTS = 0.04
PASSING_TD_POINTS = 4.0
INTERCEPTION_POINTS = -1.0
PASSING_BONUS_YARDS = 300
RUSHING_YARD_POINTS = 0.1
RUSHING_TD_POINTS = 6.0
RUSHING_BONUS_YARDS = 100
RECEPTION_POINTS = 1.0
RECEIVING_YARD_POINTS = 0.1
RECEIVING_TD_POINTS = 6.0
RECEIVING_BONUS_YARDS = 100
YARDAGE_BONUS_POINTS = 3.0
FUMBLE_LOST_POINTS = -1.0
TWO_POINT_CONVERSION_POINTS = 2.0
RETURN_TD_POINTS = 6.0

#: nflverse ``load_player_stats()`` columns this module reads. Anything
#: missing from a frame is treated as zero, so the function still works on
#: a trimmed-down or older schema.
STAT_COLUMNS = (
    "passing_yards",
    "passing_tds",
    "passing_interceptions",
    "passing_2pt_conversions",
    "rushing_yards",
    "rushing_tds",
    "rushing_2pt_conversions",
    "receptions",
    "receiving_yards",
    "receiving_tds",
    "receiving_2pt_conversions",
    "fumbles_lost_total",
    "special_teams_tds",
    "fumble_recovery_tds",
)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """Fetch a stat column as float, defaulting to zeros when absent."""
    if name not in df.columns:
        return pd.Series(0.0, index=df.index)
    return pd.to_numeric(df[name], errors="coerce").fillna(0.0)


def dk_points(df: pd.DataFrame) -> pd.Series:
    """Compute DraftKings Classic fantasy points for each row of stats."""
    passing_yards = _col(df, "passing_yards")
    rushing_yards = _col(df, "rushing_yards")
    receiving_yards = _col(df, "receiving_yards")

    two_point = (
        _col(df, "passing_2pt_conversions")
        + _col(df, "rushing_2pt_conversions")
        + _col(df, "receiving_2pt_conversions")
    )

    points = (
        passing_yards * PASSING_YARD_POINTS
        + _col(df, "passing_tds") * PASSING_TD_POINTS
        + _col(df, "passing_interceptions") * INTERCEPTION_POINTS
        + (passing_yards >= PASSING_BONUS_YARDS) * YARDAGE_BONUS_POINTS
        + rushing_yards * RUSHING_YARD_POINTS
        + _col(df, "rushing_tds") * RUSHING_TD_POINTS
        + (rushing_yards >= RUSHING_BONUS_YARDS) * YARDAGE_BONUS_POINTS
        + _col(df, "receptions") * RECEPTION_POINTS
        + receiving_yards * RECEIVING_YARD_POINTS
        + _col(df, "receiving_tds") * RECEIVING_TD_POINTS
        + (receiving_yards >= RECEIVING_BONUS_YARDS) * YARDAGE_BONUS_POINTS
        + _col(df, "fumbles_lost_total") * FUMBLE_LOST_POINTS
        + two_point * TWO_POINT_CONVERSION_POINTS
        + _col(df, "special_teams_tds") * RETURN_TD_POINTS
        + _col(df, "fumble_recovery_tds") * RETURN_TD_POINTS
    )
    return points.astype(float).rename("dk_points")
