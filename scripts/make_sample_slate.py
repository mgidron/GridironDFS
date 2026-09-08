"""Generate a SYNTHETIC DraftKings salary file for smoke-testing.

The salaries produced here are **made up** -- they are derived from prior-season
scoring, not from DraftKings. Use this only to exercise the pipeline end to end
before a real slate is available. For actual projections, export the real file
from DraftKings (Contest -> Export to CSV) and save it as ``data/DKSalaries.csv``.

Usage::

    python scripts/make_sample_slate.py --season 2026 --week 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gridiron.sources import load_schedule, load_weekly_stats  # noqa: E402

#: Roughly how deep a DraftKings slate goes at each position, per team.
DEPTH = {"QB": 2, "RB": 4, "WR": 6, "TE": 3}

#: Reverse of gridiron.teams -- DraftKings spells the Rams "LAR".
TO_DRAFTKINGS = {"LA": "LAR"}


def synthetic_salary(points_per_game: float) -> int:
    """A plausible salary curve: $3,000 floor, ~$250 per projected point."""
    raw = 3000 + points_per_game * 250
    return int(min(max(round(raw / 100) * 100, 3000), 9500))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--week", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("data/DKSalaries.csv"))
    args = parser.parse_args()

    prior = args.season - 1
    schedule = load_schedule([args.season])
    slate = schedule[(schedule["season"] == args.season) & (schedule["week"] == args.week)]
    if slate.empty:
        raise SystemExit(f"No games in the nflverse schedule for {args.season} week {args.week}")

    weekly = load_weekly_stats([prior])
    weekly = weekly[(weekly["season_type"] == "REG") & weekly["position"].isin(DEPTH)]

    per_player = (
        weekly.groupby(["player_id", "player_display_name", "position", "team"], dropna=True)
        .agg(ppg=("dk_points", "mean"), games=("dk_points", "size"))
        .reset_index()
    )
    per_player = per_player[per_player["games"] >= 4]

    # Game Info string, one per team on the slate.
    game_info: dict[str, str] = {}
    for _, g in slate.iterrows():
        away = TO_DRAFTKINGS.get(g["away_team"], g["away_team"])
        home = TO_DRAFTKINGS.get(g["home_team"], g["home_team"])
        kickoff = pd.to_datetime(g["gameday"]).strftime("%m/%d/%Y")
        info = f"{away}@{home} {kickoff} {g.get('gametime', '01:00PM')} ET"
        game_info[g["away_team"]] = info
        game_info[g["home_team"]] = info

    rows: list[dict[str, object]] = []
    for team, team_players in per_player[per_player["team"].isin(game_info)].groupby("team"):
        for position, depth in DEPTH.items():
            top = team_players[team_players["position"] == position].nlargest(depth, "ppg")
            for _, p in top.iterrows():
                dk_team = TO_DRAFTKINGS.get(team, team)
                rows.append(
                    {
                        "Position": position,
                        "Name + ID": f"{p['player_display_name']} (000000)",
                        "Name": p["player_display_name"],
                        "ID": "000000",
                        "Roster Position": position if position == "QB" else f"{position}/FLEX",
                        "Salary": synthetic_salary(p["ppg"]),
                        "Game Info": game_info[team],
                        "TeamAbbrev": dk_team,
                        "AvgPointsPerGame": round(p["ppg"], 2),
                    }
                )

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out)} SYNTHETIC rows to {args.out}")
    print(f"  {out['TeamAbbrev'].nunique()} teams, salaries "
          f"${out['Salary'].min():,}-${out['Salary'].max():,}")
    print("  NOTE: salaries are fabricated. Replace with a real DraftKings export.")


if __name__ == "__main__":
    main()
