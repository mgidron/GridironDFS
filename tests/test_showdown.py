"""DraftKings Showdown: prime-time filter, K/DST scoring, draftables parsing, optimiser.

The optimiser is checked against brute force: on a pool small enough to
enumerate every captain + five-flex combination, the integer program must
return exactly the same top lineups.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridiron import showdown as sd

FIXTURES = Path(__file__).resolve().parent / "fixtures"


# ---------------------------------------------------------------------------
# Prime-time filter
# ---------------------------------------------------------------------------


def _schedule(rows):
    cols = ["game_id", "season", "game_type", "week", "gameday", "weekday", "gametime",
            "away_team", "home_team", "away_score", "home_score", "spread_line", "total_line"]
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture
def schedule():
    return _schedule([
        ("tnf", 2024, "REG", 2, "2024-09-12", "Thursday", "20:15", "BUF", "MIA", 31, 10, -2.5, 49.0),
        ("sun_early", 2024, "REG", 2, "2024-09-15", "Sunday", "13:00", "LV", "BAL", 26, 23, 8.5, 41.0),
        ("snf", 2024, "REG", 2, "2024-09-15", "Sunday", "20:20", "CHI", "HOU", 13, 19, 6.0, 45.0),
        ("mnf_early", 2024, "REG", 2, "2024-09-16", "Monday", "19:30", "ATL", "PHI", 22, 21, 6.0, 46.5),
        ("mnf_late", 2024, "REG", 2, "2024-09-16", "Monday", "20:15", "NO", "DAL", 44, 19, 6.5, 47.0),
        ("saturday", 2024, "REG", 16, "2024-12-21", "Saturday", "20:00", "HOU", "KC", 19, 27, 3.5, 42.0),
        ("playoff", 2024, "DIV", 20, "2025-01-20", "Monday", "20:15", "PIT", "BAL", 14, 28, 9.5, 44.0),
        ("future", 2024, "REG", 3, "2024-09-19", "Thursday", "20:15", "NE", "NYJ", None, None, 6.5, 38.5),
    ])


def test_primetime_filter_keeps_night_regular_season_games(schedule):
    games = sd.primetime_games(schedule)
    assert list(games["game_id"]) == ["tnf", "snf", "mnf_early", "mnf_late"]
    assert list(games["slot"]) == ["TNF", "SNF", "MNF", "MNF"]


def test_primetime_filter_can_include_unplayed(schedule):
    games = sd.primetime_games(schedule, played_only=False)
    assert "future" in set(games["game_id"])


def test_primetime_results_and_lines(schedule):
    g = sd.primetime_games(schedule).set_index("game_id")
    tnf = g.loc["tnf"]
    assert tnf["final_score"] == "BUF 31 - MIA 10"
    assert tnf["winner"] == "BUF"
    assert tnf["favorite"] == "BUF"  # negative spread_line = away favoured
    assert tnf["ats_result"] == "Fav covered"
    assert tnf["ou_result"] == "Under"
    assert tnf["away_implied"] == pytest.approx(25.75)
    assert tnf["home_implied"] == pytest.approx(23.25)
    # 8:15 PM EDT is 00:15 UTC the next day.
    assert tnf["kickoff_utc"] == pd.Timestamp("2024-09-13 00:15", tz="UTC")
    # Underdog Atlanta won outright.
    assert g.loc["mnf_early", "ats_result"] == "Dog covered"
    assert g.loc["mnf_late", "ou_result"] == "Over"


# ---------------------------------------------------------------------------
# Kicker and DST scoring
# ---------------------------------------------------------------------------


def test_kicker_points():
    df = pd.DataFrame({
        "pat_made": [3], "fg_made_0_19": [0], "fg_made_20_29": [1], "fg_made_30_39": [1],
        "fg_made_40_49": [1], "fg_made_50_59": [1], "fg_made_60_": [1],
    })
    # 3 PAT + 2x3 + 4 + 2x5
    assert sd.dk_kicker_points(df).iloc[0] == pytest.approx(23.0)


def test_kicker_points_missing_columns_score_zero():
    assert sd.dk_kicker_points(pd.DataFrame({"pat_made": [2]})).iloc[0] == pytest.approx(2.0)


@pytest.mark.parametrize(
    "allowed, score",
    [(0, 10), (1, 7), (6, 7), (7, 4), (13, 4), (14, 1), (20, 1), (21, 0), (27, 0),
     (28, -1), (34, -1), (35, -4), (52, -4)],
)
def test_points_allowed_tiers(allowed, score):
    assert sd.points_allowed_score(allowed) == score


def test_dst_points_buf_at_mia_2024():
    """Bills at Miami, 2024 Wk 2: 2 sacks, 3 INT, a pick-six, 10 allowed = 18."""
    row = pd.DataFrame([{
        "def_sacks": 2, "def_interceptions": 3, "fumble_recovery_opp": 0, "def_tds": 1,
        "def_fumble_tds": 0, "special_teams_tds": 0, "def_safeties": 0,
        "def_punt_blocks": 0, "def_fg_blocks": 0, "def_pat_blocks": 0, "def_2pt_made": 0,
        "points_allowed": 10,
    }])
    assert sd.dk_dst_points(row).iloc[0] == pytest.approx(18.0)


def test_dst_points_every_component():
    row = pd.DataFrame([{
        "def_sacks": 3, "def_interceptions": 1, "fumble_recovery_opp": 2, "def_tds": 1,
        "def_fumble_tds": 1, "special_teams_tds": 1, "def_safeties": 1,
        "def_punt_blocks": 1, "def_fg_blocks": 1, "def_pat_blocks": 0, "def_2pt_made": 1,
        "points_allowed": 0,
    }])
    # 3 + (1+2)*2 + 3*6 + 2 + 2*2 + 2 + shutout 10
    assert sd.dk_dst_points(row).iloc[0] == pytest.approx(45.0)


# ---------------------------------------------------------------------------
# Draftables
# ---------------------------------------------------------------------------


@pytest.fixture
def buf_mia_pool():
    payload = json.loads((FIXTURES / "dk_showdown_draftables_112620.json").read_text())
    return sd.parse_showdown_draftables(payload)


def test_draftables_one_row_per_player(buf_mia_pool):
    assert buf_mia_pool["dk_player_id"].is_unique
    assert len(buf_mia_pool) == 52
    assert set(buf_mia_pool["team"]) == {"BUF", "MIA"}


def test_draftables_captain_costs_one_and_a_half(buf_mia_pool):
    ratio = buf_mia_pool["cpt_salary"] / buf_mia_pool["salary"]
    assert np.allclose(ratio, sd.CPT_MULTIPLIER)
    hill = buf_mia_pool.set_index("player_name").loc["Tyreek Hill"]
    assert (hill["salary"], hill["cpt_salary"]) == (11600, 17400)


def test_draftables_team_abbreviations_are_canonical():
    payload = {"draftables": [
        {"playerId": 1, "displayName": "Puka Nacua", "position": "WR", "teamAbbreviation": "LAR",
         "rosterSlotId": 512, "salary": 10000},
        {"playerId": 1, "displayName": "Puka Nacua", "position": "WR", "teamAbbreviation": "LAR",
         "rosterSlotId": 511, "salary": 15000},
    ]}
    assert sd.parse_showdown_draftables(payload)["team"].tolist() == ["LA"]


def test_match_groups_picks_matching_showdown():
    games = pd.DataFrame([{
        "game_id": "2024_02_BUF_MIA", "away_team": "BUF", "home_team": "MIA",
        "kickoff_utc": pd.Timestamp("2024-09-13 00:15", tz="UTC"),
    }])
    meta = {
        100: {"sport": "NFL", "contest_type_id": 21, "start": "2024-09-13T00:15:00Z", "games": ["BUF @ MIA"]},
        101: {"sport": "NFL", "contest_type_id": 96, "start": "2024-12-01T18:00:00Z", "games": ["BUF @ MIA"]},
        102: {"sport": "NFL", "contest_type_id": 96, "start": "2024-09-13T00:15:00Z", "games": ["BUF @ MIA"]},
        103: {"sport": "NFL", "contest_type_id": 96, "start": "2024-09-13T00:15:00Z", "games": ["BUF @ MIA"]},
        104: {"sport": "NFL", "contest_type_id": 96, "start": "2024-09-13T00:15:00Z", "games": ["MIA @ BUF"]},
    }
    out = sd._match_groups(games, meta).iloc[0]
    assert out["draft_group_id"] == 102
    assert out["alt_group_ids"] == "103"


# ---------------------------------------------------------------------------
# Player points
# ---------------------------------------------------------------------------


def test_attach_points_matches_names_and_reports_misses():
    pool = pd.DataFrame([
        {"dk_player_id": 1, "player_name": "Deebo Samuel Sr.", "position": "WR", "team": "SF", "salary": 9000, "cpt_salary": 13500},
        {"dk_player_id": 2, "player_name": "Cam Ward", "position": "QB", "team": "TEN", "salary": 9000, "cpt_salary": 13500},
        {"dk_player_id": 3, "player_name": "Benchwarmer", "position": "RB", "team": "SF", "salary": 1000, "cpt_salary": 1500},
        {"dk_player_id": 4, "player_name": "49ers", "position": "DST", "team": "SF", "salary": 3000, "cpt_salary": 4500},
    ])
    lines = pd.DataFrame([
        {"player_id": "a", "player_display_name": "Deebo Samuel", "position": "WR", "team": "SF", "points": 14.2},
        {"player_id": "b", "player_display_name": "Cameron Ward", "position": "QB", "team": "TEN", "points": 21.0},
        {"player_id": "c", "player_display_name": "Unknown Guy", "position": "TE", "team": "TEN", "points": 6.0},
    ])
    dst = pd.DataFrame([{"game_id": "g", "team": "SF", "points": 7.0}])
    out, unclaimed = sd.attach_points(pool, lines, dst)
    pts = out.set_index("player_name")["points"]
    assert pts["Deebo Samuel Sr."] == pytest.approx(14.2)  # suffix stripped
    assert pts["Cam Ward"] == pytest.approx(21.0)  # first initial + last name
    assert pts["Benchwarmer"] == 0.0  # no stat line
    assert pts["49ers"] == pytest.approx(7.0)
    assert unclaimed["player_display_name"].tolist() == ["Unknown Guy"]


def test_attach_points_accents_and_alternate_first_names():
    """Real 2024-25 misses: DK 'Audric Estime', 'Parker Romo', 'Zonovan Knight'."""
    pool = pd.DataFrame([
        {"dk_player_id": 1, "player_name": "Audric Estime", "position": "RB", "team": "DEN"},
        {"dk_player_id": 2, "player_name": "Parker Romo", "position": "K", "team": "ATL"},
        {"dk_player_id": 3, "player_name": "Zonovan Knight", "position": "RB", "team": "ARI"},
    ]).assign(salary=1000, cpt_salary=1500)
    lines = pd.DataFrame([
        {"player_id": "a", "player_display_name": "Audric Estimé", "position": "RB", "team": "DEN", "points": 10.8},
        {"player_id": "b", "player_display_name": "John Parker Romo", "position": "K", "team": "ATL", "points": 18.0},
        {"player_id": "c", "player_display_name": "Bam Knight", "position": "RB", "team": "ARI", "points": 6.7},
    ])
    out, unclaimed = sd.attach_points(pool, lines, pd.DataFrame(columns=["game_id", "team", "points"]))
    assert out["points"].tolist() == pytest.approx([10.8, 18.0, 6.7])
    assert unclaimed.empty


def test_attach_points_never_shares_a_stat_line():
    """Two DK players fitting one loose key: neither gets the other's points."""
    pool = pd.DataFrame([
        {"dk_player_id": 1, "player_name": "Amari Brown", "position": "WR", "team": "KC"},
        {"dk_player_id": 2, "player_name": "Zay Brown", "position": "WR", "team": "KC"},
    ]).assign(salary=1000, cpt_salary=1500)
    lines = pd.DataFrame([
        {"player_id": "a", "player_display_name": "Marquise Brown", "position": "WR", "team": "KC", "points": 12.0},
    ])
    out, unclaimed = sd.attach_points(pool, lines, pd.DataFrame(columns=["game_id", "team", "points"]))
    assert out["points"].tolist() == [0.0, 0.0]
    assert unclaimed["player_display_name"].tolist() == ["Marquise Brown"]


def test_attach_points_does_not_report_defenders():
    """A defender's return TD belongs to the DST, not to a missing DK player."""
    pool = pd.DataFrame([{"dk_player_id": 1, "player_name": "Texans", "position": "DST", "team": "HOU",
                          "salary": 3000, "cpt_salary": 4500}])
    lines = pd.DataFrame([
        {"player_id": "a", "player_display_name": "Will Anderson Jr.", "position": "DE", "team": "HOU", "points": 6.0},
    ])
    dst = pd.DataFrame([{"game_id": "g", "team": "HOU", "points": 14.0}])
    out, unclaimed = sd.attach_points(pool, lines, dst)
    assert out["points"].tolist() == [14.0]
    assert unclaimed.empty


# ---------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------


def _brute_force(pool: pd.DataFrame, cap: int) -> dict[frozenset, float]:
    """Best score for every legal six-player set (best captain), by enumeration."""
    best: dict[frozenset, float] = {}
    for six in itertools.combinations(range(len(pool)), 6):
        if pool.iloc[list(six)]["team"].nunique() < 2:
            continue
        for cpt in six:
            flex = [i for i in six if i != cpt]
            salary = pool.at[cpt, "cpt_salary"] + pool.loc[flex, "salary"].sum()
            if salary > cap:
                continue
            score = 1.5 * pool.at[cpt, "points"] + pool.loc[flex, "points"].sum()
            key = frozenset(six)
            best[key] = max(best.get(key, -np.inf), score)
    return best


@pytest.fixture
def random_pool():
    rng = np.random.default_rng(7)
    m = 14
    salary = rng.integers(10, 120, m) * 100
    return pd.DataFrame({
        "dk_player_id": range(m),
        "player_name": [f"P{i}" for i in range(m)],
        "position": rng.choice(["QB", "RB", "WR", "TE", "K", "DST"], m),
        "team": ["AAA"] * 9 + ["BBB"] * 5,
        "salary": salary,
        "cpt_salary": salary * 3 // 2,
        "points": rng.gamma(2.0, 6.0, m).round(2),
    })


@pytest.mark.parametrize("cap", [50_000, 30_000])
def test_top_lineups_match_brute_force(random_pool, cap):
    best = _brute_force(random_pool, cap)
    expected = sorted(best.values(), reverse=True)[:5]
    got = sd.top_lineups(random_pool, n=5, cap=cap)
    scores = got.groupby("lineup")["slot_points"].sum()
    assert scores.tolist() == pytest.approx(expected)
    # Each returned set scores what enumeration says is its best captain.
    for lineup, lu in got.groupby("lineup"):
        assert best[frozenset(lu["dk_player_id"])] == pytest.approx(scores[lineup])


def test_top_lineups_obey_the_rules(random_pool):
    got = sd.top_lineups(random_pool, n=5, cap=30_000)
    sets = set()
    for _, lu in got.groupby("lineup"):
        assert (lu["slot"] == "CPT").sum() == 1
        assert (lu["slot"] == "FLEX").sum() == 5
        assert lu["slot_salary"].sum() <= 30_000
        assert lu["team"].nunique() == 2
        assert lu["dk_player_id"].is_unique
        sets.add(frozenset(lu["dk_player_id"]))
    assert len(sets) == 5


def test_top_lineups_both_teams_required():
    """A one-team stack would score more; the rule must forbid it."""
    pool = pd.DataFrame({
        "dk_player_id": range(8),
        "player_name": [f"P{i}" for i in range(8)],
        "position": ["WR"] * 8,
        "team": ["AAA"] * 7 + ["BBB"],
        "salary": [1000] * 8,
        "cpt_salary": [1500] * 8,
        "points": [20, 19, 18, 17, 16, 15, 14, 0],
    })
    lu = sd.top_lineups(pool, n=1)
    assert "BBB" in set(lu["team"])
    assert lu["slot_points"].sum() == pytest.approx(30 + 19 + 18 + 17 + 16 + 0)


def test_top_lineups_captain_bonus_and_salary(buf_mia_pool):
    pool = buf_mia_pool.assign(points=np.linspace(30, 0, len(buf_mia_pool)).round(2))
    lu = sd.top_lineups(pool, n=1)
    cpt = lu[lu["slot"] == "CPT"].iloc[0]
    assert cpt["slot_points"] == pytest.approx(1.5 * cpt["points"])
    assert cpt["slot_salary"] == cpt["cpt_salary"]
    assert lu["slot_salary"].sum() <= sd.SALARY_CAP


# ---------------------------------------------------------------------------
# Live discovery
# ---------------------------------------------------------------------------


@pytest.mark.network
def test_discovers_known_draft_group(tmp_path):
    """2024 Wk 2 TNF Bills at Dolphins is draft group 112620."""
    client = sd.DraftKingsClient(cache_dir=tmp_path)
    games = pd.DataFrame([{
        "game_id": "2024_02_BUF_MIA", "season": 2024, "away_team": "BUF", "home_team": "MIA",
        "kickoff_utc": pd.Timestamp("2024-09-13 00:15", tz="UTC"),
    }])
    try:
        client.prefetch(range(112600, 112640))
    except Exception as exc:  # offline or blocked
        pytest.skip(f"DraftKings API unavailable: {exc}")
    assert sd._match_groups(games, client.cached_meta()).iloc[0]["draft_group_id"] == 112620


# ---------------------------------------------------------------------------
# Lineup construction: W/L tags
# ---------------------------------------------------------------------------


def _one_lineup(game_id, players):
    """Long-format lineup + pool from (name, pos, team, slot, points) tuples."""
    rows = [
        {"game_id": game_id, "lineup": 1, "slot": slot, "dk_player_id": i, "player_name": name,
         "position": pos, "team": team, "salary": 5000, "cpt_salary": 7500, "points": pts,
         "slot_salary": 7500 if slot == "CPT" else 5000,
         "slot_points": pts * 1.5 if slot == "CPT" else pts}
        for i, (name, pos, team, slot, pts) in enumerate(players)
    ]
    lineups = pd.DataFrame(rows)
    return lineups, lineups.drop(columns=["lineup", "slot", "slot_salary", "slot_points"])


def _game(game_id, away, home, winner, favorite):
    return pd.DataFrame([{
        "game_id": game_id, "season": 2024, "week": 1, "slot": "TNF", "matchup": f"{away} @ {home}",
        "final_score": "", "winner": winner, "favorite": favorite,
    }])


def test_lineup_table_tags_each_player_win_or_loss():
    lineups, pool = _one_lineup("g", [
        ("Isaiah Likely", "TE", "BAL", "CPT", 29.1),
        ("Lamar Jackson", "QB", "BAL", "FLEX", 29.1),
        ("Xavier Worthy", "WR", "KC", "FLEX", 20.8),
        ("Rashee Rice", "WR", "KC", "FLEX", 20.3),
        ("Patrick Mahomes", "QB", "KC", "FLEX", 16.1),
        ("Isiah Pacheco", "RB", "KC", "FLEX", 15.8),
    ])
    row = sd.lineup_table(lineups, _game("g", "BAL", "KC", "KC", "KC"), pool).iloc[0]
    assert row["cpt_wl"] == "L"
    assert row["wl_split"] == "4W-2L"
    assert row["build"] == "TE-L CPT + QB-W QB-L RB-W WR-W WR-W"
    assert row["flex1"] == "Lamar Jackson (QB-L BAL) 29.1"
    assert row["flex2"] == "Xavier Worthy (WR-W KC) 20.8"


def test_lineup_table_tie_tags_everyone_t():
    lineups, pool = _one_lineup("g", [
        ("A", "QB", "GB", "CPT", 30), ("B", "WR", "GB", "FLEX", 20), ("C", "WR", "DAL", "FLEX", 18),
        ("D", "RB", "DAL", "FLEX", 15), ("E", "K", "GB", "FLEX", 10), ("F", "TE", "DAL", "FLEX", 8),
    ])
    row = sd.lineup_table(lineups, _game("g", "GB", "DAL", "TIE", "DAL"), pool).iloc[0]
    assert row["cpt_wl"] == "T"
    assert row["wl_split"] == "tie"
    assert row["build"] == "QB-T CPT + RB-T WR-T WR-T TE-T K-T"


def test_construction_summary_win_loss_tables():
    lineups, pool = _one_lineup("g", [
        ("Isaiah Likely", "TE", "BAL", "CPT", 29.1), ("Lamar Jackson", "QB", "BAL", "FLEX", 29.1),
        ("Xavier Worthy", "WR", "KC", "FLEX", 20.8), ("Rashee Rice", "WR", "KC", "FLEX", 20.3),
        ("Patrick Mahomes", "QB", "KC", "FLEX", 16.1), ("Isiah Pacheco", "RB", "KC", "FLEX", 15.8),
    ])
    table = sd.lineup_table(lineups, _game("g", "BAL", "KC", "KC", "KC"), pool)
    summary = sd.construction_summary(table)
    assert summary["cpt_position_by_result"].iloc[:, 0].to_dict() == {"TE-L": 1.0}
    assert summary["win_loss_split"].iloc[:, 0].to_dict() == {"4W-2L": 1.0}
    flex = summary["flex_by_result"].iloc[:, 0].to_dict()
    assert flex == {"QB-W": 1.0, "QB-L": 1.0, "RB-W": 1.0, "WR-W": 1.0}
