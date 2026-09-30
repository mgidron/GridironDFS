"""Independent cross-validation against FantasyPros 2025 weekly scores.

`tests/fixtures/fantasypros_2025_ppr.csv` is not a model input -- everything
it holds comes from nflverse already. It earns its place as a *second opinion*:
a different vendor's scoring for the same season, which lets us assert that our
nflverse ingestion, weekly aggregation and name normalisation all reproduce it.

That catches classes of bug a unit test cannot: a wrong season filter, a join
that silently drops or duplicates rows, a scoring regression.

Kickers and DST are excluded. nflverse's `fantasy_points_ppr` is 0.0 for kickers
(it does not score field goals) while FantasyPros scores them, so including them
would produce 26-point false deltas.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridiron.matching import clean_name

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "fantasypros_2025_ppr.csv"

SEASON = 2025
POSITIONS = ("QB", "RB", "WR", "TE")
WEEK_COLUMNS = [str(w) for w in range(1, 19)]

#: FantasyPros publishes to one decimal, so anything within half a tick is an
#: exact match rather than a disagreement.
EXACT = 0.051

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def comparison() -> pd.DataFrame:
    """One row per (player, week) present in both sources."""
    if not FIXTURE.exists():
        pytest.skip(f"cross-validation fixture not present: {FIXTURE.name}")

    fp = pd.read_csv(FIXTURE)
    # "Christian McCaffrey   SF" -> name, team
    split = fp["PLAYER"].str.rsplit(n=1)
    fp["clean_name"] = split.str[0].map(clean_name)
    fp["position"] = fp["POS"].str.replace(r"[0-9]+", "", regex=True)
    fp = fp[fp["position"].isin(POSITIONS)]

    long = fp.melt(
        id_vars=["clean_name", "position"],
        value_vars=WEEK_COLUMNS,
        var_name="week",
        value_name="fp_ppr",
    )
    long["week"] = long["week"].astype(int)
    # Bye weeks and games not played come through as "BYE" or blank.
    long["fp_ppr"] = pd.to_numeric(long["fp_ppr"], errors="coerce")
    long = long.dropna(subset=["fp_ppr"])

    try:
        from gridiron.sources import load_weekly_stats

        weekly = load_weekly_stats([SEASON])
    except Exception as exc:  # offline, or nflverse unavailable
        pytest.skip(f"nflverse unavailable: {exc}")

    weekly = weekly[
        (weekly["season_type"] == "REG") & weekly["position"].isin(POSITIONS)
    ].copy()
    weekly["clean_name"] = weekly["player_display_name"].map(clean_name)

    nv = (
        weekly.groupby(["clean_name", "position", "week"])
        .agg(
            nv_ppr=("fantasy_points_ppr", "sum"),
            nv_dk=("dk_points", "sum"),
            interceptions=("passing_interceptions", "sum"),
            n=("dk_points", "size"),
        )
        .reset_index()
    )
    # Two different players sharing a cleaned name cannot be compared safely.
    nv = nv[nv["n"] == 1]

    return long.merge(nv, on=["clean_name", "position", "week"], how="inner")


def test_comparison_is_actually_large(comparison):
    """Guard the guard.

    Every other assertion here is vacuously true if the join collapses, so
    pin the size first. The real join yields ~5,900 player-weeks.
    """
    assert len(comparison) >= 5000, (
        f"only {len(comparison)} player-weeks matched; the join or the name "
        "normalisation has regressed"
    )


def test_our_ppr_reproduces_fantasypros(comparison):
    """nflverse PPR must agree with an independent vendor essentially exactly."""
    delta = (comparison["fp_ppr"] - comparison["nv_ppr"]).abs()
    assert delta.median() == pytest.approx(0.0, abs=1e-9)
    assert (delta <= EXACT).mean() >= 0.90


def test_weekly_aggregation_is_not_double_counting(comparison):
    """A duplicated join would inflate our side; a dropped one would deflate it."""
    ratio = comparison["nv_ppr"].sum() / comparison["fp_ppr"].sum()
    assert ratio == pytest.approx(1.0, abs=0.02)


def test_dk_scoring_adds_draftkings_bonuses(comparison):
    """The reason dk_points() exists rather than using fantasy_points_ppr.

    DK Classic pays +3 for 300 passing / 100 rushing / 100 receiving yards,
    so our DK column must sit consistently above full PPR.
    """
    gap = comparison["nv_dk"] - comparison["fp_ppr"]
    assert 0.10 <= gap.mean() <= 0.40
    # Bonus weeks are a minority but not a rarity.
    assert 0.03 <= (gap >= 2.9).mean() <= 0.08


def test_dk_bonus_is_a_clean_three_points(comparison):
    """Bonuses arrive in 3-point steps, so the gap never lands oddly high."""
    gap = comparison["nv_dk"] - comparison["fp_ppr"]
    assert gap.max() <= 9.5  # at most three bonuses in one game


def test_non_qb_positions_agree_exactly(comparison):
    """A scoring bug confined to one position would hide in the pooled median.

    QB is excluded and tested separately below: it carries a known, fully
    explained interception-scoring difference.
    """
    for position, group in comparison[comparison["position"] != "QB"].groupby("position"):
        delta = (group["fp_ppr"] - group["nv_ppr"]).abs()
        assert delta.median() == pytest.approx(0.0, abs=1e-9), f"{position} disagrees"
        assert (delta <= EXACT).mean() >= 0.95, f"{position} agreement too low"


def test_qb_gap_is_exactly_the_interception_convention(comparison):
    """QBs differ from FantasyPros by precisely one point per interception.

    nflverse's `fantasy_points_ppr` charges -2 for an interception; FantasyPros
    charges -1, and so does DraftKings. So `fp - nv == 1.0 * interceptions`,
    and our own `dk_points()` -- which uses -1 -- sides with FantasyPros and
    DraftKings, not with the nflverse PPR column.

    Pinning it this precisely means a genuine QB scoring regression cannot hide
    behind "QBs are known to differ a bit".
    """
    qb = comparison[comparison["position"] == "QB"]
    assert len(qb) >= 500

    raw = (qb["fp_ppr"] - qb["nv_ppr"]).abs()
    assert raw.median() > 0.0  # the difference is real, not rounding

    residual = (qb["fp_ppr"] - qb["nv_ppr"] - qb["interceptions"]).abs()
    assert (residual <= EXACT).mean() >= 0.99, (
        "the QB gap is no longer fully explained by the interception convention"
    )


def test_all_eighteen_weeks_are_covered(comparison):
    """A window or filter bug would silently drop weeks from the comparison."""
    assert set(comparison["week"]) == set(range(1, 19))
    assert comparison.groupby("week").size().min() >= 100
