"""Central configuration for the DFS projection model.

Every tunable lives here so the notebook only has to build one object.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: The reference Excel model multiplies the two multipliers together
#: (``PPG * DVP * DIFF``); the requirements PDF describes an additive form.
#: See ``docs`` in the README for why "multiplicative" is the default.
PROJECTION_MODES = ("multiplicative", "additive")

SORT_KEYS = ("projected_points", "projected_value")


@dataclass(frozen=True)
class ModelConfig:
    """All knobs for one run of the projection pipeline."""

    # --- Slate identity -------------------------------------------------
    season: int = 2026
    week: int = 1

    # --- Input / output paths -------------------------------------------
    dk_salaries_path: Path = PROJECT_ROOT / "data" / "DKSalaries.csv"
    name_overrides_path: Path = PROJECT_ROOT / "data" / "name_overrides.csv"
    output_path: Path = PROJECT_ROOT / "output" / "nfl_dfs_projections.xlsx"
    csv_output_path: Path = PROJECT_ROOT / "output" / "nfl_dfs_projections.csv"

    # --- Statistical window ---------------------------------------------
    #: Until the current season has this many weeks in the books, baselines,
    #: DvP and AvgTmTot are all computed from the prior season instead.
    min_current_weeks: int = 4
    #: Players with fewer games than this in the window get NaN Mean/StdDev,
    #: so no probability is reported off a meaningless distribution.
    min_games: int = 4
    season_types: tuple[str, ...] = ("REG",)
    #: When set, the early-season window uses only the last N regular-season
    #: weeks of the prior season, plus the current season's completed weeks.
    #: ``None`` keeps the whole prior season.
    prior_season_weeks: int | None = None
    #: FantasyPros weekly points CSV for the current season. When set, current-
    #: season history comes from this file instead of nflverse.
    current_season_points_path: Path | None = None

    # --- ECR-derived baselines -------------------------------------------
    #: Fill missing baselines from FantasyPros expert consensus rank. Without
    #: this, every rookie drops off a Week 1 slate for want of a game log.
    estimate_missing_baselines: bool = True
    #: Redraft pages only. Dynasty rankings price in multi-year value and
    #: would rank rookies far above their current-season production; mixing
    #: the two scales corrupts the fit. Order matters -- earlier pages win
    #: when a player appears on several.
    ecr_pages: tuple[str, ...] = (
        "redraft-qb",
        "redraft-rb",
        "redraft-wr",
        "redraft-te",
        "redraft-op",
        "redraft-overall",
    )
    #: Minimum players with both a baseline and a rank before a position's
    #: curve is fitted at all. Below this the position is left blank rather
    #: than extrapolated from a handful of points.
    min_ecr_fit_players: int = 15

    # --- Projection engine ----------------------------------------------
    projection_mode: str = "multiplicative"
    matchup_weight: float = 1.0  # additive mode only
    vegas_weight: float = 1.0  # additive mode only

    # --- Player pool filters --------------------------------------------
    positions: tuple[str, ...] = ("QB", "RB", "WR", "TE")
    exclude_out: bool = True
    exclude_ir: bool = True
    include_questionable: bool = True

    # --- Presentation ----------------------------------------------------
    sort_by: str = "projected_points"
    sort_secondary: str | None = "projected_value"

    # --- Vegas source ----------------------------------------------------
    #: When False the model uses nflverse ``load_schedules()`` lines, which
    #: need no API key. When True it overrides them with live odds-api.io
    #: lines and cross-checks the two.
    use_odds_api: bool = False
    odds_api_base_url: str = "https://api.odds-api.io/v3"
    odds_api_sport: str = "american-football"
    odds_api_league: str = "usa-nfl"
    odds_api_bookmakers: tuple[str, ...] = ("DraftKings", "FanDuel")
    #: Flag a game when the odds-api spread disagrees with nflverse by more
    #: than this many points. Catches a sign-convention flip immediately.
    odds_spread_tolerance: float = 3.0
    odds_api_timeout: int = 20

    def __post_init__(self) -> None:
        if self.projection_mode not in PROJECTION_MODES:
            raise ValueError(
                f"projection_mode must be one of {PROJECTION_MODES}, "
                f"got {self.projection_mode!r}"
            )
        if self.sort_by not in SORT_KEYS:
            raise ValueError(f"sort_by must be one of {SORT_KEYS}, got {self.sort_by!r}")
        if self.week < 1:
            raise ValueError(f"week must be >= 1, got {self.week}")
        if self.min_games < 1:
            raise ValueError(f"min_games must be >= 1, got {self.min_games}")

    def with_(self, **changes) -> "ModelConfig":
        """Return a copy with fields overridden (config is frozen)."""
        return replace(self, **changes)

    def as_records(self) -> list[dict[str, object]]:
        """Flatten to rows for the Excel "Model Inputs" sheet."""
        rows: list[dict[str, object]] = []
        for name in self.__dataclass_fields__:  # noqa: SLF001 - dataclass API
            value = getattr(self, name)
            if isinstance(value, tuple):
                value = ", ".join(str(v) for v in value)
            rows.append({"Parameter": name, "Value": str(value)})
        return rows
