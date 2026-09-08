# GridironDFS

A Python / Jupyter projection model for **NFL DraftKings DFS slates**.

It adjusts each player's baseline scoring average for the **game environment**
(Vegas implied team total) and the **matchup** (defense vs. position), ranks by
projected points and value, reports the probability of returning 2x / 3x / 4x
salary, and exports a formatted Excel workbook.

## Where the data comes from

Almost everything is pulled live from [nflverse](https://github.com/nflverse/nflreadpy).
The DraftKings salary export is the only file you maintain by hand.

| Input | Source |
| --- | --- |
| Salaries, slate, opponents | `data/DKSalaries.csv` — **the one manual input** |
| Weekly scoring, PPG, Mean/StdDev, DvP | `nflreadpy.load_player_stats()` |
| Vegas spreads and totals | `nflreadpy.load_schedules()` (`spread_line`, `total_line`) |
| Injury designations | `nflreadpy.load_injuries()` |
| DraftKings → nflverse player IDs | `nflreadpy.load_ff_playerids()` + `load_players()` |
| Live odds *(optional)* | [odds-api.io](https://odds-api.io), when `ODDS_API_KEY` is set |

## Setup

Requires **Python 3.10+** (nflreadpy's floor).

```bash
uv venv --python 3.13 .venv          # or: python3.13 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env                 # optional, only for live odds
```

## Running a slate

1. Export the contest CSV from DraftKings (**Contest → Export to CSV**) and save
   it as `data/DKSalaries.csv`.
2. Open the notebook, set `SEASON` and `WEEK` in the configuration cell, Run All.

```bash
.venv/bin/jupyter lab NFL_DFS_Projections_by_Vegas.ipynb
```

Two files land in `output/`, both holding the same projection table:

| File | Shape |
| --- | --- |
| `nfl_dfs_projections.xlsx` | Four conditionally-formatted sheets — Projections, Data Validation, Model Inputs, Raw Data |
| `nfl_dfs_projections.csv` | One flat sheet, machine-readable — probabilities as 0-1 fractions, salary as a bare integer |

Use the CSV to feed a lineup optimiser or read straight back into pandas:

```python
import pandas as pd
pd.read_csv("output/nfl_dfs_projections.csv")
```

No DraftKings file yet? Generate a **synthetic** one to exercise the pipeline:

```bash
.venv/bin/python scripts/make_sample_slate.py --season 2026 --week 1
```

Its salaries are fabricated from prior-season scoring — fine for a smoke test,
useless for actual lineups.

## Model

```
Raw Data → Normalized Data → Feature Engineering → Projection Engine
         → Probability Engine → Ranking → Presentation / Excel
```

Ingestion (`gridiron/sources.py`) is kept separate from the projection engine
(`gridiron/model.py`), so the salary, Vegas or stat source can be swapped without
touching the model.

### Core formulas

| Quantity | Formula |
| --- | --- |
| Vegas implied team total | `total_line/2 ± spread_line/2` (nflverse: positive spread = home favoured) |
| Historical Vegas multiplier (`DIFF`) | `TmTot / AvgTmTot` |
| Defense vs. position (`DVP`) | points allowed to position per game / league average for position |
| Projected points | `PPG × DVP × DIFF` |
| Salary multiples | `2x/3x/4x = (Salary/1000) × 2, 3, 4` |
| Projected value | `ProjectedPoints / (Salary/1000)` |
| P(reaching threshold) | `scipy.stats.norm.sf(threshold, loc=Mean, scale=StdDev)` |

The probability calculation uses the player's historical `Mean` as the
distribution location — **not** `ProjectedPoints`.

Scoring is **DraftKings Classic**, computed from raw stat columns rather than
nflverse's `fantasy_points_ppr`, which is plain PPR and omits DK's
300-passing-yard and 100-rushing/receiving-yard bonuses.

### Why projection is multiplicative

`NFL_DraftKings_DFS_Projection_Model_Requirements.pdf` §11 mandates an *additive*
form and says "Do NOT calculate PPG \* DVP \* DIFF" — but its own worked example,
`19.08 * (1 + .409 + .18)`, equals **30.31**, not the 31.73 it claims. Against the
reference spreadsheet, multiplicative reproduces every row to ±0.01 while additive
misses by up to 0.35:

| Player | Sheet | `PPG×DVP×DIFF` | additive |
| --- | --- | --- | --- |
| Carr | 31.73 | **31.72** | 30.31 |
| Luck | 25.92 | **25.92** | 25.75 |
| Charles | 24.77 | **24.77** | 24.67 |
| Hopkins | 20.87 | **20.86** | 21.22 |

The reference model is multiplicative, so that is the default. Set
`PROJECTION_MODE = "additive"` to follow the PDF's text instead; the weighted
form with `MATCHUP_WEIGHT` / `VEGAS_WEIGHT` is fully implemented.

### Statistical window

Baselines, DvP and AvgTmTot all draw on the same window. Until the current season
has `MIN_CURRENT_WEEKS` (default 4) weeks played, they are computed from the
**prior season**; after that, from the current season to date. In Week 1 of 2026
everything therefore resolves off 2025.

### Reference validation case

Derek Carr — PPG 19.08, Salary $7,300, DVP 1.409, TmTot 25.00, AvgTmTot 21.19:

| Quantity | Model | Sheet |
| --- | --- | --- |
| Thresholds | 14.60 / 21.90 / 29.20 | 14.60 / 21.90 / 29.20 |
| DIFF | 1.1798 | 1.18 |
| Projected points | 31.7175 | 31.73 |
| Projected value | 4.3449 | 4.35 |
| P(2x) / P(3x) / P(4x) | 69.80% / 37.21% / 12.07% | 69.80% / 37.21% / 12.07% |

Asserted in `tests/test_model.py`. Run the suite with:

```bash
.venv/bin/python -m pytest
```

## Layout

| Path | Purpose |
| --- | --- |
| `NFL_DFS_Projections_by_Vegas.ipynb` | Driver: config → run → styled table → Excel |
| `gridiron/config.py` | `ModelConfig` — every tunable |
| `gridiron/teams.py` | Canonical abbreviations (nflverse spells the Rams `LA`, DK says `LAR`) |
| `gridiron/scoring.py` | DraftKings Classic scoring |
| `gridiron/sources.py` | All I/O: DK CSV, nflverse, odds-api.io |
| `gridiron/matching.py` | DraftKings names → nflverse `gsis_id` |
| `gridiron/features.py` | Window policy, baselines, DvP, implied totals |
| `gridiron/model.py` | Projection + probability engine, `run_pipeline()` |
| `gridiron/validate.py` | Data-quality report |
| `gridiron/display.py` / `excel.py` | Styler, workbook export, and flat CSV export |
| `scripts/make_sample_slate.py` | Synthetic DK file for smoke tests |

### Player name matching

nflverse carries ID crosswalks for ~20 fantasy platforms but **not** DraftKings,
so DK names are resolved through normalized-name tiers — name + position + team
first, then progressively looser. Anything unresolved is reported on the Data
Validation sheet rather than dropped. To pin a stubborn player, create
`data/name_overrides.csv`:

```csv
dk_name,gsis_id
Some Player,00-0012345
```

## Reference data in this repo

- `NFL_DraftKings_DFS_Projection_Model_Requirements.pdf` — the original spec
- `Vegas_Odds_Projection_Example.png` — the reference spreadsheet
- `FantasyPros_Fantasy_Football_Points_PPR.csv`, `NFL Team Tendencies-export-2026-08-10.csv`,
  `StatRankings-OWS-_-2026-NFL-Preview-.pdf` — reference only; not model inputs
