# GridironDFS

A Python / Jupyter Notebook projection model for **NFL DraftKings DFS slates**.

The model ingests player salaries and statistics, Vegas betting lines, Defense vs.
Position (DvP) data, historical team Vegas averages, and injury status; it then
produces a ranked player projection table with value thresholds and probabilities,
and exports a formatted Excel workbook.

## Status

Early scaffolding. The notebook (`NFL_DFS_Projections_by_Vegas.ipynb`) is currently
empty; the requirements spec and reference data are in place.

## Model overview

The pipeline is:

```
Raw Data -> Normalized Data -> Feature Engineering -> Projection Engine
         -> Probability Engine -> Ranking -> Presentation / Excel
```

The projection engine is kept independent of the data-ingestion layer, so the
salary source, Vegas API, DvP source, or player projection source can be swapped
without rewriting the core model.

### Core formulas

| Quantity | Formula |
| --- | --- |
| Vegas implied team total | `total/2 ± spread/2` (favorite adds, underdog subtracts) |
| Historical Vegas multiplier (`DIFF`) | `TmTot / AvgTmTot` |
| Defense vs. Position (`DVP`) | opponent points allowed to position / league average for position |
| Projected points | `PPG * [1 + matchup_weight*(DVP-1) + vegas_weight*(DIFF-1)]` |
| Salary multiples | `2x/3x/4x = (Salary/1000) * 2, 3, 4` |
| Projected value | `ProjectedPoints / (Salary/1000)` |
| P(reaching threshold) | `scipy.stats.norm.sf(threshold, loc=Mean, scale=StdDev)` |

Note the projection uses **additive** percentage adjustments — not `PPG * DVP * DIFF`.
The probability calculation uses the historical player `Mean`, not `ProjectedPoints`,
as the distribution location.

### Reference validation case

Derek Carr: PPG 19.08, Salary $7,300, DVP 1.409, TmTot 25.00, AvgTmTot 21.19, DIFF 1.18

- Thresholds: 14.60 / 21.90 / 29.20
- Projected points: ~31.73
- Projected value: ~4.35
- P(2x): ~69%

## Inputs

Configurable file paths, expected as CSV:

| File | Columns |
| --- | --- |
| `salaries.csv` | Name, Position, Salary, Team, Game Info, PPG (Status optional) |
| `dvp.csv` | Team, Position, Points Allowed, League Average |
| `vegas.csv` | Away Team, Home Team, Over/Under, Spread |
| `vegas_avg.csv` | Team, AvgTmTot |
| `player_stats.csv` | Name, Mean, StdDev |
| `injuries.csv` | Name, Status, Injury (optional) |

Team abbreviations are normalized through a single centralized mapping applied to
every dataset, and all joins use the canonical abbreviations.

## Reference data and documents in this repo

- `FantasyPros_Fantasy_Football_Points_PPR.csv` — weekly PPR scoring by player
- `FantasyPros_Fantasy_Football_2026_QB_Matchups.csv` — QB matchup ratings by week
- `NFL Team Tendencies-export-2026-08-10.csv` — team pass/rush rate, PROE, aDOT,
  personnel groupings, formation and directional tendencies
- `NFL_DraftKings_DFS_Projection_Model_Requirements.pdf` — the full model spec,
  summarized above
- `StatRankings-OWS-_-2026-NFL-Preview-.pdf` — compiled 2026 preview stat rankings

## Output

`nfl_dfs_projections.xlsx` with four sheets: Projections, Data Validation,
Model Inputs, and Raw/Intermediate Data. The header row is frozen with AutoFilter
enabled, and conditional formatting is applied to DVP, DIFF, projected value, and
the probability columns.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scipy openpyxl xlsxwriter jupyter
jupyter notebook NFL_DFS_Projections_by_Vegas.ipynb
```

## Excluded from version control

Only `.venv/` and the usual Python/macOS/editor cruft are gitignored; see
`.gitignore`. Recreate the environment with the setup steps above.
