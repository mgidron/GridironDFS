# GridironDFS

Python / Jupyter projection models for **NFL DraftKings DFS slates**.

The repo holds **two independent models**, written against two different specs.
They share ingestion, scoring and player matching, but project differently and
export separate workbooks.

| Notebook | Projects from | Spec |
| --- | --- | --- |
| `NFL_DFS_Projections_by_Vegas.ipynb` | `PPG × DVP × DIFF` — scoring average adjusted for matchup and game environment | `NFL_DraftKings_DFS_Projection_Model_Requirements.pdf` |
| `NFL_Projections_Snap_Model.ipynb` | `Proj Snaps × Snap % × FP/Snap × Opp Weight` — usage and pace | `NFL_DFS_Python_Projection_Snap_Based_Model_Requirements.pdf` |

Pick whichever suits the question: the Vegas model prices the *game*, the snap
model prices *playing time*. Neither feeds the other.

## The Vegas model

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
| Baselines for players with no game log | `nflreadpy.load_ff_rankings()` expert consensus rank |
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
   it as `data/DKSalaries.csv` for the Vegas model, or `DKSalaries.csv` at the
   repo root for the snap model. Both paths are configuration, not convention —
   set `DK_SALARIES_PATH` in the notebook's first cell to point anywhere.
2. Open a notebook, set `SEASON` and `WEEK` in the configuration cell, Run All.

```bash
.venv/bin/jupyter lab NFL_DFS_Projections_by_Vegas.ipynb    # Vegas model
.venv/bin/jupyter lab NFL_Projections_Snap_Model.ipynb      # snap model
```

On Windows the launcher is `.venv\Scripts\jupyter.exe`.

The snap model writes one file, `output/NFL Projections Live.xlsx`. The Vegas
model writes two into `output/`, both holding the same projection table:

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

### Baselines without a game log

That window leaves every rookie with no history, so they would drop off a Week 1
slate however expensive they are. For those players two curves are fitted **at
runtime** on the players who *do* have baselines, then applied to those who do not:

```
PPG    ~ a + b*log(ECR)    per position
StdDev ~ a*Mean + b        per position
```

ECR is FantasyPros expert consensus rank from `load_ff_rankings()`, redraft pages
only — dynasty ranks price in multi-year value and would rank rookies far above
their current-season production. Typical fit quality (recomputed and printed every
run): R² ≈ 0.85 WR, 0.82 TE, 0.81 RB, 0.63 QB.

Guardrails:

- Estimates **only ever fill blanks** — a measured baseline is never overwritten.
- Predictions are clamped to the range actually observed at that position.
- A position is skipped entirely unless `min_ecr_fit_players` (default 15) support
  the fit, so a thin position stays blank rather than being extrapolated.
- Every estimate is marked `ECR est` in the `Baseline` column, tinted in the
  workbook, and listed on the Data Validation sheet.

Set `ESTIMATE_MISSING_BASELINES = False` to turn this off and leave the gaps blank.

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

## The snap model

`NFL_Projections_Snap_Model.ipynb` builds the projection up from playing time
instead of down from a scoring average:

| Quantity | Formula | Spec |
| --- | --- | --- |
| Snap % | mean offensive snap share over the window | §8 |
| FP/Snap | total DK points ÷ total offensive snaps | §9 |
| Team / Opponent Snaps | mean offensive plays per game | §11–12 |
| Proj Snap | `(Team Snaps + Opponent Snaps) / 2` | §13 |
| Spread | player's team perspective, **favourite negative** | §14 |
| Implied Team Total | `(O/U / 2) - (Spread / 2)` | §15 |
| Opp Weight | opponent yds/play allowed ÷ league average | §16 |
| **Proj Pts** | `Proj Snap × Snap % × FP/Snap × Opp Weight` | §17 |
| Proj Value | `Proj Pts / (Salary / 1000)` | §18 |

It writes `output/NFL Projections Live.xlsx` with the 17 columns of §19 on a
`Projections` sheet, plus `Data Validation` and `Model Inputs`.

Three things about it are worth knowing before reading its numbers.

**Snap counts are keyed on Pro Football Reference ids**, not `gsis_id`, so a
DraftKings player needs two hops to reach their snap share — `DK name → gsis_id
→ pfr_id → snaps`. Both match rates are printed (currently 99.1% and 91.9%);
a silent failure on the second would blank a player's usage while every other
input still looked fine.

**Team offensive snaps come from the snap table itself.** The largest
`offense_snaps` figure among a team's players in one game is the team's
offensive total, because PFR counts linemen. Checked against `offense_snaps /
offense_pct`, the two agree exactly on 541 of 544 team-games in 2025.

**The spread convention is inverted relative to nflverse.** `spread_line` is
positive when the *home* team is favoured; §14 wants the player's own team's
perspective with a favourite shown as −3.5. `build_vegas` re-signs before
applying §15, and asserts both sides of a game still sum to the posted total.

### What it cannot project, and why that is deliberate

§22 forbids substituting zero for missing data, so a player the model cannot
measure gets a **blank** projection and a row on the Data Validation sheet.
In 2026 week 1 that is 305 of 681 players — overwhelmingly 2026 rookies and
players who missed 2025 entirely (Jeremiyah Love, Carnell Tate, Deshaun Watson).
They have no NFL snaps to average, and the snap spec has no ECR-style estimator
to fall back on, unlike the Vegas model.

A *measured* zero is different and is kept: a blocking tight end with 133 snaps
and no touches really does project 0.00.

### Statistical window

Identical policy to the Vegas model, and the same
`features.resolve_stat_window()` code path: until the current season has
`min_current_weeks` (default 4) weeks played, everything historical comes from
the prior season. Vegas lines are always live for the slate being projected, so
in 2026 week 1 the statistics are 2025 while the odds are current. The window in
force is printed and written to the Model Inputs sheet.

## Layout

| Path | Purpose |
| --- | --- |
| `NFL_DFS_Projections_by_Vegas.ipynb` | Vegas model driver: config → run → styled table → Excel |
| `NFL_Projections_Snap_Model.ipynb` | Snap model driver, 15 sections per its spec §24 |
| `gridiron/snaps.py` | Snap model: usage, pace, matchup weight, projection |
| `gridiron/config.py` | `ModelConfig` — every tunable |
| `gridiron/teams.py` | Canonical abbreviations (nflverse spells the Rams `LA`, DK says `LAR`) |
| `gridiron/scoring.py` | DraftKings Classic scoring |
| `gridiron/sources.py` | All I/O: DK CSV, nflverse, odds-api.io |
| `gridiron/matching.py` | DraftKings names → nflverse `gsis_id` |
| `gridiron/features.py` | Window policy, baselines, DvP, implied totals |
| `gridiron/model.py` | Projection + probability engine, `run_pipeline()` |
| `gridiron/validate.py` | Data-quality report |
| `gridiron/display.py` / `excel.py` | Styler, workbook export, and flat CSV export |
| `tests/test_snaps.py` | Snap model unit tests |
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
- `FantasyPros_Fantasy_Football_Points_PPR.csv` — current-season weekly PPR points,
  the manual model input both notebooks read for the current season
- `tests/fixtures/fantasypros_2025_ppr.csv` — **cross-validation fixture** of 2025
  weekly scores, not a model input (see below)
- `NFL Team Tendencies-export-2026-08-10.csv`, `StatRankings-OWS-_-2026-NFL-Preview-.pdf`
  — reference only

### Cross-validation against FantasyPros

`tests/test_crossvalidation.py` checks our nflverse ingestion against an
independent vendor's 2025 weekly scores — 5,945 QB/RB/WR/TE player-weeks, agreeing
to a median delta of **0.0000**. That catches what unit tests cannot: a wrong
season filter, a join that drops or duplicates rows, a scoring regression.

Two differences are real and are asserted rather than smoothed over:

- **DraftKings scoring sits above full PPR** by ~0.199/game, because of the
  300-passing / 100-rushing / 100-receiving-yard bonuses. The test pins the size
  and frequency of that gap.
- **QBs differ by exactly one point per interception.** nflverse's
  `fantasy_points_ppr` charges −2 for an interception; FantasyPros charges −1, and
  so does DraftKings — so our `dk_points()` sides with FantasyPros and DK, not with
  the nflverse PPR column. After crediting 1.0 per interception, 99.5% of QB weeks
  agree exactly.

The test needs nflverse data and skips itself when offline (`network` marker).
