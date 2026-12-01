# GridironDFS

A Python / Jupyter projection model for **NFL DraftKings DFS slates**.

The model adjusts each player's baseline scoring average for the **game environment**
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
   it as `data/DKSalaries.csv`. The path is configuration, not convention —
   set `DK_SALARIES_PATH` in the notebook's first cell to point anywhere.
2. Open the notebook, set `SEASON` and `WEEK` in the configuration cell, Run All.

```bash
.venv/bin/jupyter lab NFL_DFS_Projections_by_Vegas.ipynb
```

On Windows the launcher is `.venv\Scripts\jupyter.exe`.

The model writes two files into `output/`, both holding the same projection table:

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

## Layout

| Path | Purpose |
| --- | --- |
| `NFL_DFS_Projections_by_Vegas.ipynb` | Notebook driver: config → run → styled table → Excel |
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
| `NFL_Primetime_Showdown_Analysis.ipynb` | Prime-time Showdown history: scores, lines, top-5 hindsight lineups |
| `gridiron/showdown.py` | DK draft-group discovery, K/DST scoring, Showdown lineup optimiser |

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

## Prime-time Showdown analysis

`NFL_Primetime_Showdown_Analysis.ipynb` looks back at every Thursday, Sunday and
Monday night regular-season game since 2024 in DraftKings **Showdown Captain
Mode** (1 CPT at 1.5x points and salary + 5 FLEX, $50,000 cap, both teams
represented). For each game it reports the final score, the closing Vegas line,
and the **top 5 lineups** that the real salaries allowed once the scores were
known. Each of the five is a distinct set of six players with its best Captain.
It then breaks down how those lineups were built: Captain position and salary
rank, stack shape, kicker/DST usage and salary spent. Every player is tagged
**W** (their team won) or **L** (lost), or **T** for a tie. A lineup's
construction reads like `TE-L CPT + QB-L QB-W RB-W WR-W WR-W`, and the summary
splits Captain and FLEX usage by winning vs losing side.

These are hindsight-optimal lineups. They show the ceiling of what was possible,
not what anyone actually entered; DraftKings publishes no contest-result archive.

| Input | Source |
| --- | --- |
| Scores, closing spread/total | `nflreadpy.load_schedules()` |
| QB/RB/WR/TE points | `load_player_stats()` → `dk_points()` |
| Kicker points | `load_player_stats()` FG distance buckets + PATs |
| DST points | `load_team_stats()` + defensive players' fumble-return TDs + opponent score |
| Showdown salaries | DraftKings public draft-group API (no key) |

**Salaries.** `GET api.draftkings.com/draftgroups/v1/{id}` describes a draft
group (contest type 96 = Showdown) and `.../draftgroups/{id}/draftables` lists
its players at CPT and FLEX prices; both still answer for past seasons. There is
no search by date, so the first run scans every draft-group ID issued during each
season (about 20,000 requests for 2024-2026, roughly 45 minutes at ~8 req/s).
A dense scan is needed because Thursday Showdowns are often created on their own,
with no NFL groups beside them. Every response is cached in `data/cache/dk/`
(gitignored), and the resolved game → draft group map is saved to
`data/showdown_draftgroups.csv`. Later runs, and new weeks this season, only scan
what is new. To force a specific group, edit its row in that CSV.

**Optimiser.** A binary integer program solved with `scipy.optimize.milp`
(HiGHS). After each solve a cut forbids that six-player set, so the next solve
must change at least one player. `tests/test_showdown.py` checks the results
against brute-force enumeration.

**Caveat.** DST points-allowed uses the opponent's final score. DraftKings only
counts points scored while the DST is on the field, so a game with a pick-six or
return TD given up by the offense can put a DST one tier low.

## Reference data in this repo

- `NFL_DraftKings_DFS_Projection_Model_Requirements.pdf` — the original spec
- `Vegas_Odds_Projection_Example.png` — the reference spreadsheet
- `FantasyPros_Fantasy_Football_Points_PPR.csv` — current-season weekly PPR points,
  the manual model input the notebook reads for the current season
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
