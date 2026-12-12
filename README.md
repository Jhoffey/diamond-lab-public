# diamond-lab

Pitch-tracking analytics in Python and SQL: every TrackMan season in one
database, an API on top, a pitch-outcome model, a matchup simulator built on
that model, and an "Ask the data" page where a coach types a question and an
LLM writes guarded, read-only SQL.

It is the Python side of the work behind my [portfolio](https://jhoffey.github.io)
and the [D1 Dashboard](https://d1dashboard.duckdns.org), which grade every
Division I pitch with TrackMan data and every pro level with public Statcast.

**Data is not included.** TrackMan data belongs to the teams that collect it.
Every script runs on a synthetic season (`etl/fake_season.py`) so the code and
tests work without it.

## Results on real data (D1, 2025 and 2026)

| Piece | Test | Result |
|---|---|---|
| Pitch-outcome model (9 outcomes per pitch) | Trained on 2025, tested on 1.5M 2026 pitches | Log loss 31% better than a count-only baseline; predicted vs actual run value lines up decile by decile |
| Matchup simulator | 300 pitchers, games before a cutoff | K% r = .59, BB% r = .77 against real rates |
| Matchup simulator | 901 starts after the cutoff | Strikeouts per start: MAE 1.85 vs 1.87 for season K% × batters faced, essentially a tie |
| SQL leaderboards | 2026 tables vs the live site | Rate stats match at r = .98–.995 |
| Ask the data | 50 questions with known-correct SQL | All 50 gold queries run on the real tables; the eval scores the LLM's exact-answer rate |

The simulator's value is in what-if lineups and counts, not in beating a
simple rate on strikeouts, and the table says so.

## Quick start (synthetic data)

```
pip install -r requirements.txt
python -m etl.fake_season --out data/fake_2025.csv     # a made-up season in TrackMan format
python -m etl.load_season --csv data/fake_2025.csv     # -> data/diamond.db
python -m model.train                                  # outcome model + Stuff+, writes reports/outcome_model.md
python -m sim.validate                                 # matchup calibration + backtest
uvicorn api.main:app --reload                          # http://127.0.0.1:8000
pytest                                                 # 46 tests
```

With real data, point `DIAMOND_CSV_DIRS` at your season CSVs and run
`python -m etl.load_season --season 2025`.
Pages: `/` (Ask the data, needs `ANTHROPIC_API_KEY`), `/matchup-page`, `/docs` (every endpoint).

## What's in it

| Piece | Where | How it's checked |
|---|---|---|
| Season loader + stat views | `etl/`, `db/` | `pytest`: loading twice adds no duplicates; cleaning rules tested row by row |
| SQL leaderboards | `sql/leaderboards/` | `python -m sql.leaderboards pitchers --season 2025 --check site.csv` compares with the R app, stat by stat |
| API | `api/main.py` | FastAPI, documented at `/docs` |
| Pitch-outcome model + Stuff+ | `model/` | Log loss vs a count-only baseline, pitcher-grouped CV, per-outcome calibration and a calibration plot |
| Matchup simulator | `sim/` | K%/BB% calibration, out-of-sample rates, strikeouts per start vs a season-rate baseline |
| Ask the data | `ask/` | Read-only connection, SELECT-only guard, timeout and row cap; `python -m ask.run_eval` on 50 known answers |
| Statcast → TrackMan converter | `etl/pull_statcast.py`, `etl/statcast_to_trackman.py` | `tests/test_statcast_to_trackman.py`, `tests/test_afl_feed.py` |
| Pro-site builds (R) | `pro/` | Builds the MLB, Triple-A, Single-A and Fall League sites from the converted data |

### How the outcome model avoids leakage

- Every pitcher's pitches stay on one side of each cross-validation split
  (grouped by pitcher), and the reported test is a full held-out season.
- Event run values are D1 RE24 values (`model/rv_weights.json`); count values
  are re-estimated from the training pitches only.
- The Stuff+ model sees pitch shape, release and the count; the full model
  adds plate location and approach angle.

## Public Statcast in TrackMan format

My college R pipeline (Stuff+, Location+, Pitching+, swing decisions) reads
TrackMan column names. These two scripts turn public Statcast data into the
same columns, so the R scripts run unchanged on MLB, Triple-A, Single-A and
the Arizona Fall League:

```
pip install pybaseball                                  # MLB only
python -m etl.pull_statcast --level aaa --season 2025   # Triple-A, monthly files
python -m etl.pull_statcast --level mlb --season 2025   # MLB from Baseball Savant
python -m etl.pull_statcast --level a --season 2025     # Single-A, Florida State League only
python -m etl.pull_statcast --level afl --season 2026   # Arizona Fall League, Stats API game feeds
python -m etl.statcast_to_trackman data/statcast/aaa/2025_*.csv -o data/aaa_2025/trackman_complete.csv --level AAA
```

`statcast_to_trackman.py` handles both Savant CSVs and Stats API files. What
it does that a plain rename can't:

- InducedVertBreak / HorzBreak are computed from the pitch trajectory (release
  to plate, Trackman-style), because Savant pfx is in feet and Stats API pfx is
  a 40-ft value in inches. Signs follow Trackman (+HB = arm side for a RHP,
  RelSide = -release_pos_x).
- VertApprAngle / HorzApprAngle are computed at the front of the plate.
- Stats API counts are AFTER the pitch; they are shifted to BEFORE, like Trackman.
- Batter names are read off the play text (Statcast only has batter IDs, and
  5.SwingDecision.R breaks on numeric names). Players who share a name get
  their ID appended.
- Adds KorBB, PlayResult, TaggedHitType, OutsOnPlay, RunsScored, Direction.
- Minor-league team codes get the level added (`COL_AAA`, `SRR_AFL`), because
  MLB and minor-league abbreviations overlap.
- Keeps MLB bat tracking (BatSpeed, SwingLength, AttackAngle, ...) and Savant
  xBA / xwOBA / xSLG when the file has them.

The Arizona Fall League isn't in Savant's minor-league search, so `--level afl`
reads the MLB Stats API game feeds one game at a time (September to November)
and skips games without pitch tracking. The AFL is too small for models of its
own (~25k pitches a season), so the Fall League site scores it with the Triple-A models:
100 = an average Triple-A pitch.
