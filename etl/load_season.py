"""Load one TrackMan season CSV into the diamond-lab database.

Usage (from the diamond-lab folder, with your virtual environment active):

    python -m etl.load_season --season 2025
    python -m etl.load_season --csv "C:/path/to/some_file.csv"

The pipeline has four steps, one function each:

    read_season_csv  ->  clean_pitches  ->  split_tables  ->  load_tables
       (raw text)       (YOU WRITE THIS)    (3 dataframes)    (into SQLite)

Running it twice on the same file is safe: pitches already in the
database are skipped, not duplicated. ("Idempotent" is the word for that,
and it's the property you want from any data load.)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

import config
from etl.summaries import refresh_summaries

# ---------------------------------------------------------------------------
# TrackMan column name -> database column name.
# Only these columns are read; the other ~140 are ignored for now.
# To keep a new column later: add it here AND to db/schema.sql.
# ---------------------------------------------------------------------------
COLUMN_MAP = {
    "PitchUID": "pitch_uid",
    "GameUID": "game_uid",
    "Date": "game_date",
    "HomeTeam": "home_team",
    "AwayTeam": "away_team",
    "Stadium": "stadium",
    "Level": "level",
    "League": "league",
    "PitcherId": "pitcher_id",
    "Pitcher": "pitcher_name",
    "BatterId": "batter_id",
    "Batter": "batter_name",
    "PitcherTeam": "pitcher_team",
    "BatterTeam": "batter_team",
    "PitcherThrows": "pitcher_throws",
    "BatterSide": "batter_side",
    "PitchNo": "pitch_no",
    "PitchofPA": "pitch_of_pa",
    "Inning": "inning",
    "Top/Bottom": "top_bottom",
    "Outs": "outs",
    "Balls": "balls",
    "Strikes": "strikes",
    "TaggedPitchType": "tagged_pitch_type",
    "AutoPitchType": "auto_pitch_type",
    "PitchCall": "pitch_call",
    "KorBB": "korbb",
    "PlayResult": "play_result",
    "TaggedHitType": "tagged_hit_type",
    "OutsOnPlay": "outs_on_play",
    "RunsScored": "runs_scored",
    "RelSpeed": "rel_speed",
    "SpinRate": "spin_rate",
    "SpinAxis": "spin_axis",
    "InducedVertBreak": "induced_vert_break",
    "HorzBreak": "horz_break",
    "RelHeight": "rel_height",
    "RelSide": "rel_side",
    "Extension": "extension",
    "VertApprAngle": "vert_appr_angle",
    "PlateLocHeight": "plate_loc_height",
    "PlateLocSide": "plate_loc_side",
    "ExitSpeed": "exit_speed",
    "Angle": "launch_angle",
    "Distance": "distance",
}

INT_COLUMNS = [
    "pitch_no", "pitch_of_pa", "inning", "outs", "balls", "strikes", "outs_on_play", "runs_scored",
]
FLOAT_COLUMNS = [
    "rel_speed", "spin_rate", "spin_axis", "induced_vert_break", "horz_break",
    "rel_height", "rel_side", "extension", "vert_appr_angle",
    "plate_loc_height", "plate_loc_side", "exit_speed", "launch_angle", "distance",
]


# ---------------------------------------------------------------------------
# Step 1: read
# ---------------------------------------------------------------------------
def read_season_csv(path: Path) -> pd.DataFrame:
    """Read a season CSV with every column as text (same as your R
    `col_types = cols(.default = "c")`), keeping only the columns we map.
    Reading as text first means a weird value can't silently break type
    guessing; we convert types on purpose in clean_pitches()."""
    header = pd.read_csv(path, nrows=0).columns
    wanted = [c for c in COLUMN_MAP if c in header]
    missing = sorted(set(COLUMN_MAP) - set(wanted))
    if missing:
        print(f"  note: columns not in this file (will be empty): {missing}")
    df = pd.read_csv(path, usecols=wanted, dtype=str, keep_default_na=False)
    print(f"  read {len(df):,} rows from {path.name}")
    return df


# ---------------------------------------------------------------------------
# Step 2: clean
# ---------------------------------------------------------------------------
def clean_pitches(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw text dataframe into a clean, typed one.

    `pytest tests/test_clean.py` checks it. In order, it:

      1. Rename the columns using COLUMN_MAP.
            hint: raw.rename(columns=COLUMN_MAP)
      2. Turn blank strings ("") into missing values.
            hint: df.replace("", pd.NA)   (R equivalent: na_if(x, ""))
      3. Convert FLOAT_COLUMNS to numbers. Anything that isn't a number
         becomes missing instead of crashing.
            hint: pd.to_numeric(df[col], errors="coerce")
      4. Convert INT_COLUMNS the same way, then to the "Int64" dtype
         (capital I: pandas' integer type that allows missing values).
            hint: pd.to_numeric(...).astype("Int64")
      5. Parse game_date into a real date. TrackMan has used both
         "2025-02-14" and "2/14/2025", so let pandas handle both.
            hint: pd.to_datetime(df["game_date"], format="mixed").dt.date
      6. Add a `season` column: the year of game_date.
      7. Drop rows with no pitch_uid, game_uid or pitcher_id
         (they can't be stored: those are required in the schema).
            hint: df.dropna(subset=[...])
      8. Keep one row per pitch_uid (your R code did
         `!duplicated(PitchUID)`).
            hint: df.drop_duplicates(subset="pitch_uid")
      9. Add any column from COLUMN_MAP's values that's missing, as all-NA,
         so later steps can count on every column existing.

    Return the cleaned dataframe.
    """
    df = raw.rename(columns=COLUMN_MAP)                       # 1
    df = df.replace("", pd.NA)                                  # 2
    for col in FLOAT_COLUMNS:                                   # 3
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in INT_COLUMNS:                                     # 4
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    df["game_date"] = pd.to_datetime(df["game_date"], format="mixed").dt.date   # 5
    df["season"] = pd.to_datetime(df["game_date"]).dt.year.astype("Int64")     # 6
    df = df.dropna(subset=["pitch_uid", "game_uid", "pitcher_id"])             # 7
    df = df.drop_duplicates(subset="pitch_uid")                                # 8
    for col in COLUMN_MAP.values():                                            # 9
        if col not in df:
            df[col] = pd.NA
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 3: split one wide table into three
# ---------------------------------------------------------------------------
GAME_COLUMNS = ["game_uid", "game_date", "season", "home_team", "away_team", "stadium", "level"]
PITCH_COLUMNS = [
    "pitch_uid", "game_uid", "pitcher_id", "batter_id", "pitcher_team", "batter_team",
    "pitcher_throws", "batter_side", "pitch_no", "pitch_of_pa", "inning", "top_bottom",
    "outs", "balls", "strikes", "tagged_pitch_type", "auto_pitch_type", "pitch_call",
    "korbb", "play_result", "tagged_hit_type", "outs_on_play", "runs_scored", *FLOAT_COLUMNS,
]

# TrackMan's League tag spells conferences out; the site shows short names.
# Same list as CONF_SHORT in the R app.
CONF_SHORT = {
    "Atlantic Coast Conference": "ACC", "Southeastern Conference": "SEC",
    "Big 12 Conference": "Big 12", "Big Ten Conference": "Big Ten",
    "Pacific-12 Conference": "Pac-12", "Sun Belt Conference": "Sun Belt",
    "American Athletic Conference": "American", "Conference USA": "C-USA",
    "Mountain West Conference": "Mountain West", "Western Athletic Conference": "WAC",
    "West Coast Conference": "WCC", "Big West Conference": "Big West",
    "Atlantic Sun Conference": "ASUN", "Missouri Valley Conference": "MVC",
    "Southern Conference": "SoCon", "Big South Conference": "Big South",
    "Colonial Athletic Association": "CAA", "Coastal Athletic Association": "CAA",
    "Atlantic 10 Conference": "A-10", "Big East Conference": "Big East",
    "Southland Conference": "Southland", "Ohio Valley Conference": "OVC",
    "Mid-American Conference": "MAC", "Horizon League": "Horizon",
    "Summit League": "Summit", "Ivy League": "Ivy", "Patriot League": "Patriot",
    "America East Conference": "America East",
    "Metro Atlantic Athletic Conference": "MAAC", "Northeast Conference": "NEC",
    "Southwest Athletic Conference": "SWAC", "Independent": "Independent",
}


def team_conferences(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (team, season): the League tag on most of that team's
    pitches, shortened. Conference games dominate a season, so the most
    common tag is the team's own conference (same rule as the R app)."""
    rows = []
    for side in ("pitcher_team", "batter_team"):
        rows.append(df[[side, "season", "league"]].set_axis(["team_code", "season", "league"], axis=1))
    tags = pd.concat(rows).dropna()
    tags = tags[~tags["league"].isin(["Undefined", "Team"])]
    if tags.empty:
        return pd.DataFrame(columns=["team_code", "season", "conference"])
    top = (
        tags.groupby(["team_code", "season", "league"]).size().rename("n").reset_index()
        .sort_values("n", ascending=False)
        .drop_duplicates(subset=["team_code", "season"])
    )
    top["conference"] = top["league"].map(lambda x: CONF_SHORT.get(x, x))
    return top[["team_code", "season", "conference"]]


def split_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """One wide dataframe -> games, players, pitches.

    drop_duplicates is doing the real work: a game appears on ~300 pitch
    rows but should be ONE row in `games`."""
    games = df[GAME_COLUMNS].drop_duplicates(subset="game_uid")

    # Pitchers and batters both go in `players`, so stack them.
    pitchers = df[["pitcher_id", "pitcher_name"]].set_axis(["player_id", "name"], axis=1)
    batters = df[["batter_id", "batter_name"]].set_axis(["player_id", "name"], axis=1)
    players = (
        pd.concat([pitchers, batters])
        .dropna(subset=["player_id", "name"])
        .drop_duplicates(subset="player_id", keep="last")  # latest spelling wins
    )

    pitches = df[PITCH_COLUMNS]
    return {"games": games, "players": players, "pitches": pitches,
            "team_seasons": team_conferences(df)}


# ---------------------------------------------------------------------------
# Step 4: load
# ---------------------------------------------------------------------------
def create_schema(engine: Engine) -> None:
    """Run db/schema.sql, then db/views.sql. Safe to repeat: tables are
    IF NOT EXISTS and views are dropped and recreated."""
    sql = "\n".join((config.PROJECT_DIR / "db" / f).read_text() for f in ("schema.sql", "views.sql"))
    # executescript runs a whole .sql file at once. It's SQLite-only;
    # with Postgres you'd use psql or a migration tool instead.
    raw_conn = engine.raw_connection()
    try:
        raw_conn.driver_connection.executescript(sql)
    finally:
        raw_conn.close()


def load_tables(engine: Engine, tables: dict[str, pd.DataFrame]) -> None:
    """Insert each table, skipping rows whose primary key already exists.

    pandas' to_sql can't "skip duplicates", so we write to a temporary
    staging table and let SQL do it:  INSERT OR IGNORE ... SELECT.
    (Postgres spells this INSERT ... ON CONFLICT DO NOTHING; that's the
    line to change if you switch databases.)

    Order matters: games and players first, because pitches point at them.
    A team's conference from an earlier load is kept (first load wins), so
    edit team_seasons directly to fix one by hand.
    """
    with engine.begin() as conn:  # one transaction: all or nothing
        for name in ["games", "players", "pitches", "team_seasons"]:
            if name not in tables:
                continue
            df = tables[name]
            staging = f"staging_{name}"
            df.to_sql(staging, conn, if_exists="replace", index=False, chunksize=10_000)
            cols = ", ".join(df.columns)
            before = conn.execute(text(f"SELECT COUNT(*) FROM {name}")).scalar()
            conn.execute(text(f"INSERT OR IGNORE INTO {name} ({cols}) SELECT {cols} FROM {staging}"))
            after = conn.execute(text(f"SELECT COUNT(*) FROM {name}")).scalar()
            conn.execute(text(f"DROP TABLE {staging}"))
            print(f"  {name:12s} +{after - before:,} new rows (total {after:,})")


# ---------------------------------------------------------------------------
# Glue
# ---------------------------------------------------------------------------
def find_season_csv(season: int) -> Path:
    """Your R scripts have used a few names over the years; try each."""
    names = [f"{season}_trackman_csv.csv", f"{season}_trackman.csv"]
    for folder in config.SEASON_CSV_DIRS:
        for name in names:
            path = folder / name
            if path.exists():
                return path
    searched = "\n  ".join(str(d) for d in config.SEASON_CSV_DIRS)
    raise FileNotFoundError(
        f"No CSV named {names} found in:\n  {searched}\n"
        "Add its folder to SEASON_CSV_DIRS in config.py, or use --csv PATH."
    )


def run(csv_path: Path, database_url: str = config.DATABASE_URL) -> None:
    engine = create_engine(database_url)
    create_schema(engine)
    raw = read_season_csv(csv_path)
    clean = clean_pitches(raw)
    print(f"  {len(clean):,} rows after cleaning")
    load_tables(engine, split_tables(clean))
    refresh_summaries(engine)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--season", type=int, help="e.g. 2025")
    group.add_argument("--csv", type=Path, help="path to any TrackMan CSV")
    args = parser.parse_args()

    (config.PROJECT_DIR / "data").mkdir(exist_ok=True)
    run(args.csv or find_season_csv(args.season))


if __name__ == "__main__":
    main()
