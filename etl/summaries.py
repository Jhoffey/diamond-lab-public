"""Rebuild the season summary tables from the v_* views in db/views.sql.

    python -m etl.summaries

The views compute season lines on the fly, which is slow on a full
season (1.5M pitches). This copies each one into a real table with
indexes, so leaderboards and the Ask page answer in milliseconds.
load_season runs it after every load; run it by hand after editing
views.sql.
"""
from __future__ import annotations

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

import config

SUMMARIES = {
    "pitcher_games": ["pitcher_id", "season", "game_uid"],
    "pitcher_season": ["pitcher_id", "season", "team", "conference"],
    "pitch_type_season": ["pitcher_id", "season", "pitch_type"],
    "batter_season": ["batter_id", "season", "team", "conference"],
}


def refresh_summaries(engine: Engine) -> None:
    with engine.begin() as conn:
        for table, index_cols in SUMMARIES.items():
            conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
            conn.execute(text(f"CREATE TABLE {table} AS SELECT * FROM v_{table}"))
            for col in index_cols:
                conn.execute(text(f"CREATE INDEX IF NOT EXISTS idx_{table}_{col} ON {table}({col})"))
            n = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            print(f"  {table:18s} {n:,} rows")


if __name__ == "__main__":
    refresh_summaries(create_engine(config.DATABASE_URL))
