"""Tests for etl/load_season.py.

Run from the diamond-lab folder:   pytest
Every test fails until you write clean_pitches(). Your goal: all green.
Read a failing test's message; it tells you which step is off.
"""
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from etl.load_season import COLUMN_MAP, clean_pitches, create_schema, load_tables, split_tables


def make_raw(rows):
    """Build a raw dataframe the way read_season_csv returns it: all text,
    blanks as "", every mapped TrackMan column present."""
    base = {col: "" for col in COLUMN_MAP}
    return pd.DataFrame([{**base, **row} for row in rows], dtype=str)


GOOD = {
    "PitchUID": "p1", "GameUID": "g1", "Date": "2025-02-14", "PitcherId": "100",
    "Pitcher": "Smith, Joe", "BatterId": "200", "Batter": "Jones, Al",
    "Balls": "1", "Strikes": "2", "RelSpeed": "93.4", "PitchCall": "StrikeSwinging",
    "HomeTeam": "GCU_ANT", "Level": "D1",
}


@pytest.fixture
def raw():
    return make_raw([
        GOOD,
        {**GOOD},                                                     # exact duplicate pitch
        {**GOOD, "PitchUID": ""},                                     # no PitchUID
        {**GOOD, "PitchUID": "p2", "Date": "2/15/2025", "RelSpeed": "", "Balls": "x"},
    ])


def test_columns_are_renamed(raw):
    df = clean_pitches(raw)
    assert "pitch_uid" in df.columns and "PitchUID" not in df.columns


def test_duplicates_and_missing_ids_removed(raw):
    df = clean_pitches(raw)
    assert sorted(df["pitch_uid"]) == ["p1", "p2"]


def test_numbers_are_numbers(raw):
    df = clean_pitches(raw).set_index("pitch_uid")
    assert df.loc["p1", "rel_speed"] == pytest.approx(93.4)
    assert pd.isna(df.loc["p2", "rel_speed"]), "blank RelSpeed should be missing, not 0 or ''"
    assert pd.isna(df.loc["p2", "balls"]), "'x' in Balls should become missing"
    assert str(df["balls"].dtype) == "Int64"


def test_dates_parse_both_formats(raw):
    df = clean_pitches(raw).set_index("pitch_uid")
    assert str(df.loc["p1", "game_date"]) == "2025-02-14"
    assert str(df.loc["p2", "game_date"]) == "2025-02-15"
    assert (df["season"] == 2025).all()


def test_blank_text_is_missing(raw):
    df = clean_pitches(raw)
    assert df["stadium"].isna().all(), "blank Stadium should be missing, not ''"


def test_end_to_end_load_is_idempotent(raw, tmp_path):
    """The full pipeline into a throwaway database, run twice."""
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_schema(engine)
    tables = split_tables(clean_pitches(raw))
    load_tables(engine, tables)
    load_tables(engine, tables)  # second load must not duplicate anything
    with engine.connect() as conn:
        count = lambda t: conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar()
        assert count("pitches") == 2
        assert count("games") == 1
        assert count("players") == 2
