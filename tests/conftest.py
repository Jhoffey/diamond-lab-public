"""Shared fixtures: one small fake season loaded into a throwaway database."""
import pytest
from sqlalchemy import create_engine

import config
from etl.fake_season import make_season
from etl.load_season import clean_pitches, create_schema, load_tables, split_tables
from etl.summaries import refresh_summaries


@pytest.fixture(scope="session")
def fake_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "fake.db"
    engine = create_engine(f"sqlite:///{path}")
    create_schema(engine)
    raw = make_season(2025, n_games=300, seed=7).astype(str).replace({"nan": "", "None": ""})
    load_tables(engine, split_tables(clean_pitches(raw)))
    refresh_summaries(engine)
    engine.dispose()
    return path


@pytest.fixture
def use_fake_db(fake_db, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", f"sqlite:///{fake_db}")
    return fake_db
