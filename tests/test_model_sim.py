"""#12 (SQL leaderboards, outcome model, API) and #13 (matchup simulator),
on the fake season. The model is trained small and fast here."""
import numpy as np
import pandas as pd
import pytest

from model.outcome import CLASSES, OutcomeModel, add_features, estimate_run_values, label, load_pitches
from model.train import fit
from sim import matchup
from sql.leaderboards import R_COLUMNS, check, leaderboard


@pytest.fixture(scope="module")
def trained(fake_db):
    url = f"sqlite:///{fake_db}"
    df = add_features(load_pitches(database_url=url))
    df["y"] = label(df)
    df = df.dropna(subset=["y"]).reset_index(drop=True)
    y = df["y"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    booster, _ = fit("full", df, y, df["pitcher_id"].to_numpy(), rounds=25)
    return OutcomeModel("full", booster, estimate_run_values(df), {}), df


# --- milestone 3 -------------------------------------------------------------

@pytest.mark.parametrize("board", ["pitchers", "hitters"])
def test_leaderboard_check_matches_itself(board, fake_db, tmp_path, capsys):
    ours = leaderboard(board, 2025, f"sqlite:///{fake_db}")
    assert len(ours) > 50
    # pretend the R app exported the same numbers under its own column names
    site = ours.rename(columns={k: (v if isinstance(v, str) else v[0]) for k, v in R_COLUMNS[board].items()})
    site.to_csv(tmp_path / "site.csv", index=False)
    out = check(board, ours, tmp_path / "site.csv")
    for m in out["match"]:
        a, b = m.split("/")
        assert a == b


# --- milestone 5 -------------------------------------------------------------

def test_labels_cover_every_pitch_call(trained):
    _, df = trained
    assert set(df["y"]) <= set(CLASSES)
    assert {"ball", "called_strike", "whiff", "foul", "ip_out", "single"} <= set(df["y"])


def test_run_value_table_makes_sense(trained):
    model, _ = trained
    rv = model.run_values.table()
    i = {c: k for k, c in enumerate(CLASSES)}
    assert rv[3, 0, i["ball"]] > 0              # ball four helps the hitter
    assert rv[0, 2, i["whiff"]] < 0             # strike three helps the pitcher
    assert rv[1, 2, i["foul"]] == 0             # two-strike foul changes nothing
    assert rv[0, 0, i["home_run"]] > rv[0, 0, i["single"]] > 0 > rv[0, 0, i["ip_out"]]


def test_predictions_are_probabilities_and_beat_count_only(trained):
    from model.train import baseline_proba, log_loss
    model, df = trained
    y = df["y"].map({c: k for k, c in enumerate(CLASSES)}).to_numpy()
    p = model.predict_proba(df)
    assert p.shape == (len(df), len(CLASSES))
    assert np.allclose(p.sum(1), 1, atol=1e-4)
    assert log_loss(y, p) < log_loss(y, baseline_proba(df, y, df))
    assert np.isfinite(model.expected_rv(df[:100])).all()


def test_model_save_and_load_round_trip(trained, tmp_path):
    model, df = trained
    model.save(tmp_path)
    again = OutcomeModel.load("full", tmp_path)
    assert np.allclose(again.predict_proba(df[:50]), model.predict_proba(df[:50]), atol=1e-6)


# --- #13 ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def matchups(trained, fake_db):
    import config
    old = config.DATABASE_URL
    config.DATABASE_URL = f"sqlite:///{fake_db}"
    try:
        yield matchup.Matchups(model=trained[0])
    finally:
        config.DATABASE_URL = old


def test_adjust_keeps_probabilities_and_moves_the_right_way(trained):
    model, df = trained
    base = model.predict_proba(df[:200]).astype(np.float64)
    h = matchup.HitterProfile("x", "Free Swinger", "Right")
    h.swing[:] = 1.0                      # swings much more than average
    g = np.zeros(200, dtype=int)
    z = np.ones(200, dtype=int)
    k = np.zeros(200, dtype=int)
    adj = matchup.adjust(base, h, g, z, k)
    assert np.allclose(adj.sum(1), 1)
    assert adj[:, matchup.SWING_IDX].sum(1).mean() > base[:, matchup.SWING_IDX].sum(1).mean()


def test_simulated_rates_land_near_the_real_ones(matchups, fake_db):
    import sqlite3
    pid, k, bb = sqlite3.connect(fake_db).execute(
        "SELECT pitcher_id, k_pct, bb_pct FROM pitcher_season ORDER BY batters_faced DESC LIMIT 1").fetchone()
    r = matchup.simulate(matchups.pitcher(pid), None, matchups.rv, n=4000)
    assert r.pa == 4000
    assert abs(r.k_pct - k) < 8 and abs(r.bb_pct - bb) < 5
    assert r.best_pitch in set(r.by_pitch.index)


def test_vs_lineup_ranks_every_hitter(matchups):
    team = matchups.df["batter_team"].iat[0]
    pid = matchups.df.loc[matchups.df["pitcher_team"] != team, "pitcher_id"].iat[0]
    out = matchups.vs_lineup(pid, matchups.lineup(team), n=1000)
    assert len(out["lineup"]) == 9
    assert sorted(r["threat_rank"] for r in out["lineup"]) == list(range(1, 10))


# --- milestone 4 API -----------------------------------------------------------

def test_api_data_endpoints(use_fake_db):
    from fastapi.testclient import TestClient
    from api.main import app
    c = TestClient(app)
    p = c.get("/players/search", params={"q": "Smith"}).json()
    assert p and "player_id" in p[0]
    board = c.get("/leaderboards/pitchers", params={"min_pa": 100}).json()
    assert board["season"] == 2025 and all(r["pa"] >= 100 for r in board["rows"])
    pid = board["rows"][0]["pitcher"]
    assert c.get("/leaderboards/hitters").status_code == 200
    ps = c.get("/players/search", params={"q": pid.split(",")[0]}).json()
    some = next(x for x in ps if x["pitched_for"])
    ars = c.get(f"/pitchers/{some['player_id']}/arsenal").json()
    assert abs(sum(x["usage_pct"] for x in ars["pitches"]) - 100) < 1
    assert c.get("/pitchers/nobody").status_code == 404
    assert c.get("/teams").json()
