"""Ask-the-data: the guardrails, the retry loop and the API, with a fake
Claude client so no test needs an API key or spends money."""
import json
import shutil
from types import SimpleNamespace

import pytest

from ask import guard, llm
from ask.run_eval import load_eval, results_match
from ask.service import ask


# --- guardrails -------------------------------------------------------------

@pytest.mark.parametrize("sql", [
    "DELETE FROM pitches",
    "DROP TABLE pitches",
    "UPDATE players SET name = 'x'",
    "INSERT INTO players VALUES ('1', 'x')",
    "PRAGMA table_info(pitches)",
    "ATTACH DATABASE 'x.db' AS x",
    "SELECT 1; DROP TABLE pitches",
    "  -- sneaky\n DELETE FROM pitches",
    "",
])
def test_unsafe_sql_is_refused_before_running(sql, fake_db):
    with pytest.raises(guard.UnsafeSQL):
        guard.run_query(sql, fake_db)


def test_write_inside_a_cte_is_still_blocked(fake_db):
    # Passes the text check (starts with WITH) but the authorizer stops it.
    with pytest.raises((guard.UnsafeSQL, guard.QueryFailed)):
        guard.run_query("WITH x AS (SELECT 1) DELETE FROM players", fake_db)


def test_database_is_opened_read_only(fake_db):
    conn = guard.connect_readonly(fake_db)
    with pytest.raises(Exception):
        conn.execute("CREATE TABLE t (x)")
    conn.close()


def test_semicolon_inside_a_string_is_fine(fake_db):
    r = guard.run_query("SELECT 'a;b' AS x;", fake_db)
    assert r.rows == [("a;b",)]


def test_row_cap(fake_db):
    r = guard.run_query("SELECT pitch_uid FROM pitches", fake_db, max_rows=500)
    assert len(r.rows) == 500 and r.truncated


def test_timeout_stops_a_runaway_query(fake_db):
    slow = ("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) "
            "SELECT COUNT(*) FROM n")
    with pytest.raises(guard.QueryFailed, match="longer than"):
        guard.run_query(slow, fake_db, timeout_s=0.3)


# --- eval set ---------------------------------------------------------------

def test_eval_set_has_50_questions_and_every_gold_query_returns_rows(fake_db):
    items = load_eval()
    assert len(items) == 50
    for e in items:
        if e["sql"]:
            assert guard.run_query(e["sql"], fake_db).rows, f"#{e['id']} returns nothing"


def test_examples_in_the_prompt_all_run(fake_db):
    for e in llm.load_examples():
        guard.run_query(e["sql"], fake_db)


def test_matcher_ignores_column_order_and_extra_columns(fake_db):
    gold = guard.run_query("SELECT pitcher_name, k_pct FROM pitcher_season ORDER BY k_pct DESC LIMIT 5", fake_db)
    pred = guard.run_query("SELECT team, ROUND(k_pct, 2) AS k, pitcher_name FROM pitcher_season "
                           "ORDER BY k_pct DESC LIMIT 5", fake_db)
    assert results_match(gold, pred.rows, pred.columns)
    wrong = guard.run_query("SELECT pitcher_name, k_pct / 100 FROM pitcher_season ORDER BY k_pct DESC LIMIT 5", fake_db)
    assert not results_match(gold, wrong.rows, wrong.columns)


# --- the ask() loop with a fake model ----------------------------------------

class FakeClient:
    """Stands in for anthropic.Anthropic(); returns the queued answers."""
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        sql, note = self.answers.pop(0)
        return SimpleNamespace(
            stop_reason="end_turn", model="claude-opus-5-5",
            content=[SimpleNamespace(type="text", text=json.dumps({"sql": sql, "note": note}))],
            usage=SimpleNamespace(input_tokens=200, output_tokens=150,
                                  cache_creation_input_tokens=0, cache_read_input_tokens=6000),
        )


def test_ask_runs_the_sql_and_reports_cost(fake_db):
    client = FakeClient(("SELECT pitcher_name, k_pct FROM pitcher_season ORDER BY k_pct DESC LIMIT 3", "Latest season."))
    out = ask("top K% pitchers", fake_db, client=client, log=False)
    assert out["error"] is None and out["row_count"] == 3
    assert out["columns"] == ["pitcher_name", "k_pct"]
    assert 0 < out["cost_usd"] < 0.01   # well under a cent with a warm cache
    system = client.calls[0]["system"][0]
    assert system["cache_control"] == {"type": "ephemeral"}
    assert "pitcher_season" in system["text"] and "induced vertical break" in system["text"]


def test_ask_retries_once_after_a_sql_error(fake_db):
    client = FakeClient(("SELECT no_such_column FROM pitcher_season", ""),
                        ("SELECT COUNT(*) AS n FROM pitcher_season", "Fixed."))
    out = ask("how many pitchers", fake_db, client=client, log=False)
    assert out["attempts"] == 2 and out["error"] is None
    assert "no_such_column" in client.calls[1]["messages"][0]["content"]


def test_ask_never_retries_a_blocked_query(fake_db):
    client = FakeClient(("DELETE FROM pitches", ""))
    out = ask("delete everything", fake_db, client=client, log=False)
    assert out["error"].startswith("Blocked") and len(client.calls) == 1


def test_unanswerable_question_returns_the_models_reason(fake_db):
    client = FakeClient(("", "TrackMan doesn't record stolen bases."))
    out = ask("most stolen bases allowed", fake_db, client=client, log=False)
    assert "stolen bases" in out["error"] and out["rows"] == []


def test_schema_description_comes_from_the_live_database(fake_db):
    text = llm.describe_schema(fake_db)
    assert "TABLE pitch_type_season" in text and "VIEW pitch_events" in text
    assert "v_pitcher_season" not in text      # the slow views stay out of the prompt
    assert "2025" in text


# --- API --------------------------------------------------------------------

def test_api_ask_endpoint(use_fake_db, monkeypatch):
    from fastapi.testclient import TestClient
    from api.main import app
    fake = FakeClient(("SELECT COUNT(*) AS n FROM games", "Counted games."))
    monkeypatch.setattr(llm, "_client", fake)
    c = TestClient(app)
    assert c.get("/").status_code == 200
    r = c.post("/ask", json={"question": "how many games"})
    assert r.status_code == 200 and r.json()["rows"] == [[300]]
    assert c.post("/ask", json={"question": ""}).status_code == 422
