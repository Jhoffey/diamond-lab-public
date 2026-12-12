"""Ask a question, get SQL and a table. The API and the eval both call ask().

If the first SQL fails (bad column, timeout), the error goes back to the
model once so it can fix it. Every answer reports what it cost.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ask import guard, llm

LOG = Path(__file__).resolve().parent.parent / "data" / "ask_log.jsonl"


def ask(question: str, db_path: Path | None = None, client=None, retries: int = 1,
        log: bool = True) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("ask a question")
    if len(question) > 500:
        raise ValueError("keep the question under 500 characters")
    db_path = Path(db_path or guard.db_path_from_url())
    messages: list[dict] = [{"role": "user", "content": question}]
    gens: list[llm.Generation] = []
    out: dict = {}
    for attempt in range(retries + 1):
        gen = llm.generate_sql(messages, db_path, client=client)
        gens.append(gen)
        out = {"question": question, "sql": gen.sql, "note": gen.note, "attempts": attempt + 1}
        if not gen.sql:
            out.update(columns=[], rows=[], row_count=0, truncated=False,
                       error=gen.note or "This question can't be answered from the data.")
            break
        try:
            out.update(guard.run_query(gen.sql, db_path).as_dict())
            out["error"] = None
            break
        except guard.UnsafeSQL as e:
            out.update(columns=[], rows=[], row_count=0, truncated=False, error=f"Blocked: {e}")
            break  # never retry a refused query; that's the guardrail working
        except guard.QueryFailed as e:
            out.update(columns=[], rows=[], row_count=0, truncated=False, error=str(e))
            # A fresh single-turn request (not a replayed assistant turn), so
            # the retry never edits the model's earlier output.
            messages = [{"role": "user", "content": (
                f"{question}\n\nA first attempt wrote this SQL:\n{gen.sql}\n\n"
                f"It failed in SQLite with: {e}\nWrite a corrected query for the same question.")}]
    out["cost_usd"] = round(sum(g.cost_usd for g in gens), 5)
    out["model"] = gens[-1].model
    out["tokens"] = {
        "input": sum(g.input_tokens for g in gens),
        "cache_write": sum(g.cache_write_tokens for g in gens),
        "cache_read": sum(g.cache_read_tokens for g in gens),
        "output": sum(g.output_tokens for g in gens),
    }
    if log:
        _log(out)
    return out


def _log(out: dict) -> None:
    try:
        LOG.parent.mkdir(exist_ok=True)
        rec = {k: out.get(k) for k in ("question", "sql", "error", "row_count", "cost_usd", "model", "tokens")}
        rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass
