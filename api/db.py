"""Read-only query helper for the API's fixed endpoints (the Ask endpoint
has its own stricter path in ask/guard.py)."""
from __future__ import annotations

import sqlite3

from ask.guard import connect_readonly


def rows(sql: str, params: dict | tuple = ()) -> list[dict]:
    conn = connect_readonly()
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, params)]
    finally:
        conn.close()


def table_exists(name: str) -> bool:
    return bool(rows("SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name = ?", (name,)))


def latest_season() -> int:
    return rows("SELECT MAX(season) AS s FROM games")[0]["s"]
