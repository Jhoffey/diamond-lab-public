"""Run model-written SQL safely: read-only, SELECT only, time and row limits.

Four layers, so no single mistake opens a hole:

1. The text must start with SELECT or WITH and be one statement.
2. The database is opened read-only (SQLite `mode=ro`, plus
   `PRAGMA query_only`). SQLite has no users, so this is its version of
   "a read-only DB user". On Postgres you'd connect as a role that only
   has SELECT grants.
3. An authorizer callback vetoes every action except reading tables and
   calling functions, so even a statement that slipped past (1) can't
   write, ATTACH another file, or run a PRAGMA.
4. A progress handler stops any query that runs past the time limit, and
   only the first `max_rows` rows are ever fetched.
"""
from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import config

MAX_ROWS = 500
TIMEOUT_S = 5.0

ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}
BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}


class UnsafeSQL(ValueError):
    """The SQL was refused before it ran."""


class QueryFailed(RuntimeError):
    """The SQL ran but SQLite raised (bad column, timeout, ...)."""


@dataclass
class QueryResult:
    sql: str
    columns: list[str]
    rows: list[tuple]
    truncated: bool
    elapsed_ms: float
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"sql": self.sql, "columns": self.columns, "rows": [list(r) for r in self.rows],
                "row_count": len(self.rows), "truncated": self.truncated,
                "elapsed_ms": round(self.elapsed_ms, 1), **self.extra}


def db_path_from_url(url: str | None = None) -> Path:
    url = url or config.DATABASE_URL
    if not url.startswith("sqlite:///"):
        raise ValueError("the Ask tool's guard is written for SQLite; see guard.py for Postgres notes")
    return Path(url.removeprefix("sqlite:///"))


_COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)


def check_sql(sql: str) -> str:
    """Return the cleaned SQL, or raise UnsafeSQL."""
    cleaned = sql.strip().rstrip(";").strip()
    bare = _COMMENT.sub(" ", cleaned).strip()
    if not bare:
        raise UnsafeSQL("empty query")
    first = bare.split(None, 1)[0].upper()
    if first not in ("SELECT", "WITH"):
        raise UnsafeSQL(f"only SELECT queries are allowed (got {first})")
    # A ';' left after stripping the trailing one means a second statement,
    # unless it sits inside a string literal.
    if ";" in re.sub(r"'(?:[^']|'')*'", "''", bare):
        raise UnsafeSQL("only one statement is allowed")
    return cleaned


def _authorizer(action, arg1, arg2, dbname, source):
    if action not in ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in BLOCKED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def connect_readonly(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or db_path_from_url())
    if not path.exists():
        raise FileNotFoundError(f"no database at {path}; load a season first")
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    conn.execute("PRAGMA query_only = ON")
    return conn


def run_query(sql: str, db_path: Path | None = None, max_rows: int = MAX_ROWS,
              timeout_s: float = TIMEOUT_S) -> QueryResult:
    sql = check_sql(sql)
    conn = connect_readonly(db_path)
    conn.set_authorizer(_authorizer)
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    start = time.monotonic()
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        columns = [d[0] for d in cur.description or []]
    except sqlite3.DatabaseError as e:
        msg = str(e)
        if "interrupted" in msg:
            msg = f"query took longer than {timeout_s:g} seconds and was stopped"
        elif "not authorized" in msg:
            raise UnsafeSQL("query tried to do something other than read data") from e
        raise QueryFailed(msg) from e
    finally:
        conn.close()
    return QueryResult(sql=sql, columns=columns, rows=rows[:max_rows],
                       truncated=len(rows) > max_rows,
                       elapsed_ms=(time.monotonic() - start) * 1000)
