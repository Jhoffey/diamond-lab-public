"""Question -> SQL with Claude.

The prompt is: instructions + the live database schema + the glossary +
10 worked examples, then the question. Everything but the question is the
same on every call, so it is marked for prompt caching: after the first
question, that ~6k-token block is read from cache at a tenth of the price.

Needs an Anthropic API key in ANTHROPIC_API_KEY (or a profile from
`ant auth login`). ASK_MODEL and ASK_EFFORT override the defaults below.
"""
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent

MODEL = os.environ.get("ASK_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("ASK_EFFORT", "low")   # SQL for a known schema rarely needs deep thought

# US$ per million tokens: (input, output). Cache writes bill at 1.25x input,
# cache reads at 0.05x input. From Anthropic's price list, Nov 2026.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

INSTRUCTIONS = """You turn a baseball coach's or analyst's question into one SQLite query \
against the diamond-lab database described below.

Rules:
- Write exactly one read-only SELECT (a WITH ... SELECT is fine). Never write \
INSERT, UPDATE, DELETE, CREATE, DROP, PRAGMA or ATTACH; they are blocked anyway.
- Use only the tables and columns listed in the schema. SQLite dialect: no \
ILIKE, no FILTER on window functions, use ROUND(x, 1), boolean flags are 0/1.
- Prefer the season summary tables over aggregating pitches yourself.
- Follow the glossary's defaults for season, sample-size minimums, ordering \
and LIMIT when the question doesn't say.
- Return at most 500 rows.
- If the question can't be answered from this data (for example it needs \
stats TrackMan doesn't record, like stolen bases or college GPA), set sql to \
an empty string and explain why in note.
- note: one short sentence a coach would understand, saying any assumption \
you made (season, minimum sample, how you read an ambiguous word). No SQL in it."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "sql": {"type": "string"},
        "note": {"type": "string"},
    },
    "required": ["sql", "note"],
    "additionalProperties": False,
}


def describe_schema(db_path: Path) -> str:
    """CREATE statements for the tables and views, read from the database
    itself so the prompt can't drift from the real schema. Summary tables
    were made with CREATE TABLE AS, so their columns are listed instead."""
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        objs = conn.execute(
            "SELECT type, name, sql FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
            "AND name NOT LIKE 'staging_%' AND name NOT LIKE 'v\\_%' ESCAPE '\\' ORDER BY name"
        ).fetchall()
        parts = []
        for kind, name, sql in objs:
            cols = conn.execute(f"PRAGMA table_info({name})").fetchall()
            col_list = ",\n".join(f"    {c[1]} {c[2] or ''}".rstrip() for c in cols)
            label = "VIEW" if kind == "view" else "TABLE"
            parts.append(f"{label} {name} (\n{col_list}\n);")
        seasons = [r[0] for r in conn.execute("SELECT DISTINCT season FROM games ORDER BY season")]
    finally:
        conn.close()
    return "\n\n".join(parts) + f"\n\n-- Seasons in the database: {seasons}"


def load_examples() -> list[dict]:
    with open(HERE / "examples.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=4)
def system_prompt(db_path: str) -> str:
    glossary = (HERE / "glossary.md").read_text(encoding="utf-8")
    examples = "\n\n".join(
        f"<example>\nQuestion: {e['question']}\nSQL:\n{e['sql']}\n</example>" for e in load_examples()
    )
    return (f"{INSTRUCTIONS}\n\n<schema>\n{describe_schema(Path(db_path))}\n</schema>\n\n"
            f"<glossary>\n{glossary}\n</glossary>\n\n<examples>\n{examples}\n</examples>")


@dataclass
class Generation:
    sql: str
    note: str
    model: str
    input_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    output_tokens: int

    @property
    def cost_usd(self) -> float:
        inp, out = PRICES.get(self.model, PRICES["claude-opus-5-5"])
        return (self.input_tokens * inp + self.cache_write_tokens * inp * 1.25
                + self.cache_read_tokens * inp * 0.05 + self.output_tokens * out) / 1e6


class AskRefused(RuntimeError):
    pass


_client = None


def _get_client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic()
    return _client


def generate_sql(messages: list[dict], db_path: Path, client=None) -> Generation:
    """One call to Claude. `messages` is the question, plus a failed attempt
    and its error when the model gets a second try."""
    client = client or _get_client()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=4000,
        system=[{"type": "text", "text": system_prompt(str(db_path)),
                 "cache_control": {"type": "ephemeral"}}],
        messages=messages,
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        # If a safety classifier declines, the API retries on a fallback
        # model inside the same call instead of failing the question.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise AskRefused("the model declined to answer this question")
    text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"model returned something other than JSON: {text[:200]!r}") from e
    u = response.usage
    return Generation(
        sql=data.get("sql", "").strip(), note=data.get("note", "").strip(),
        model=getattr(response, "model", MODEL),
        input_tokens=u.input_tokens or 0,
        cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
        output_tokens=u.output_tokens or 0,
    )
