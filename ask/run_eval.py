"""Score the Ask tool on the 50-question eval set.

    python -m ask.run_eval --gold-only        # check every gold query runs (free)
    python -m ask.run_eval                    # ask Claude all 50 (costs ~$0.10-0.30)
    python -m ask.run_eval --ids 1 5 9        # just a few

A question counts as an exact answer when the model's result holds the same
rows as the gold query's result: same row count, and every gold column
matches some column of the model's table (same values, any order, numbers
within rounding). Extra columns are fine; coaches like context. An
unanswerable question passes when the model writes no SQL.

The report goes to reports/ask_eval.md, with per-question detail in
reports/ask_eval.jsonl.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from ask import guard
from ask.service import ask

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent / "reports"


def load_eval() -> list[dict]:
    with open(HERE / "eval_set.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _norm(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return str(v)


def _values_match(a, b) -> bool:
    a, b = _norm(a), _norm(b)
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 0.051 + 0.001 * abs(b)
    return a == b


def _column_matches(gold_col: list, pred_col: list) -> bool:
    if len(gold_col) != len(pred_col):
        return False
    if all(isinstance(_norm(v), (float, type(None))) for v in gold_col + pred_col):
        g = sorted(gold_col, key=lambda v: (v is None, v or 0))
        p = sorted(pred_col, key=lambda v: (v is None, v or 0))
        return all(_values_match(x, y) for x, y in zip(g, p))
    return Counter(map(_norm, gold_col)) == Counter(map(_norm, pred_col))


def results_match(gold: guard.QueryResult, pred_rows: list, pred_cols: list) -> bool:
    if len(gold.rows) != len(pred_rows):
        return False
    pred_columns = [[r[i] for r in pred_rows] for i in range(len(pred_cols))]
    for gi in range(len(gold.columns)):
        gcol = [r[gi] for r in gold.rows]
        if not any(_column_matches(gcol, pc) for pc in pred_columns):
            return False
    return True


def run(ids: list[int] | None, gold_only: bool) -> None:
    items = [e for e in load_eval() if not ids or e["id"] in ids]
    if gold_only:
        bad = 0
        for e in items:
            if not e["sql"]:
                print(f"#{e['id']:>2} (unanswerable)")
                continue
            r = guard.run_query(e["sql"])
            flag = "" if r.rows else "   <-- returns no rows on this database"
            bad += not r.rows
            print(f"#{e['id']:>2} {len(r.rows):>3} rows {r.elapsed_ms:7.0f} ms  {e['question'][:60]}{flag}")
        print(f"\n{len(items) - bad}/{len(items)} gold queries return rows")
        return

    REPORTS.mkdir(exist_ok=True)
    details, cost, passed = [], 0.0, 0
    started = time.time()
    for e in items:
        try:
            out = ask(e["question"], log=False)
        except Exception as ex:  # one broken question shouldn't stop the run
            out = {"sql": "", "error": f"{type(ex).__name__}: {ex}", "rows": [], "columns": [], "cost_usd": 0}
        if not e["sql"]:
            ok = not out.get("sql")
        elif out.get("error") or not out.get("sql"):
            ok = False
        else:
            gold = guard.run_query(e["sql"])
            ok = results_match(gold, out["rows"], out["columns"])
        passed += ok
        cost += out.get("cost_usd") or 0
        details.append({"id": e["id"], "question": e["question"], "pass": ok, "gold_sql": e["sql"],
                        "model_sql": out.get("sql"), "note": out.get("note"), "error": out.get("error"),
                        "cost_usd": out.get("cost_usd"), "tags": e["tags"]})
        print(f"#{e['id']:>2} {'PASS' if ok else 'FAIL'}  ${out.get('cost_usd') or 0:.4f}  {e['question'][:60]}")

    n = len(items)
    with open(REPORTS / "ask_eval.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(d) + "\n" for d in details)
    fails = [d for d in details if not d["pass"]]
    by_tag = Counter(t for d in details for t in d["tags"])
    tag_pass = Counter(t for d in details if d["pass"] for t in d["tags"])
    lines = [
        "# Ask the data: eval report", "",
        f"Run {time.strftime('%Y-%m-%d %H:%M')}, model `{out.get('model', '?')}`, {n} questions, "
        f"{time.time() - started:.0f} s.", "",
        f"**Exact-answer rate: {passed}/{n} ({100 * passed / n:.0f}%)**", "",
        f"Total API cost ${cost:.3f}, or ${cost / n:.4f} per question.", "",
        "| Tag | Passed |", "|---|---|",
        *[f"| {t} | {tag_pass[t]}/{c} |" for t, c in sorted(by_tag.items())], "",
        "## Misses", "",
    ]
    for d in fails:
        lines += [f"### #{d['id']}: {d['question']}", "",
                  f"Error: {d['error']}" if d["error"] else f"Note: {d['note']}", "",
                  "Model SQL:", "```sql", d["model_sql"] or "(none)", "```",
                  "Gold SQL:", "```sql", d["gold_sql"] or "(none: unanswerable)", "```", ""]
    (REPORTS / "ask_eval.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{passed}/{n} exact answers, ${cost:.3f} total. Report: {REPORTS / 'ask_eval.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold-only", action="store_true")
    ap.add_argument("--ids", type=int, nargs="*")
    a = ap.parse_args()
    run(a.ids, a.gold_only)
