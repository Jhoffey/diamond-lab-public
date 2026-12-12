# Ask the data

Type a question, Claude writes the SQL, the database answers.

```
pip install -r requirements.txt
set ANTHROPIC_API_KEY=sk-ant-...        (PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-...")
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000, type "lefty relievers in the SEC with 95+ velo and
a 35% whiff slider", and you get Claude's one-line read of the question, the
SQL it wrote, and the table.

## How it works

| Piece | File | What it does |
|---|---|---|
| Glossary | `glossary.md` | Which table answers what, units, codes, defaults ("IVB = induced vertical break, inches"). This is the file to edit when the model gets something wrong. |
| Examples | `examples.jsonl` | 10 question-to-SQL pairs shown to the model. |
| Prompt + call | `llm.py` | Instructions + live schema + glossary + examples (cached), question, JSON back: `{"sql", "note"}`. |
| Guardrails | `guard.py` | SELECT only, one statement, read-only connection, an authorizer that blocks writes/ATTACH/PRAGMA, 5-second timeout, 500-row cap. |
| Loop | `service.py` | Runs the SQL; on a SQL error, gives the model one retry with the error. Never retries a blocked query. Logs every question with its cost to `data/ask_log.jsonl`. |
| Eval | `eval_set.jsonl`, `run_eval.py` | 50 questions with known-correct SQL. |

## Guardrails, in order

1. Text check: must start with SELECT or WITH, one statement only.
2. The connection is SQLite `mode=ro` plus `PRAGMA query_only`. SQLite has
   no users, so this is its "read-only DB user". (On Postgres, connect as a
   role with only SELECT grants.)
3. An authorizer callback denies everything except reading and functions,
   so even a `WITH ... DELETE` that passes step 1 can't write.
4. A progress handler kills anything running past 5 seconds; only 501 rows
   are ever fetched and 500 shown.

## Eval

```
python -m ask.run_eval --gold-only     # free: checks all 50 gold queries run
python -m ask.run_eval                 # asks Claude all 50, writes reports/ask_eval.md
```

A question passes when the model's table has the same rows as the gold
table: same row count, and every gold column matches one of the model's
columns (numbers within rounding). Extra columns are fine. Question 50 is
unanswerable on purpose (stolen bases); it passes when the model declines.

The loop for improving it: run the eval, read the misses in the report, fix
the glossary (or add an example), run again. Don't copy eval questions into
`examples.jsonl`, or the score stops meaning anything.

Known noise: when two players tie at the LIMIT cutoff, the model may keep a
different one than the gold query, and that counts as a miss.

## Cost

Default model is Claude Opus 5.5 at low effort ($4 / $20 per million
tokens in/out). The fixed part of the prompt is about 4,000 tokens and is
cached, so after the first question it costs a tenth as much. Expect
roughly half a cent to two cents a question; every answer shows its own
cost, and `data/ask_log.jsonl` keeps the running record. To try a cheaper
model, set `ASK_MODEL=claude-sonnet-5-5` and rerun the eval to see if the
accuracy holds.

If Anthropic's safety filter ever declines a question, the call falls back
to another model automatically (`fallbacks="default"` in `llm.py`).
