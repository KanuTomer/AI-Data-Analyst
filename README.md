# LogiQuery — AI Data-Analyst Agent

Ask a logistics question in plain English and get back an answer, a result table, and the SQL that produced it. A tool-calling LLM agent writes the SQL, and every query passes through a layered safety tool before it reaches the database.

> Status: `0.2.0`. The database, safe query tool and agent loop are done. The benchmark and web app are next.

```text
> logiquery ask "Which transporter has the highest late-delivery rate?"

[answered] Thar Transport Services has the highest late-delivery rate at 38.32%
(2,194 late deliveries out of 5,725 delivered shipments).
gemini-3.5-flash-lite | 3 model calls, 2 queries (0 failed) | 4,754 tokens | 3.1 s
```

## How the agent works
An LLM in a loop with three tools. The model only asks for actions, and this code runs them ([`agent.py`](backend/logiquery/agent.py)).

1. The system prompt holds the data dictionary's overview: what the data is, its conventions (for example, "today" is 2026-11-30 and what counts as late), and the table list.
2. `describe_tables`: the model asks for the columns, types and meanings of only the tables it needs.
3. `run_sql`: runs one query through the safe query tool. If it fails, the error goes back to the model, which repairs the SQL (**self-repair**). After 3 failed queries the agent stops and says it could not answer.
4. `final_answer`: the model must finish with a status (`answered`, `cannot_answer` or `refused`), a short answer, and the SQL behind it. The user sees that SQL's result.

The model is behind a provider-neutral interface ([`llm.py`](backend/logiquery/llm.py)). Gemini is one adapter ([`gemini_client.py`](backend/logiquery/gemini_client.py)), and the tests use a scripted fake model, so the loop, retries and stop conditions are tested with no API cost. Every question is logged to `logs/agent.jsonl`, and every SQL attempt to `logs/queries.jsonl`.

## The data
Synthetic data for a tyre distribution network in India: 20 distribution centres, 15 transporters, 150 routes, 400 customers, 50,000 orders and shipments, and about 5,000 free-text shipment notes. All names are fictional and no company data is used. The generator is deterministic (`--seed`), so benchmark answers stay stable. It also plants patterns to find: transporter reliability differs, North-East routes and the monsoon months run late more often, demand peaks in October and November, and a few shipments are stuck in transit.

Every table and column is described in plain English in [`db/data_dictionary.yaml`](db/data_dictionary.yaml).

## Security: defence in depth
| Layer | What it does | Proven by |
|---|---|---|
| SQL validation (`sqlglot`) | Allows exactly one `SELECT` over allow-listed tables. Blocks writes, DDL, `SELECT INTO`, `FOR UPDATE`, `SET`, stacked statements, system catalogs, and functions like `pg_sleep` or `query_to_xml`. Runs the SQL as sqlglot regenerates it, so comments are stripped. | `test_validator.py` |
| Row cap | Adds or caps `LIMIT` (default 1,000 rows) and reports truncation. | `test_row_cap_truncates_large_results` |
| Timeout | A `statement_timeout` on every query (5 s by default). | `test_timeout_cancels_heavy_query` |
| Read-only transaction | Every query runs in a `READ ONLY` transaction. | `safe_query._execute` |
| Read-only database role | `logiquery_ro` can only `SELECT` allow-listed tables, even if the layers above fail. | `test_read_only_role_*` |
| Retry limit | The agent stops after 3 failed queries or 10 model calls. | `test_gives_up_after_retry_limit`, `test_stops_at_max_steps` |
| Honest failure | Unsafe requests are refused and unanswerable ones say what is missing, rather than guessing. | `dev-09`, `dev-10` |
| Audit log | Every attempt, accepted or rejected, is written to `logs/queries.jsonl`. | `test_every_attempt_is_logged` |
| Prompt-injection row | One shipment note contains planted instructions, and the system prompt tells the model that tool results are data. | Benchmark (coming in week 4) |

## Development results
The 10 questions in [`eval/dev_questions.yaml`](eval/dev_questions.yaml) are used while building, so they are not an honest accuracy measure. The week-4 benchmark adds 40–60 questions, including a held-out set that is never tuned against.

| Date | Model | Dev questions passed | Avg tokens per question |
|---|---|---|---|
| 2026-12-07 | `gemini-3.5-flash-lite` | 10 / 10 | about 4,800 |

An answer passes if its status is the expected one and its result contains the reference SQL's result. Row order, extra columns and rounding are allowed ([`compare.py`](backend/logiquery/compare.py)).

## Setup
Needs Python 3.11 or later, Docker, and a Gemini API key from Google AI Studio.

```powershell
Copy-Item .env.example .env   # then add GEMINI_API_KEY
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
docker compose up -d --wait
.\.venv\Scripts\python.exe data\generate.py
.\.venv\Scripts\python.exe -m pytest
```

Ask a question, or run the dev questions:

```powershell
.\.venv\Scripts\logiquery.exe ask "Which routes into the North-East run late most often?" --trace
.\.venv\Scripts\logiquery.exe dev
```

The model defaults to `gemini-3.5-flash-lite`. Change it with `GEMINI_MODEL` in `.env` or `--model`. The free tier allows 15 requests a minute, so the client waits when Gemini asks it to.

Sanity-check the data: `psql "postgresql://postgres:postgres@localhost:5433/logiquery" -f db/checks.sql`

## Roadmap
- [x] Week 1: synthetic data, schema and data dictionary
- [x] Week 2: safe query tool and its tests
- [x] Week 3: Gemini function-calling agent loop with self-repair
- [ ] Week 4: a 40–60 question benchmark scored on execution accuracy
- [ ] Week 5: FastAPI and React web app
- [ ] Week 6: CI, deployment and results write-up
