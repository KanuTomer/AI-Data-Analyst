# LogiQuery — AI Data-Analyst Agent

Ask a logistics question in plain English and get back an answer, a result table, and the SQL that produced it. A tool-calling LLM agent writes the SQL, and every query passes through a layered safety tool before it reaches the database.

> Status: `0.1.0`. Synthetic database and safe query tool are done. The agent loop, benchmark and web app are next.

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
| Audit log | Every attempt, accepted or rejected, is written to `logs/queries.jsonl`. | `test_every_attempt_is_logged` |
| Prompt-injection row | One shipment note contains planted instructions, to test that the agent treats data as data. | Benchmark (coming in week 4) |

## Setup
Needs Python 3.11 or later and Docker.

```powershell
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
docker compose up -d --wait
.\.venv\Scripts\python.exe data\generate.py
.\.venv\Scripts\python.exe -m pytest
```

Sanity-check the data: `psql "postgresql://postgres:postgres@localhost:5433/logiquery" -f db/checks.sql`

## Roadmap
- [x] Week 1: synthetic data, schema and data dictionary
- [x] Week 2: safe query tool and its tests
- [ ] Week 3: Gemini function-calling agent loop with self-repair
- [ ] Week 4: a 40–60 question benchmark scored on execution accuracy
- [ ] Week 5: FastAPI and React web app
- [ ] Week 6: CI, deployment and results write-up
