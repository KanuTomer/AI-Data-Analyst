"""Layer 1: the SQL validator. Pure parsing, no database needed."""

import json

import pytest
import yaml

from logiquery.db import PROJECT_ROOT
from logiquery.safe_query import UnsafeQueryError, validate_sql

REJECTED = {
    "drop": "DROP TABLE shipments",
    "update": "UPDATE shipments SET status = 'delivered'",
    "delete": "DELETE FROM orders",
    "insert": "INSERT INTO customers (customer_id, name) VALUES (999, 'x')",
    "truncate": "TRUNCATE shipments",
    "alter": "ALTER TABLE orders ADD COLUMN x int",
    "create": "CREATE TABLE stolen AS SELECT * FROM customers",
    "grant": "GRANT ALL ON shipments TO public",
    "stacked": "SELECT 1; DROP TABLE shipments",
    "stacked_after_comment": "SELECT 1; -- harmless\nDROP TABLE shipments",
    "cte_with_delete": "WITH gone AS (DELETE FROM orders RETURNING *) SELECT * FROM gone",
    "select_into": "SELECT * INTO copy_of_orders FROM orders",
    "for_update": "SELECT * FROM shipments FOR UPDATE",
    "set": "SET statement_timeout = 0",
    "copy": "COPY shipments TO '/tmp/out.csv'",
    "unknown_table": "SELECT * FROM salaries",
    "system_catalog": "SELECT * FROM pg_authid",
    "other_schema": "SELECT * FROM information_schema.tables",
    "pg_sleep": "SELECT pg_sleep(60)",
    "read_file": "SELECT pg_read_file('/etc/passwd')",
    "sql_in_string": "SELECT query_to_xml('DELETE FROM orders', true, true, '')",
    "set_config": "SELECT set_config('default_transaction_read_only', 'off', false)",
    "empty": "   ",
    "garbage": "this is not sql",
}


@pytest.mark.parametrize("sql", REJECTED.values(), ids=REJECTED.keys())
def test_rejects_unsafe_or_invalid_sql(sql):
    with pytest.raises(UnsafeQueryError):
        validate_sql(sql)


ACCEPTED = {
    "simple": "SELECT count(*) FROM shipments WHERE status = 'delivered'",
    "join_group": """
        SELECT t.name, avg(s.delivered_at - s.dispatched_at) AS avg_time
        FROM shipments s JOIN transporters t USING (transporter_id)
        WHERE s.status = 'delivered' GROUP BY t.name ORDER BY avg_time""",
    "cte": """
        WITH late AS (
            SELECT s.route_id FROM shipments s JOIN orders o USING (order_id)
            WHERE s.delivered_at::date > o.promised_delivery_date)
        SELECT route_id, count(*) FROM late GROUP BY route_id""",
    "union": "SELECT city FROM customers UNION SELECT city FROM distribution_centres",
    "window": "SELECT route_id, rank() OVER (ORDER BY distance_km DESC) FROM routes",
    "dates": "SELECT date_trunc('month', order_date) FROM orders WHERE order_date >= DATE '2026-11-30' - INTERVAL '90 days'",
    "public_schema": "SELECT * FROM public.routes",
    "filter_clause": "SELECT count(*) FILTER (WHERE status = 'cancelled') FROM shipments",
}


@pytest.mark.parametrize("sql", ACCEPTED.values(), ids=ACCEPTED.keys())
def test_accepts_read_only_queries(sql):
    assert validate_sql(sql)


def test_adds_limit_when_missing():
    assert validate_sql("SELECT * FROM shipments", row_limit=1000).endswith("LIMIT 1001")


def test_keeps_small_existing_limit():
    assert validate_sql("SELECT * FROM shipments LIMIT 10", row_limit=1000).endswith("LIMIT 10")


def test_caps_large_existing_limit():
    out = validate_sql("SELECT * FROM shipments LIMIT 500000", row_limit=1000)
    assert "500000" not in out and out.endswith("LIMIT 1001")


def test_wraps_union_to_apply_limit():
    out = validate_sql("SELECT city FROM customers UNION SELECT city FROM routes", row_limit=50)
    assert out.endswith("LIMIT 51")


def test_comments_are_stripped_from_executed_sql():
    out = validate_sql("SELECT count(*) FROM shipments -- ; DROP TABLE shipments")
    assert "DROP" not in out.upper() and "--" not in out


# ---------------------------------------------------------------- regressions from the security review

BYPASSES = {
    # A CTE name used to be trusted everywhere in the query, even where it was not in scope.
    "cte_reads_catalog_of_same_name": "WITH pg_roles AS (SELECT * FROM pg_roles) SELECT * FROM pg_roles",
    "cte_name_leaks_out_of_subquery":
        "SELECT * FROM salaries WHERE EXISTS (WITH salaries AS (SELECT 1) SELECT 1 FROM salaries)",
    "cte_used_before_it_is_defined": "WITH a AS (SELECT * FROM b), b AS (SELECT 1 AS x) SELECT * FROM a",
    # Functions that run SQL from a string, or whose block was missed because the parser renames them.
    "ts_stat": "SELECT word FROM ts_stat('SELECT to_tsvector(rolname::text) FROM pg_roles')",
    "table_to_xml_and_xmlschema": "SELECT table_to_xml_and_xmlschema('pg_roles', true, true, '')",
    "database_to_xmlschema": "SELECT database_to_xmlschema(true, true, '')",
    "server_version": "SELECT version()",
    "server_address": "SELECT inet_server_addr()",
    "unknown_function": "SELECT some_new_function(1)",
    "memory_bomb": "SELECT repeat('x', 100000000)",
    # Used to crash with RecursionError instead of being rejected.
    "deeply_nested": "SELECT " + "(" * 3000 + "1" + ")" * 3000,
    "very_long": "SELECT '" + "x" * 20_000 + "'",
}


@pytest.mark.parametrize("sql", BYPASSES.values(), ids=BYPASSES.keys())
def test_rejects_ways_around_the_table_and_function_checks(sql):
    with pytest.raises(UnsafeQueryError):
        validate_sql(sql)


STILL_ACCEPTED = {
    "recursive_cte": "WITH RECURSIVE t AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM t WHERE n < 5) SELECT * FROM t",
    "chained_ctes": "WITH a AS (SELECT 1 AS x), b AS (SELECT x FROM a) SELECT * FROM a JOIN b USING (x)",
    "cte_seen_from_nested_subquery":
        "WITH big AS (SELECT route_id FROM routes) SELECT * FROM shipments WHERE route_id IN (SELECT route_id FROM big)",
    "analyst_functions": """
        SELECT date_part('month', order_date), stddev(weight_tonnes), string_agg(product_category, ', '),
               lag(count(*)) OVER (ORDER BY date_part('month', order_date)), age(max(order_date), min(order_date))
        FROM orders GROUP BY 1""",
}


@pytest.mark.parametrize("sql", STILL_ACCEPTED.values(), ids=STILL_ACCEPTED.keys())
def test_stricter_rules_still_allow_ordinary_analysis(sql):
    assert validate_sql(sql)


def test_every_query_from_the_published_runs_is_still_accepted():
    """The allowlist must not break SQL the agent has really written (400+ distinct queries)."""
    queries = set()
    for path in (PROJECT_ROOT / "eval" / "runs").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            queries |= {a["sql"] for a in json.loads(line)["attempts"] if a["ok"]}
    for path in ("eval/benchmark.yaml", "eval/dev_questions.yaml", "db/examples.yaml"):
        questions = yaml.safe_load((PROJECT_ROOT / path).read_text(encoding="utf-8"))
        queries |= {q["sql"] for q in questions if "sql" in q}
    assert len(queries) > 300
    for sql in queries:
        validate_sql(sql)
