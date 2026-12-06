"""Layer 1: the SQL validator. Pure parsing, no database needed."""

import pytest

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
