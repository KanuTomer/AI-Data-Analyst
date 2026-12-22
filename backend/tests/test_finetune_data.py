"""The training data must not contain benchmark questions, and every query in it must work."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from finetune.build import NAMES, OUT, rows_of, run, sensible
from finetune.leakcheck import LeakChecker, meaning

# Benchmark questions (tune half) asked again in other words, with the SQL written another way.
PARAPHRASES = [
    ("Count the consignments that got cancelled.", "SELECT count(shipment_id) AS n FROM shipments WHERE status = 'cancelled'"),
    ("Which carriers run HCV trucks?", "SELECT name FROM transporters WHERE vehicle_type = 'HCV' ORDER BY name"),
    ("Split our client base by type, with a head count.", "SELECT segment, count(customer_id) FROM customers GROUP BY 1"),
    ("For off-highway tyres, how heavy is a typical order?",
     "SELECT round(avg(weight_tonnes), 2) FROM orders WHERE product_category = 'Off-highway tyres'"),
    ("What did we spend on freight in calendar 2025?",
     "SELECT sum(freight_cost_inr) FROM shipments WHERE dispatched_at BETWEEN '2025-01-01' AND '2025-12-31 23:59:59'"),
    ("Who are the three biggest buyers by weight?",
     "SELECT c.name, sum(o.weight_tonnes) t FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
     "GROUP BY c.customer_id, c.name ORDER BY t DESC LIMIT 3"),
    ("Cost to move one tonne, light against medium against heavy trucks?",
     "SELECT t.vehicle_type, sum(s.freight_cost_inr) / sum(o.weight_tonnes) FROM transporters t JOIN shipments s "
     "ON s.transporter_id = t.transporter_id JOIN orders o ON o.order_id = s.order_id WHERE s.status != 'cancelled' GROUP BY 1"),
    ("How many towns can every hub reach?",
     "SELECT d.name, count(DISTINCT destination_city) FROM distribution_centres d JOIN routes r ON r.origin_dc_id = d.dc_id GROUP BY d.name"),
    ("Tyres in a normal order, per product line?",
     "SELECT product_category, avg(quantity_units) FROM orders GROUP BY product_category"),
    ("How often are we late for dealers, fleets and OEMs?",
     "SELECT c.segment, round(100.0 * count(*) FILTER (WHERE s.delivered_at::date > o.promised_delivery_date) / count(*), 2) "
     "FROM shipments s JOIN orders o USING (order_id) JOIN customers c USING (customer_id) WHERE s.status = 'delivered' GROUP BY c.segment"),
    ("Stuff that has left, hasn't arrived and should have by now: count and weight?",
     "SELECT count(*), sum(o.weight_tonnes) FROM orders o JOIN shipments s USING (order_id) "
     "WHERE s.delivered_at IS NULL AND s.status = 'in_transit' AND o.promised_delivery_date <= DATE '2026-11-29'"),
    ("Total number of promises we've failed to keep on delivery dates?",
     "SELECT sum((s.delivered_at::date > o.promised_delivery_date)::int) FROM shipments s JOIN orders o USING (order_id)"),
    ("Name our top five accounts in 2025 on tonnage.",
     "SELECT c.name, sum(o.weight_tonnes) AS tonnes FROM orders o JOIN customers c USING (customer_id) "
     "WHERE extract(year FROM o.order_date) = 2025 GROUP BY c.customer_id, c.name ORDER BY tonnes DESC LIMIT 5"),
    # The same question about another year or another haulier is still the same question.
    ("Which months of 2025 had how many late arrivals?",
     "SELECT date_trunc('month', s.delivered_at) AS m, count(*) FROM shipments s JOIN orders o USING (order_id) "
     "WHERE s.delivered_at::date > o.promised_delivery_date AND s.delivered_at < '2026-01-01' GROUP BY 1"),
    ("How many cancelled orders did each carrier have in 2026?",
     "SELECT t.name, count(*) FROM shipments s JOIN transporters t USING (transporter_id) WHERE s.status = 'cancelled' GROUP BY t.name"),
    ("How many late deliveries were there from our Pune DC in September 2026?", ""),
]

DIFFERENT = [
    ("Which hubs were above 80% of capacity on more than five days in June 2026?", ""),
    ("Which hauliers based in Jaipur took the longest, on average, to reach Kerala?",
     "SELECT t.name, round(avg(extract(epoch FROM s.delivered_at - s.dispatched_at) / 86400)::numeric, 2) AS days FROM shipments s "
     "JOIN transporters t USING (transporter_id) JOIN routes r USING (route_id) WHERE s.status = 'delivered' "
     "AND t.hq_city = 'Jaipur' AND r.destination_state = 'Kerala' GROUP BY t.name ORDER BY days DESC"),
    ("Show the notes that mention heavy rain on lanes into Madurai.", ""),
]


@pytest.fixture(scope="module")
def checker():
    return LeakChecker.load(rows_of, NAMES)


@pytest.mark.parametrize("question,sql", PARAPHRASES, ids=lambda v: v[:40])
def test_a_reworded_benchmark_question_is_caught(checker, question, sql):
    assert checker.problem(question, sql, rows_of(sql) if sql else None)


@pytest.mark.parametrize("question,sql", DIFFERENT, ids=lambda v: v[:40])
def test_a_different_question_is_allowed(checker, question, sql):
    assert checker.problem(question, sql, rows_of(sql) if sql else None) is None


def test_every_benchmark_question_is_compared_and_held_out_ones_are_not_named(checker):
    ids = [r.id for r in checker.references]
    assert sum(i.startswith("benchmark:") for i in ids) == 50 and sum(i.startswith("benchmark_v2:") for i in ids) == 60
    assert sum(r.held_out for r in checker.references) == 50
    held_out = next(r for r in checker.references if r.held_out and r.results)
    checker = LeakChecker([held_out], NAMES)
    assert checker.problem("zzz", "SELECT 1", held_out.results[0]) == "result: a held-out question"


def test_meaning_ignores_dates_names_and_layout():
    a = "SELECT t.name, count(*) FROM shipments s JOIN transporters t USING (transporter_id) WHERE s.dispatched_at >= '2025-01-01' GROUP BY t.name"
    b = ("SELECT carriers.name AS who, count(*) AS n FROM transporters carriers JOIN shipments USING (transporter_id) "
         "WHERE dispatched_at < '2026-07-01' GROUP BY 1 ORDER BY 2 DESC LIMIT 3")
    assert meaning(a) == meaning(b)
    assert meaning(a) != meaning(a.replace("t.name", "t.vehicle_type"))


def _examples(name):
    return [json.loads(line) for line in (OUT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("name", ["train", "valid", "valid_seen"])
def test_saved_training_data_is_clean(checker, name):
    examples = _examples(name)
    with ThreadPoolExecutor(8) as pool:  # results are cached, so this only makes the loop below faster
        list(pool.map(run, {m["tool_calls"][0]["function"]["arguments"]["sql"] for e in examples for m in e["messages"]
                            if m["role"] == "assistant" and "sql" in m["tool_calls"][0]["function"]["arguments"]}))
    for example in examples:
        question = example["messages"][0]["content"]
        *_, final = [m["tool_calls"][0]["function"]["arguments"] for m in example["messages"] if m["role"] == "assistant"]
        sqls = [m["tool_calls"][0]["function"]["arguments"]["sql"] for m in example["messages"]
                if m["role"] == "assistant" and m["learn"] and m["tool_calls"][0]["function"]["name"] == "run_sql"]
        for sql in sqls or [""]:
            rows = rows_of(sql) if sql else []  # raises if the query is unsafe or fails
            assert not sql or sensible(run(sql), empty_ok=final["status"] == "cannot_answer") is None, question
            assert checker.problem(question, sql, rows) is None, question


def test_validation_templates_are_not_in_training():
    trained = {e["template"] for e in _examples("train")}
    assert trained.isdisjoint({e["template"] for e in _examples("valid")})
    questions = [e["messages"][0]["content"].lower() for n in ("train", "valid", "valid_seen") for e in _examples(n)]
    assert len(questions) == len(set(questions))
