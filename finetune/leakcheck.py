"""Stop benchmark questions, or close copies of them, from getting into the training data.

A candidate is rejected if any one of these holds against any benchmark question:

1. wording - the questions share most of their meaningful words, after synonyms are merged
             ("haulier" = "transporter") and dates, numbers and names are masked;
2. meaning - the SQL measures the same thing, grouped and filtered by the same columns. Only
             the dates or names differ, so it is the same question asked about something else;
3. result  - the SQL returns the same table. This catches rewording that the first two miss.

Every question is checked, held-out ones included. Rejections name only the rule for held-out
questions, never the question, so nobody tunes the templates against them.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import sqlglot
import yaml
from sqlglot import exp

from logiquery.compare import results_match

ROOT = Path(__file__).resolve().parents[1]
WORDING_LIMIT = 0.6

_SYNONYMS = {
    "transporter": "haulier carrier transporters hauliers carriers trucker company companies firm firms",
    "shipment": "consignment consignments shipments load loads trip trips",
    "dc": "hub hubs dcs warehouse warehouses distribution centre centres center centers depot",
    "lane": "lanes route routes",
    "late": "overdue delayed delay delays slip slips slipped broken lateness",
    "deliver": "delivered delivery deliveries delivering arrive arrived arrives arriving",
    "dispatch": "dispatched sent shipped despatched",
    "zone": "zones region regions",
    "customer": "customers buyer buyers client clients",
    "cost": "costs spend spent spending bill freight paid pay price",
    "rate": "percentage percent share proportion pct fraction",
    "most": "highest biggest largest top maximum max greatest",
    "least": "lowest smallest fewest minimum min",
    "average": "mean avg averages typical typically usual usually normally",
    "category": "categories type types kind kinds class classes",
    "tonne": "tonnes tonnage weight ton tons",
    "month": "months monthly", "day": "days daily", "order": "orders ordered placed",
    "truck": "trucks vehicle vehicles", "many": "number count total", "city": "cities", "tyre": "tyres tires",
    "transit": "road pipeline", "cancel": "cancelled cancellation canceled", "longest": "slowest", "shortest": "fastest quickest",
}
_CANON = {word: key for key, words in _SYNONYMS.items() for word in [key, *words.split()]}
_STOP = frozenset("""
    a an the of in on at to for by from with and or is are was were be been do does did we our us i it its that this
    these those which what who when where how give show list tell me please can you each every per their they has have
    had there any all as between into out s name find want need get make so far than
""".split())


def words(question: str, names: frozenset[str] = frozenset()) -> Counter[str]:
    """Meaningful words with synonyms merged and particulars (dates, numbers, names) masked."""
    text = question.lower().replace("on-time", "ontime").replace("on time", "ontime")
    text = re.sub(r"\b(q[1-4]|h[12]|fy)\b[\d\s-]*|\b\d[\d,.-]*%?", " <n> ", text)
    text = re.sub(r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b", " <n> ", text)
    out = []
    for w in re.findall(r"<n>|[a-z]+", text):
        if w in names:
            w = "<name>"
        if w not in _STOP:
            out.append(_CANON.get(w, w))
    return Counter({w: 1 for w in out if w != "<n>"})  # dates alone never make two questions alike


def wording_similarity(a: Counter[str], b: Counter[str]) -> float:
    """Shared words as a fraction of all words used in either question (Jaccard)."""
    union = sum((a | b).values())
    return sum((a & b).values()) / union if union else 0.0


_DATES = {"dispatched_at", "delivered_at", "order_date", "created_at"}
_COMPARISONS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.ILike, exp.In, exp.Between)


@lru_cache(maxsize=20_000)
def meaning(sql: str) -> frozenset:
    """What a query measures, groups by and filters on, without its literals, layout or sort order.

    Date limits and shipment status are left out: a different period does not make a new question.
    """
    tree = sqlglot.parse_one(sql, read="postgres")

    def columns(node: exp.Expression) -> frozenset[str]:
        return frozenset(c.name.lower() for c in node.find_all(exp.Column))

    facts: set[tuple] = {("table", t.name.lower()) for t in tree.find_all(exp.Table)}
    facts -= {("table", c.alias.lower()) for c in tree.find_all(exp.CTE)}
    for func in tree.find_all(exp.AggFunc):
        facts.add(("aggregate", func.key, columns(func)))
    for group in tree.find_all(exp.Group):
        picks = group.parent.expressions
        for key in group.expressions:
            if isinstance(key, exp.Literal) and key.is_int and int(key.this) <= len(picks):
                key = picks[int(key.this) - 1]
            facts.add(("group", columns(key)))
    for test in tree.find_all(*_COMPARISONS):
        used = columns(test)
        joins_tables = isinstance(test, exp.EQ) and all(isinstance(s, exp.Column) for s in (test.this, test.expression))
        if used and not joins_tables and used != {"status"} and not (len(used) == 1 and used <= _DATES):
            facts.add(("filter", used))
    return frozenset(facts)


@dataclass
class Reference:
    id: str
    held_out: bool
    question: Counter[str]
    meanings: list[frozenset] = field(default_factory=list)
    results: list[list[tuple]] = field(default_factory=list)


def _trivial(rows: list[tuple]) -> bool:
    """An empty result, or a lone tiny number, matches many unrelated questions by chance."""
    return not rows or (len(rows) == 1 and len(rows[0]) == 1 and isinstance(rows[0][0], int) and rows[0][0] < 10)


class LeakChecker:
    def __init__(self, references: list[Reference], names: frozenset[str]):
        self.references, self.names = references, names

    @classmethod
    def load(cls, run: Any, names: frozenset[str]) -> LeakChecker:
        """run(sql) returns rows. Reads both benchmarks and the examples shown in the prompt."""
        refs = []
        for path in ("eval/benchmark.yaml", "eval/benchmark_v2.yaml", "eval/dev_questions.yaml", "db/examples.yaml"):
            data = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
            for i, q in enumerate(data["questions"] if isinstance(data, dict) else data):
                sqls = [q["sql"]] if q.get("sql") else []
                sqls += [a["sql"] if isinstance(a, dict) else a for a in q.get("accept") or []]
                refs.append(Reference(f"{Path(path).stem}:{q.get('id', i)}", q.get("split") == "holdout", words(q["question"], names),
                                      [meaning(s) for s in sqls], [rows for s in sqls if not _trivial(rows := run(s))]))
        return cls(refs, names)

    def problem(self, question: str, sql: str = "", rows: list[tuple] | None = None) -> str | None:
        """Why this example may not be used, or None."""
        asked = words(question, self.names)
        shape = meaning(sql) if sql else None
        for ref in self.references:
            who = "a held-out question" if ref.held_out else ref.id
            if wording_similarity(asked, ref.question) >= WORDING_LIMIT:
                return f"wording: {who}"
            if shape and shape in ref.meanings:
                return f"meaning: {who}"
            if rows and not _trivial(rows) and any(
                    results_match(r, rows) or results_match(rows, r) for r in ref.results if len(r) == len(rows)):
                return f"result: {who}"
        return None
