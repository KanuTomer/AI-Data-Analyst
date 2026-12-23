"""Question patterns for the training data.

Each template returns a Draft: an English question, the SQL that answers it, and a function
that writes the answer from the rows the query returns. Figures in an answer therefore always
come from the database, never from a model.

Written from the tune half of the benchmarks only. Templates marked valid=True are kept out of
training and used to check that the model learns the skill, not the examples.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from random import Random
from typing import Any

from .parts import (
    CITIES, DAYS, DC_CITIES, DELIVERED, DIMS, FIRST, HAULIERS, LATE, MEASURES, MONTHS, NO_FILTER, PRODUCTS,
    SEGMENTS, SENT, STATES, TODAY, VEHICLES, ZONES, Dim, Filter, Measure, Period, cap, full_periods, fy_quarter,
    joins, listing, num, pick_filter, pick_period, plural, sql, where,
)

Rows = list[tuple[Any, ...]]


@dataclass
class Draft:
    question: str
    sql: str = ""
    answer: Callable[[Rows], str | None] | str = ""  # None rejects the draft
    status: str = "answered"
    before: list[str] = field(default_factory=list)  # queries run first, for multi-step questions
    empty_ok: bool = False


@dataclass(frozen=True)
class Template:
    name: str
    make: Callable[[Random], Draft]
    count: int
    valid: bool


TEMPLATES: list[Template] = []


def template(count: int, valid: bool = False):
    def register(make: Callable[[Random], Draft]):
        TEMPLATES.append(Template(make.__name__, make, count, valid))
        return make
    return register


def _join_words(*parts: str) -> str:
    return " ".join(p for p in parts if p)


def _ties(rows: Rows, key: int = 0) -> str:
    return listing([row[key] for row in rows])


def _have(rows: Rows, key: int = 0) -> str:
    """'Pune DC has', or 'Pune DC and Indore DC have', for every row sharing the first row's figure."""
    same = [row for row in rows if row[1] == rows[0][1]]
    return f"{_ties(same, key)} {'has' if len(same) == 1 else 'have'}"


def _a(text: str) -> str:
    return f"{'an' if text[0] in 'aeiou' else 'a'} {text}"


def _setup(r: Random, dims: bool = True, filter_chance: float = 0.5, measures: list[str] | None = None,
           ) -> tuple[Measure, Dim, str, Filter, Period]:
    m = MEASURES[r.choice(measures or [k for k in MEASURES if k not in _VALID_MEASURES])]
    key = r.choice(list(DIMS)) if dims else ""
    dim = DIMS[key or "haulier"]
    f = pick_filter(r, key) if r.random() < filter_chance else NO_FILTER
    return m, dim, key, f, pick_period(r)


_VALID_MEASURES = {"per_km"}  # a measure never seen in training


def _basis(r: Random, m: Measure) -> str:
    """Sometimes the question says which date it means; the answer always does."""
    return f", {m.basis}" if r.random() < 0.3 else ""


# --- composed questions: measure x grouping x filter x period --------------------------------

def _scalar(r: Random, measures: list[str] | None = None) -> Draft:
    m, _, _, f, p = _setup(r, dims=False, filter_chance=0.85, measures=measures)
    name = r.choice(m.names)
    q = r.choice([
        f"What was the {_join_words(name, f.text, p.text)}{_basis(r, m)}?",
        f"{cap(p.text)}, what was our {_join_words(name, f.text)}?",
        f"Give me the {_join_words(name, f.text, p.text)}.",
        f"I need the {_join_words(name, f.text)} {p.text}{_basis(r, m)}.",
    ])
    s = sql(f"SELECT {m.expr} AS {m.alias}", joins(f"{m.needs} {f.needs}"), where(*m.base, f.condition, p.where(m.date)))
    return Draft(q, s, lambda rows: f"The {_join_words(name, f.text, p.text)} was {m.show(rows[0][0])}, counted {m.basis}."
                 if rows[0][0] else None)


@template(75)
def scalar(r):
    return _scalar(r)


@template(12, valid=True)
def scalar_new_measure(r):
    return _scalar(r, ["per_km"])


def _grouped(r: Random, measures: list[str] | None = None) -> Draft:
    m, d, _, f, p = _setup(r, filter_chance=0.35, measures=measures)
    name, one = r.choice(m.names), r.choice(d.one)
    q = r.choice([
        f"Show the {_join_words(name, f.text)} for each {one} {p.text}{_basis(r, m)}.",
        f"{cap(name)} by {one} {_join_words(f.text, p.text)}?",
        f"Break down the {_join_words(name, f.text)} by {one}, {p.text}.",
        f"How does the {_join_words(name, f.text)} differ between {r.choice(d.many)} {p.text}?",
    ])
    s = sql(f"SELECT {d.column} AS {d.alias}, {m.expr} AS {m.alias}", joins(f"{m.needs} {f.needs} {d.needs}"),
            where(*m.base, f.condition, p.where(m.date)), f"GROUP BY {d.column}", f"ORDER BY {m.alias} DESC")

    def answer(rows: Rows) -> str | None:
        if len(rows) < 2 or rows[0][1] == rows[-1][1]:
            return None
        top = [x for x in rows if x[1] == rows[0][1]]
        low = [x for x in rows if x[1] == rows[-1][1]]
        return (f"{cap(p.text)}, {_ties(top)} had the {m.more} {name} at {m.show(rows[0][1])}, and "
                f"{_ties(low)} the {m.less} at {m.show(rows[-1][1])}, counted {m.basis}.")
    return Draft(q, s, answer)


@template(80)
def grouped(r):
    return _grouped(r)


@template(10, valid=True)
def grouped_new_measure(r):
    return _grouped(r, ["per_km"])


@template(65)
def top_one(r):
    """'Which X has the most Y': ties are kept, so no equal winner is dropped."""
    m, d, key, f, p = _setup(r, filter_chance=0.4)
    high = r.random() < 0.65
    name, one = r.choice(m.names), r.choice(d.one)
    word = m.more if high else m.less
    q = r.choice([
        f"Which {one} had the {word} {_join_words(name, f.text, p.text)}?",
        f"{cap(p.text)}, which {one} had the {word} {_join_words(name, f.text)}, and what was it?",
        f"Name the {one} with the {word} {_join_words(name, f.text, p.text)}{_basis(r, m)}.",
    ])
    s = sql(f"SELECT {d.column} AS {d.alias}, {m.expr} AS {m.alias}", joins(f"{m.needs} {f.needs} {d.needs}"),
            where(*m.base, f.condition, p.where(m.date)), f"GROUP BY {d.column}",
            f"ORDER BY {m.alias}{' DESC' if high else ''}", "FETCH FIRST 1 ROW WITH TIES")

    def answer(rows: Rows) -> str | None:
        if rows[0][1] in (None, 0) or len(rows) > 8:
            return None
        if len(rows) > 1:
            return (f"{len(rows)} {r.choice(d.many)} tie for the {word} {name} {p.text}: {_ties(rows)}, "
                    f"each at {m.show(rows[0][1])}.")
        return f"{rows[0][0]} had the {word} {_join_words(name, f.text, p.text)}, at {m.show(rows[0][1])}."
    return Draft(q, s, answer)


@template(50)
def top_n(r):
    m, d, _, f, p = _setup(r, filter_chance=0.35)
    while d.size < 10:
        d = DIMS[r.choice(["haulier", "dc", "state", "city"])]
        f = NO_FILTER
    n, high = r.choice([3, 4, 5]), r.random() < 0.7
    words = {3: "three", 4: "four", 5: "five"}
    name = r.choice(m.names)
    word = m.more if high else m.less
    q = r.choice([
        f"Top {n} {r.choice(d.many)} by {word} {_join_words(name, f.text, p.text)}?",
        f"List the {words[n]} {r.choice(d.many)} with the {word} {_join_words(name, f.text, p.text)}{_basis(r, m)}.",
        f"Which {words[n]} {r.choice(d.many)} had the {word} {_join_words(name, f.text)} {p.text}?",
    ])
    s = sql(f"SELECT {d.column} AS {d.alias}, {m.expr} AS {m.alias}", joins(f"{m.needs} {f.needs} {d.needs}"),
            where(*m.base, f.condition, p.where(m.date)), f"GROUP BY {d.column}",
            f"ORDER BY {m.alias}{' DESC' if high else ''}", f"FETCH FIRST {n} ROWS WITH TIES")

    def answer(rows: Rows) -> str | None:
        if len(rows) < n or len(rows) > n + 4 or any(x[1] in (None, 0) for x in rows):
            return None
        if rows[0][1] == rows[1][1] or rows[1][1] == rows[2][1]:
            return None
        text = (f"{rows[0][0]} comes first with {_a(name)} of {m.show(rows[0][1])}, followed by "
                f"{rows[1][0]} at {m.show(rows[1][1])} and {rows[2][0]} at {m.show(rows[2][1])}.")
        if len(rows) > n:
            text += f" The last place is tied, so {len(rows)} are shown."
        return text
    return Draft(q, s, answer)


@template(35)
def two_periods(r):
    m, d, _, f, _ = _setup(r, filter_chance=0.25)
    pool = full_periods()
    a = r.choice(pool)
    b = r.choice([p for p in pool if p.start > a.start and (p.end - p.start).days // 40 == (a.end - a.start).days // 40]
                 or [None])
    if b is None:
        a, b = fy_quarter(2025, 1), fy_quarter(2026, 1)
    m = m if "count" not in m.alias else MEASURES["freight"]
    name, one = r.choice(m.names), r.choice(d.one)
    ta, tb = a.text.removeprefix("in "), b.text.removeprefix("in ")
    q = r.choice([
        f"Compare the {_join_words(name, f.text)} {a.text} with {tb}, for each {one}.",
        f"By {one}, how did the {_join_words(name, f.text)} change between {ta} and {tb}?",
        f"What was the change in {_join_words(name, f.text)} from {ta} to {tb} for every {one}{_basis(r, m)}?",
    ])
    ca, cb = a.where(m.date), b.where(m.date)
    inner = sql(f"  SELECT {d.column} AS {d.alias},",
                f"         {m.expr} AS value,",
                f"         CASE WHEN {m.date} < '{a.end}' THEN 'before' ELSE 'after' END AS period",
                "  " + joins(f"{m.needs} {f.needs} {d.needs}").replace("\n", "\n  "),
                "  " + where(*m.base, f.condition, f"(({ca}) OR ({cb}))").replace("\n", "\n  "),
                f"  GROUP BY {d.column}, 3")
    s = sql("WITH by_period AS (", inner, ")",
            f"SELECT {d.alias}, max(value) FILTER (WHERE period = 'before') AS before,",
            "       max(value) FILTER (WHERE period = 'after') AS after,",
            "       max(value) FILTER (WHERE period = 'after') - max(value) FILTER (WHERE period = 'before') AS change",
            "FROM by_period", f"GROUP BY {d.alias}", "ORDER BY change DESC")

    def answer(rows: Rows) -> str | None:
        if any(None in x for x in rows) or len(rows) < 2:
            return None
        up, down = sum(x[3] > 0 for x in rows), sum(x[3] < 0 for x in rows)
        top = rows[0]
        if top[3] <= 0:
            return None
        return (f"The {name} rose for {up} of {len(rows)} {r.choice(d.many)} and fell for {down}. {top[0]} rose the most, "
                f"from {m.show(top[1])} {a.text} to {m.show(top[2])} {b.text}.")
    return Draft(q, s, answer)


@template(30)
def side_by_side(r):
    """Two named groups on one measure, in one row."""
    m, _, _, _, p = _setup(r, dims=False)
    (sa, _), (sb, _) = r.sample(list(HAULIERS.items()), 2)
    ca, cb = f"t.name ILIKE '%{sa}%'", f"t.name ILIKE '%{sb}%'"
    if r.random() < 0.4:
        sa, sb = r.sample(DC_CITIES, 2)
        ca, cb, needs = f"dc.name = '{sa} DC'", f"dc.name = '{sb} DC'", "dc"
        sa, sb, col, alias = f"{sa} DC", f"{sb} DC", "dc.name", "distribution_centre"
    else:
        needs, col, alias = "t", "t.name", "transporter"
    name = r.choice(m.names)
    q = r.choice([f"{sa} or {sb}: who had the {m.less} {name} {p.text}?",
                  f"Compare {sa} and {sb} on {name} {p.text}.",
                  f"How do {sa} and {sb} stack up on {name} {p.text}{_basis(r, m)}?"])
    s = sql(f"SELECT {col} AS {alias}, {m.expr} AS {m.alias}", joins(f"{m.needs} {needs}"),
            where(*m.base, f"({ca} OR {cb})", p.where(m.date)), f"GROUP BY {col}", f"ORDER BY {m.alias}")
    return Draft(q, s, lambda rows: None if len(rows) != 2 or rows[0][1] == rows[1][1] or rows[0][1] is None else
                 f"{rows[0][0]} had the {m.less} {name} {p.text}, at {m.show(rows[0][1])}, against "
                 f"{m.show(rows[1][1])} for {rows[1][0]}.")


@template(30)
def share_of_total(r):
    m = MEASURES[r.choice(["freight", "tonnes", "deliveries", "late_count", "tyres"])]
    d = DIMS[r.choice(["haulier", "dc", "zone", "segment", "product", "vehicle", "origin_zone"])]
    p, name, one = pick_period(r), r.choice(m.names), r.choice(d.one)
    q = r.choice([f"What share of the {name} {p.text} did each {one} account for?",
                  f"Split the {name} {p.text} by {one}, as percentages of the total.",
                  f"What percentage of our {name} came from each {one} {p.text}{_basis(r, m)}?"])
    s = sql(f"SELECT {d.column} AS {d.alias}, {m.expr} AS {m.alias},",
            f"       round(100.0 * {m.raw} / sum({m.raw}) OVER (), 2) AS share_pct",
            joins(f"{m.needs} {d.needs}"), where(*m.base, p.where(m.date)), f"GROUP BY {d.column}", "ORDER BY share_pct DESC")
    return Draft(q, s, lambda rows: None if len(rows) < 2 or rows[0][2] == rows[1][2] else
                 f"{rows[0][0]} accounted for the largest share of the {name} {p.text}, at {num(rows[0][2])}%, "
                 f"followed by {rows[1][0]} at {num(rows[1][2])}%.")


@template(30)
def over_threshold(r):
    m = MEASURES[r.choice([k for k, v in MEASURES.items() if v.thresholds])]
    d = DIMS[r.choice(["haulier", "dc", "state", "city"])]
    p, name, many = pick_period(r), r.choice(m.names), r.choice(d.many)
    limit, above = r.choice(m.thresholds), r.random() < 0.6
    word = r.choice(["above", "over"]) if above else r.choice(["below", "under"])
    q = r.choice([f"Which {many} had {_a(name)} {word} {m.show(limit)} {p.text}?",
                  f"List the {many} whose {name} was {word} {m.show(limit)} {p.text}{_basis(r, m)}."])
    s = sql(f"SELECT {d.column} AS {d.alias}, {m.expr} AS {m.alias}", joins(f"{m.needs} {d.needs}"),
            where(*m.base, p.where(m.date)), f"GROUP BY {d.column}", f"HAVING {m.raw} {'>' if above else '<'} {limit}",
            f"ORDER BY {m.alias}{' DESC' if above else ''}")
    return Draft(q, s, lambda rows: f"{len(rows)} {many} had {_a(name)} {word} {m.show(limit)} {p.text}, led by "
                 f"{rows[0][0]} at {m.show(rows[0][1])}." if len(rows) > 1 else
                 f"Only {rows[0][0]} did, at {m.show(rows[0][1])}.")


@template(25)
def with_minimum(r):
    m = MEASURES[r.choice(["on_time", "per_tonne", "avg_days", "avg_delay", "over_plan", "median_days"])]
    d, p = DIMS[r.choice(["haulier", "dc", "state", "city"])], pick_period(r)
    least, high, name = r.choice([20, 30, 100, 200]), r.random() < 0.5, r.choice(m.names)
    word = m.more if high else m.less
    q = r.choice([f"Which {r.choice(d.one)} had the {word} {name} {p.text}? Ignore any with fewer than {least} shipments.",
                  f"Among {r.choice(d.many)} with at least {least} shipments {p.text}, who had the {word} {name}?"])
    s = sql(f"SELECT {d.column} AS {d.alias}, {m.expr} AS {m.alias}, count(*) AS shipments", joins(f"{m.needs} {d.needs}"),
            where(*m.base, p.where(m.date)), f"GROUP BY {d.column}", f"HAVING count(*) >= {least}",
            f"ORDER BY {m.alias}{' DESC' if high else ''}", "FETCH FIRST 1 ROW WITH TIES")
    return Draft(q, s, lambda rows: f"{_ties(rows)} had the {word} {name} {p.text}, at {m.show(rows[0][1])}, "
                 f"among those with at least {least} shipments." if len(rows) < 5 else None)


@template(25)
def two_measures(r):
    a, b = r.sample([v for k, v in MEASURES.items() if k not in _VALID_MEASURES and k != "cancel_rate"
                     and "count(*)" != v.expr], 2)
    if a.base != b.base or a.date != b.date:
        b = r.choice([v for v in MEASURES.values() if v.base == a.base and v.date == a.date and v is not a
                      and v is not MEASURES["per_km"]] or [a])
    if a is b:
        a, b = MEASURES["per_tonne"], MEASURES["tonnes"]
    d, p = DIMS[r.choice(list(DIMS))], pick_period(r)
    na, nb, one = r.choice(a.names), r.choice(b.names), r.choice(d.one)
    q = r.choice([f"For each {one}, give the {na} and the {nb} {p.text}.",
                  f"I want both the {na} and the {nb} by {one}, {p.text}."])
    s = sql(f"SELECT {d.column} AS {d.alias}, {a.expr} AS {a.alias},", f"       {b.expr} AS {b.alias}",
            joins(f"{a.needs} {b.needs} {d.needs}"), where(*a.base, p.where(a.date)), f"GROUP BY {d.column}",
            f"ORDER BY {a.alias} DESC")
    return Draft(q, s, lambda rows: None if len(rows) < 2 or rows[0][1] == rows[1][1] else
                 f"{rows[0][0]} had the {a.more} {na} {p.text}, at {a.show(rows[0][1])}, with {_a(nb)} of {b.show(rows[0][2])}.")


@template(25)
def by_month(r):
    m, _, _, f, _ = _setup(r, dims=False, filter_chance=0.7)
    p = r.choice([p for p in (Period("in 2025", FIRST, FIRST.replace(year=2026)),
                              Period("in FY 2025-26", FIRST.replace(month=4), FIRST.replace(year=2026, month=4)),
                              Period("from April 2026 onwards", FIRST.replace(year=2026, month=4), TODAY + timedelta(1)))])
    name = r.choice(m.names)
    q = r.choice([f"Give me the monthly {_join_words(name, f.text, p.text)}{_basis(r, m)}.",
                  f"How did the {_join_words(name, f.text)} move month by month {p.text}?",
                  f"Month-wise {_join_words(name, f.text, p.text)}, please."])
    s = sql(f"SELECT to_char({m.date}, 'YYYY-MM') AS month, {m.expr} AS {m.alias}", joins(f"{m.needs} {f.needs}"),
            where(*m.base, f.condition, p.where(m.date)), "GROUP BY 1", "ORDER BY 1")

    def answer(rows: Rows) -> str | None:
        if len(rows) < 6 or any(x[1] is None for x in rows):
            return None
        hi, lo = max(rows, key=lambda x: x[1]), min(rows, key=lambda x: x[1])
        if sum(x[1] == hi[1] for x in rows) > 1 or sum(x[1] == lo[1] for x in rows) > 1:
            return None
        named = lambda text: f"{MONTHS[int(text[5:]) - 1]} {text[:4]}"  # noqa: E731
        return f"It peaked in {named(hi[0])} at {m.show(hi[1])} and was lowest in {named(lo[0])} at {m.show(lo[1])}."
    return Draft(q, s, answer)


@template(20)
def above_average(r):
    m = MEASURES[r.choice(["late_rate", "per_tonne", "avg_days", "avg_freight", "over_plan", "dispatch_lag"])]
    d, p, name = DIMS[r.choice(["haulier", "dc", "city", "state"])], pick_period(r), r.choice(m.names)
    above = r.random() < 0.6
    word = "above" if above else "below"
    q = r.choice([f"Which {r.choice(d.many)} were {word} the overall {name} {p.text}?",
                  f"Show {r.choice(d.many)} with {_a(name)} {word} the company-wide figure {p.text}."])
    base = where(*m.base, p.where(m.date))
    s = sql("WITH overall AS (", f"  SELECT {m.expr} AS value", "  " + joins(m.needs).replace("\n", "\n  "),
            "  " + base.replace("\n", "\n  "), ")",
            f"SELECT {d.column} AS {d.alias}, {m.expr} AS {m.alias}, max(overall.value) AS overall",
            joins(f"{m.needs} {d.needs}"), "CROSS JOIN overall", base, f"GROUP BY {d.column}",
            f"HAVING {m.expr} {'>' if above else '<'} max(overall.value)", f"ORDER BY {m.alias}{' DESC' if above else ''}")
    return Draft(q, s, lambda rows: f"{len(rows)} were {word} the overall figure of {m.show(rows[0][2])}, with "
                 f"{rows[0][0]} furthest from it at {m.show(rows[0][1])}." if len(rows) > 1 else None)


@template(22)
def best_in_each_group(r):
    """The winner inside every group, ties included."""
    m = MEASURES[r.choice(["freight", "tonnes", "dispatched", "tyres", "per_tonne", "on_time"])]
    outer, inner = r.choice([("dc", "product"), ("dc", "haulier"), ("segment", "product"), ("state", "haulier"),
                             ("origin_zone", "haulier"), ("product", "haulier"), ("haulier", "zone"), ("vehicle", "dc")])
    o, i, p, name = DIMS[outer], DIMS[inner], pick_period(r), r.choice(m.names)
    q = r.choice([f"For each {r.choice(o.one)}, which {r.choice(i.one)} had the highest {name} {p.text}?",
                  f"Within every {r.choice(o.one)}, name the {r.choice(i.one)} with the highest {name} {p.text}."])
    s = sql("WITH ranked AS (", f"  SELECT {o.column} AS {o.alias}, {i.column} AS {i.alias}, {m.expr} AS {m.alias},",
            f"         rank() OVER (PARTITION BY {o.column} ORDER BY {m.expr} DESC) AS place",
            "  " + joins(f"{m.needs} {o.needs} {i.needs}").replace("\n", "\n  "),
            "  " + where(*m.base, p.where(m.date)).replace("\n", "\n  "), f"  GROUP BY {o.column}, {i.column}", ")",
            f"SELECT {o.alias}, {i.alias}, {m.alias}", "FROM ranked", "WHERE place = 1", f"ORDER BY {o.alias}")

    def answer(rows: Rows) -> str | None:
        if len(rows) < 2:
            return None
        best = max(rows, key=lambda x: x[2])
        return f"The table shows the leader for each {o.one[0]}. The highest was {best[1]} for {best[0]}, at {m.show(best[2])}."
    return Draft(q, s, answer)


@template(18)
def month_on_month(r):
    m = MEASURES[r.choice(["freight", "tonnes", "deliveries", "late_rate", "per_tonne", "avg_days"])]
    f, name = pick_filter(r), r.choice(m.names)
    p = r.choice([Period("in 2025", FIRST, FIRST.replace(year=2026)),
                  Period("since April 2026", FIRST.replace(year=2026, month=4), TODAY + timedelta(1))])
    q = r.choice([f"What was the month-on-month change in {_join_words(name, f.text, p.text)}?",
                  f"Show the {_join_words(name, f.text)} each month {p.text} and the change from the month before."])
    s = sql("WITH monthly AS (", f"  SELECT to_char({m.date}, 'YYYY-MM') AS month, {m.expr} AS value",
            "  " + joins(f"{m.needs} {f.needs}").replace("\n", "\n  "),
            "  " + where(*m.base, f.condition, p.where(m.date)).replace("\n", "\n  "), "  GROUP BY 1", ")",
            f"SELECT month, value AS {m.alias}, value - lag(value) OVER (ORDER BY month) AS change", "FROM monthly",
            "ORDER BY month")

    def answer(rows: Rows) -> str | None:
        moves = [x for x in rows if x[2] is not None]
        if len(moves) < 5:
            return None
        big = max(moves, key=lambda x: abs(x[2]))
        if not big[2]:
            return None
        named = f"{MONTHS[int(big[0][5:]) - 1]} {big[0][:4]}"
        way = "rise" if big[2] > 0 else "fall"
        return f"The biggest move was a {way} in {named}, which took it to {m.show(big[1])}."
    return Draft(q, s, answer)


@template(12)
def running_total(r):
    m = MEASURES[r.choice(["freight", "tonnes", "deliveries", "tyres"])]
    f, name = pick_filter(r), r.choice(m.names)
    start = r.choice([2025, 2026])
    p = Period(f"since April {start}", FIRST.replace(year=start, month=4),
               FIRST.replace(year=2026, month=4) if start == 2025 else TODAY + timedelta(1))
    text = f"in FY {start}-{start - 1999}"
    q = r.choice([f"Show the running total of the {_join_words(name, f.text)} by month {text}.",
                  f"Cumulative {_join_words(name, f.text)}, month by month, {text}?"])
    s = sql(f"SELECT to_char({m.date}, 'YYYY-MM') AS month, {m.expr} AS {m.alias},",
            f"       sum({m.expr}) OVER (ORDER BY to_char({m.date}, 'YYYY-MM')) AS running_total",
            joins(f"{m.needs} {f.needs}"), where(*m.base, f.condition, p.where(m.date)), "GROUP BY 1", "ORDER BY 1")
    return Draft(q, s, lambda rows: f"It had reached {m.show(rows[-1][2])} by the end of the last month shown."
                 if len(rows) > 5 else None)


# --- pipeline, delays and ageing --------------------------------------------------------------

@template(14)
def on_the_road_by(r):
    d = DIMS[r.choice(list(DIMS))]
    one = r.choice(d.one)
    q = r.choice([f"How many consignments are on the road right now, by {one}?",
                  f"Split the shipments still in transit by {one}, with tonnes.",
                  f"What's currently in transit for each {one}? I want the count and the tonnage."])
    s = sql(f"SELECT {d.column} AS {d.alias}, count(*) AS in_transit, sum(o.weight_tonnes) AS tonnes",
            joins(f"o {d.needs}"), "WHERE s.status = 'in_transit'", f"GROUP BY {d.column}", "ORDER BY in_transit DESC")
    return Draft(q, s, lambda rows: f"{_have(rows)} the most on the road, with "
                 f"{plural(rows[0][1], 'shipment')}." if len(rows) > 1 else None)


@template(18)
def on_the_road_at_date(r):
    """The status column only knows today; the past has to be rebuilt from the dates."""
    day = FIRST + timedelta(r.randrange(40, 660))
    after = day + timedelta(1)
    f = pick_filter(r)
    q = r.choice([f"How many shipments {f.text} were on the road at the end of {num(day)}?",
                  f"At close of business on {num(day)}, how many consignments {f.text} had left but not arrived?",
                  f"As of the end of {num(day)}, how many shipments {f.text} were in transit?"])
    s = sql("SELECT count(*) AS in_transit", joins(f.needs),
            where(f"s.dispatched_at < '{after}'", f"(s.delivered_at >= '{after}' OR s.status = 'in_transit')", f.condition))
    return Draft(q, s, lambda rows: f"{plural(rows[0][0], 'shipment')} {f.text} {'was' if rows[0][0] == 1 else 'were'} "
                 f"on the road at the end of {num(day)}." if rows[0][0] else None)


@template(14)
def overdue(r):
    d = DIMS[r.choice(["haulier", "zone", "dc", "segment", "product", "state"])]
    one = r.choice(d.one)
    q = r.choice([f"How many open shipments are past their promised date, by {one}?",
                  f"For each {one}, how many consignments in transit are overdue, and what is the longest overdue in days?",
                  f"Overdue shipments still on the road, by {one}."])
    s = sql(f"SELECT {d.column} AS {d.alias}, count(*) AS overdue,",
            f"       max(DATE '{TODAY}' - o.promised_delivery_date) AS max_days_overdue", joins(f"o {d.needs}"),
            f"WHERE s.status = 'in_transit'\n  AND o.promised_delivery_date < DATE '{TODAY}'", f"GROUP BY {d.column}",
            "ORDER BY overdue DESC")
    return Draft(q, s, lambda rows: f"{_have(rows)} the most overdue, with "
                 f"{num(rows[0][1])}. The longest overdue anywhere is {plural(max(x[2] for x in rows), 'day')}.")


@template(8)
def overdue_list(r):
    n = r.choice([1, 2, 3, 5])
    q = r.choice([f"List the consignments in transit that are more than {plural(n, 'day')} overdue, with the haulier.",
                  f"Which open shipments are over {plural(n, 'day')} past their promise, and who is carrying them?"])
    s = sql(f"SELECT s.shipment_id, t.name AS transporter, DATE '{TODAY}' - o.promised_delivery_date AS days_overdue",
            joins("o t"), f"WHERE s.status = 'in_transit'\n  AND DATE '{TODAY}' - o.promised_delivery_date > {n}",
            "ORDER BY days_overdue DESC")
    return Draft(q, s, lambda rows: f"{plural(len(rows), 'shipment')} {'is' if len(rows) == 1 else 'are'} more than "
                 f"{plural(n, 'day')} overdue. The worst is {plural(rows[0][2], 'day')} past its promised date.")


@template(14)
def delay_bands(r):
    p, f = pick_period(r), pick_filter(r)
    a, b = r.choice([(2, 5), (1, 3), (3, 7), (2, 4)])
    q = r.choice([
        f"Group the late deliveries {f.text} {p.text} by how late they were: 1 to {a} days, {a + 1} to {b}, and more than {b}.",
        f"How badly late were deliveries {f.text} {p.text}? Use bands of 1-{a}, {a + 1}-{b} and over {b} days.",
    ] if a > 1 else [f"Band the late deliveries {f.text} {p.text}: 1 day, 2 to {b} days, more than {b} days."])
    first = f"1-{a} days" if a > 1 else "1 day"
    s = sql(f"SELECT CASE WHEN days_late <= {a} THEN '{first}'",
            f"            WHEN days_late <= {b} THEN '{a + 1}-{b} days'", f"            ELSE 'over {b} days' END AS delay,",
            "       count(*) AS deliveries", "FROM (", "  SELECT s.delivered_at::date - o.promised_delivery_date AS days_late",
            "  " + joins(f"o {f.needs}").replace("\n", "\n  "),
            "  " + where(DELIVERED, LATE, f.condition, p.where("s.delivered_at")).replace("\n", "\n  "), ") late", "GROUP BY 1",
            "ORDER BY min(days_late)")
    return Draft(q, s, lambda rows: f"Most fell in the {max(rows, key=lambda x: x[1])[0]} band, with "
                 f"{plural(max(x[1] for x in rows), 'delivery', 'deliveries')}." if len(rows) == 3 else None)


@template(12)
def usual_delay(r):
    """'Usually' is vague: give the median and the average, over late deliveries only."""
    d, p = DIMS[r.choice(["haulier", "dc", "zone", "product", "segment", "state"])], pick_period(r)
    one = r.choice(d.one)
    q = r.choice([f"When a delivery slips, how many days does it typically slip by, for each {one}? Look at deliveries {p.text}.",
                  f"How late are late deliveries normally, by {one}, {p.text}?"])
    s = sql(f"SELECT {d.column} AS {d.alias},",
            "       percentile_cont(0.5) WITHIN GROUP (ORDER BY s.delivered_at::date - o.promised_delivery_date) AS median_days_late,",
            "       round(avg(s.delivered_at::date - o.promised_delivery_date), 2) AS avg_days_late", joins(f"o {d.needs}"),
            where(DELIVERED, LATE, p.where("s.delivered_at")), f"GROUP BY {d.column}", "ORDER BY avg_days_late DESC")
    return Draft(q, s, lambda rows: None if len(rows) < 2 else
                 f"Counting only late deliveries {p.text}, {rows[0][0]} slips the most: {num(rows[0][2])} days on average, "
                 f"with a median of {num(rows[0][1])}.")


@template(14)
def worst_single(r):
    """A single worst case is often shared, so keep every row that matches the maximum."""
    d, p = DIMS[r.choice(["haulier", "dc", "city", "product", "segment"])], pick_period(r)
    what, expr, base, basis = r.choice([
        ("the longest delay past the promised date", "s.delivered_at::date - o.promised_delivery_date", DELIVERED, "s.delivered_at"),
        ("the longest time in days between dispatch and delivery", "s.delivered_at::date - s.dispatched_at::date", DELIVERED, "s.delivered_at"),
        ("the longest wait in days between order and dispatch", "s.dispatched_at::date - o.order_date", SENT, "s.dispatched_at"),
    ])
    q = r.choice([f"Which {r.choice(d.one)} was behind {what} {p.text}?",
                  f"Find {what} {p.text}. Which {r.choice(d.one)} was it?"])
    s = sql("WITH trips AS (", f"  SELECT {d.column} AS {d.alias}, s.shipment_id, {expr} AS days",
            "  " + joins(f"o {d.needs}").replace("\n", "\n  "), "  " + where(base, p.where(basis)).replace("\n", "\n  "), ")",
            f"SELECT {d.alias}, shipment_id, days", "FROM trips", "WHERE days = (SELECT max(days) FROM trips)",
            f"ORDER BY {d.alias}")

    def answer(rows: Rows) -> str | None:
        if rows[0][2] <= 0 or len(rows) > 12:
            return None
        names = sorted({x[0] for x in rows})
        if len(rows) == 1:
            return f"It was {names[0]}, on shipment {rows[0][1]}, at {plural(rows[0][2], 'day')}."
        return f"{len(rows)} shipments share the maximum of {plural(rows[0][2], 'day')}, from {listing(names)}."
    return Draft(q, s, answer)


# --- sequences and rolling windows --------------------------------------------------------------

@template(14)
def longest_streak(r):
    d = DIMS[r.choice(["haulier", "dc", "city", "state", "product"])]
    good, p, one = r.random() < 0.75, pick_period(r), r.choice(d.one)
    word = "on-time" if good else "late"
    q = r.choice([f"What is each {one}'s longest streak of {word} deliveries in a row {p.text}?",
                  f"Which {one} put together the longest unbroken run of {word} deliveries {p.text}?"])
    single = q.startswith("Which")
    s = sql("WITH deliveries AS (", f"  SELECT {d.column} AS {d.alias}, s.shipment_id, s.delivered_at, {LATE} AS late",
            "  " + joins(f"o {d.needs}").replace("\n", "\n  "),
            "  " + where(DELIVERED, p.where("s.delivered_at")).replace("\n", "\n  "), "), numbered AS (",
            f"  SELECT {d.alias}, late,", f"         row_number() OVER (PARTITION BY {d.alias} ORDER BY delivered_at, shipment_id)",
            f"       - row_number() OVER (PARTITION BY {d.alias}, late ORDER BY delivered_at, shipment_id) AS streak",
            "  FROM deliveries", "), runs AS (", f"  SELECT {d.alias}, count(*) AS length", "  FROM numbered",
            f"  WHERE {'NOT ' if good else ''}late", f"  GROUP BY {d.alias}, streak", ")",
            f"SELECT {d.alias}, max(length) AS longest_run", "FROM runs", f"GROUP BY {d.alias}", "ORDER BY longest_run DESC",
            "FETCH FIRST 1 ROW WITH TIES" if single else "")
    return Draft(q, s, lambda rows: f"{_ties([x for x in rows if x[1] == rows[0][1]])} had the longest run, with "
                 f"{num(rows[0][1])} {word} deliveries in a row, in order of delivery." if rows[0][1] > 2 else None)


@template(14)
def busiest_window(r):
    m = MEASURES[r.choice(["freight", "deliveries", "tonnes", "tyres", "late_count"])]
    n, f = r.choice([3, 5, 10, 14, 28, 30]), pick_filter(r)
    p = r.choice([Period("in 2025", FIRST, FIRST.replace(year=2026)),
                  Period("in FY 2025-26", FIRST.replace(month=4), FIRST.replace(year=2026, month=4))])
    name = r.choice(m.names)
    q = r.choice([f"Which {n} consecutive days {p.text} had the highest {_join_words(name, f.text)}? Give the start date and the figure.",
                  f"Find the {n}-day window {p.text} with the highest {_join_words(name, f.text)}."])
    last = p.end - timedelta(n)
    s = sql("WITH daily AS (", f"  SELECT {m.date}::date AS day, {m.expr} AS amount",
            "  " + joins(f"{m.needs} {f.needs}").replace("\n", "\n  "),
            "  " + where(*m.base, f.condition, p.where(m.date)).replace("\n", "\n  "), "  GROUP BY 1", ")",
            f"SELECT a.day AS first_day, sum(b.amount) AS {m.alias}", "FROM daily a",
            f"JOIN daily b ON b.day BETWEEN a.day AND a.day + {n - 1}", f"WHERE a.day <= '{last}'", "GROUP BY a.day",
            f"ORDER BY {m.alias} DESC", "FETCH FIRST 1 ROW WITH TIES")
    return Draft(q, s, lambda rows: f"The {n} days starting {num(rows[0][0])} were the highest, with {m.show(rows[0][1])}."
                 if len(rows) == 1 else None)


@template(12, valid=True)
def order_gap(r):
    d = r.choice([("c.segment", "segment", "customer segment"), ("c.region", "region", "customer zone"),
                  ("c.state", "state", "customer state")])
    f = r.choice(PRODUCTS)
    q = r.choice([f"On average, how many days pass between one order of {f.lower()} and the customer's next one, by {d[2]}?",
                  f"By {d[2]}, what is the average gap in days between a customer's consecutive orders of {f.lower()}?"])
    s = sql("WITH gaps AS (", f"  SELECT {d[0]} AS {d[1]},",
            "         o.order_date - lag(o.order_date) OVER (PARTITION BY o.customer_id ORDER BY o.order_date, o.order_id) AS days",
            "  FROM orders o", "  JOIN customers c USING (customer_id)", f"  WHERE o.product_category = '{f}'", ")",
            f"SELECT {d[1]}, round(avg(days), 2) AS avg_gap_days", "FROM gaps", "WHERE days IS NOT NULL", f"GROUP BY {d[1]}",
            "ORDER BY avg_gap_days")
    return Draft(q, s, lambda rows: f"{rows[0][0]} customers reorder soonest, after {num(rows[0][1])} days on average.")


# --- customers ----------------------------------------------------------------------------------

@template(12)
def quiet_customers(r):
    seg, text = r.choice(list(SEGMENTS.items()))
    n = r.choice([7, 10, 12, 14, 15, 18, 20])
    q = r.choice([f"Which {text} haven't ordered anything in the last {n} days?",
                  f"List {text} with no order in the past {n} days, and when they last ordered."])
    s = sql("SELECT c.customer_id, c.name AS customer, max(o.order_date) AS last_order", "FROM customers c",
            "LEFT JOIN orders o USING (customer_id)", f"WHERE c.segment = '{seg}'", "GROUP BY c.customer_id, c.name",
            f"HAVING max(o.order_date) IS NULL OR max(o.order_date) <= DATE '{TODAY}' - {n}", "ORDER BY last_order")
    return Draft(q, s, lambda rows: f"{len(rows)} {text} have not ordered in the last {n} days. The longest quiet is "
                 f"{rows[0][1]}, whose last order was on {num(rows[0][2])}." if len(rows) > 1 else None)


@template(12)
def never_ordered(r):
    product, state = r.choice(PRODUCTS), r.choice(STATES)
    p = pick_period(r)
    q = r.choice([f"Which customers in {state} placed no order for {product.lower()} {p.text}?",
                  f"Customers from {state} who did not buy {product.lower()} {p.text}?"])
    s = sql("SELECT c.customer_id, c.name AS customer, c.segment", "FROM customers c", f"WHERE c.state = '{state}'",
            "  AND NOT EXISTS (", "    SELECT 1 FROM orders o",
            f"    WHERE o.customer_id = c.customer_id AND o.product_category = '{product}'",
            f"      AND {p.where('o.order_date')}", "  )", "ORDER BY c.name")
    return Draft(q, s, lambda rows: f"{plural(len(rows), 'customer')} in {state} placed no order for {product.lower()} {p.text}.")


@template(12)
def bought_both(r):
    a, b = r.sample(PRODUCTS, 2)
    p, (seg, text) = pick_period(r), r.choice(list(SEGMENTS.items()))
    q = r.choice([f"How many {text} ordered both {a.lower()} and {b.lower()} {p.text}?",
                  f"Count the {text} who bought {a.lower()} as well as {b.lower()} {p.text}."])
    s = sql("SELECT count(*) AS customers", "FROM (", "  SELECT o.customer_id", "  FROM orders o",
            "  JOIN customers c USING (customer_id)", f"  WHERE c.segment = '{seg}'",
            f"    AND o.product_category IN ('{a}', '{b}')", f"    AND {p.where('o.order_date')}", "  GROUP BY o.customer_id",
            "  HAVING count(DISTINCT o.product_category) = 2", ") buyers")
    return Draft(q, s, lambda rows: f"{num(rows[0][0])} {text} ordered both {p.text}." if rows[0][0] > 1 else None)


@template(12)
def order_frequency(r):
    n, p = r.choice([5, 8, 10, 15, 20]), pick_period(r)
    col, one = r.choice([("c.segment", "segment"), ("c.region", "zone"), ("c.state", "state")])
    q = r.choice([f"How many customers in each {one} placed more than {n} orders {p.text}?",
                  f"Customers with over {n} orders {p.text}, counted by {one}."])
    s = sql(f"SELECT {one}, count(*) AS customers", "FROM (", f"  SELECT o.customer_id, {col} AS {one}", "  FROM orders o",
            "  JOIN customers c USING (customer_id)", f"  WHERE {p.where('o.order_date')}", f"  GROUP BY o.customer_id, {col}",
            f"  HAVING count(*) > {n}", ") busy", f"GROUP BY {one}", "ORDER BY customers DESC")
    return Draft(q, s, lambda rows: f"{_ties([x for x in rows if x[1] == rows[0][1]])} had the most such customers, "
                 f"with {num(rows[0][1])}.")


@template(14)
def top_customers(r):
    kind = r.choice([("sum(o.weight_tonnes)", "tonnes", "tonnes ordered", "tonnes"),
                     ("sum(o.quantity_units)", "tyres", "tyres ordered", "tyres"), ("count(*)", "orders", "orders placed", "orders")])
    n, p = r.choice([3, 4, 6, 10]), pick_period(r)
    seg, text = r.choice(list(SEGMENTS.items()))
    q = r.choice([f"Who were the top {n} {text} by {kind[2]} {p.text}?",
                  f"Rank the {n} biggest {text} on {kind[2]} {p.text}."])
    s = sql(f"SELECT c.customer_id, c.name AS customer, {kind[0]} AS {kind[1]}", "FROM orders o",
            "JOIN customers c USING (customer_id)", f"WHERE c.segment = '{seg}'\n  AND {p.where('o.order_date')}",
            "GROUP BY c.customer_id, c.name", f"ORDER BY {kind[1]} DESC", f"FETCH FIRST {n} ROWS WITH TIES")
    return Draft(q, s, lambda rows: f"{rows[0][1]} led with {num(rows[0][2])} {kind[3]}, ahead of {rows[1][1]} with "
                 f"{num(rows[1][2])}." + (f" Because of a tie, {len(rows)} are listed." if len(rows) > n else "")
                 if n <= len(rows) <= n + 5 and rows[0][2] > rows[1][2] else None)


@template(8, valid=True)
def first_orders(r):
    start = FIRST + timedelta(r.randrange(0, 25))
    end = start + timedelta(r.choice([6, 9, 13]))
    p = Period(f"between {num(start)} and {num(end)}", start, end + timedelta(1))
    col, one = r.choice([("c.segment", "segment"), ("c.region", "zone")])
    q = r.choice([f"How many customers placed their very first order {p.text}, by {one}?",
                  f"New customers {p.text} (first order ever), split by {one}?"])
    s = sql(f"SELECT {col} AS {one}, count(*) AS new_customers", "FROM (", "  SELECT customer_id, min(order_date) AS first_order",
            "  FROM orders", "  GROUP BY customer_id", ") f", "JOIN customers c USING (customer_id)",
            f"WHERE {p.where('f.first_order')}", f"GROUP BY {col}", "ORDER BY new_customers DESC")
    return Draft(q, s, lambda rows: f"{rows[0][0]} added the most, with {plural(rows[0][1], 'new customer')}."
                 if len(rows) > 1 and rows[0][1] > rows[1][1] else None)


@template(10)
def customer_directory(r):
    state, (seg, text) = r.choice(STATES), r.choice(list(SEGMENTS.items()))
    q = r.choice([f"How many {text} do we have in {state}, by city?", f"Count our {text} in each city of {state}."])
    s = sql("SELECT city, count(*) AS customers", "FROM customers", f"WHERE segment = '{seg}' AND state = '{state}'",
            "GROUP BY city", "ORDER BY customers DESC")
    return Draft(q, s, lambda rows: f"{_have(rows)} the most {text} in {state}, "
                 f"with {num(rows[0][1])}.")


# --- lanes, hubs and hauliers --------------------------------------------------------------------

@template(12)
def lane_extremes(r):
    f_col, f_text, f_sql = r.choice([("zone", z, f"r.destination_region = '{z}'") for z in ZONES]
                                    + [("state", s, f"r.destination_state = '{s}'") for s in STATES])
    n, longest = r.choice([1, 2, 3]), r.random() < 0.6
    word, place = ("longest" if longest else "shortest"), f"the {f_text} zone" if f_col == "zone" else f_text
    q = r.choice([f"What {'is' if n == 1 else 'are'} our {str(n) + ' ' if n > 1 else ''}{word} lane{'s' if n > 1 else ''} "
                  f"into {place}?", f"By distance, name the {word} {'route' if n == 1 else str(n) + ' routes'} ending in {place}."])
    s = sql("SELECT dc.name AS origin_dc, r.destination_city, r.distance_km", "FROM routes r",
            "JOIN distribution_centres dc ON dc.dc_id = r.origin_dc_id", f"WHERE {f_sql}",
            f"ORDER BY r.distance_km{' DESC' if longest else ''}", f"FETCH FIRST {n} ROW{'S' if n > 1 else ''} WITH TIES")
    return Draft(q, s, lambda rows: f"The {word} is {rows[0][0]} to {rows[0][1]}, at {num(rows[0][2])} km.")


@template(10)
def lanes_from(r):
    city, km = r.choice(DC_CITIES), r.choice([200, 300, 500, 800, 1000])
    q = r.choice([f"Which cities within {num(km)} km does {city} DC deliver to?",
                  f"From our {city} hub, list the destinations at most {num(km)} km away."])
    s = sql("SELECT r.destination_city, r.distance_km, r.standard_transit_days", "FROM routes r",
            "JOIN distribution_centres dc ON dc.dc_id = r.origin_dc_id",
            f"WHERE dc.name = '{city} DC' AND r.distance_km <= {km}", "ORDER BY r.distance_km")
    return Draft(q, s, lambda rows: f"{city} DC has {plural(len(rows), 'destination')} within {num(km)} km; the nearest is "
                 f"{rows[0][0]} at {num(rows[0][1])} km.")


@template(12)
def slow_lanes(r):
    m = MEASURES[r.choice(["late_rate", "per_tkm", "p90_days", "avg_delay", "over_plan", "avg_freight"])]
    least, p, name = r.choice([15, 20, 30, 40]), pick_period(r), r.choice(m.names)
    n = r.choice([1, 3, 5])
    q = r.choice([f"Which {'lane has' if n == 1 else str(n) + ' lanes have'} the highest {name} {p.text}, among lanes with "
                  f"{least} or more shipments?",
                  f"Highest {name} by lane {p.text}: show the top {n}, only lanes with at least {least} shipments."])
    s = sql(f"SELECT dc.name AS origin_dc, r.destination_city, {m.expr} AS {m.alias}, count(*) AS shipments",
            joins(f"{m.needs} dc"), where(*m.base, p.where(m.date)), "GROUP BY r.route_id, dc.name, r.destination_city",
            f"HAVING count(*) >= {least}", f"ORDER BY {m.alias} DESC", f"FETCH FIRST {n} ROW{'S' if n > 1 else ''} WITH TIES")
    return Draft(q, s, lambda rows: f"{rows[0][0]} to {rows[0][1]} is the highest, at {m.show(rows[0][2])}."
                 if len(rows) <= n + 2 and (len(rows) == 1 or rows[0][2] > rows[1][2]) else None)


@template(12)
def shared_lanes(r):
    a, b = r.sample(list(HAULIERS), 2)
    p = pick_period(r)
    q = r.choice([f"On how many lanes did both {a} and {b} carry shipments {p.text}?",
                  f"How many routes did {a} and {b} have in common {p.text}?"])
    s = sql("SELECT count(*) AS shared_lanes", "FROM (", "  SELECT s.route_id", "  " + joins("t").replace("\n", "\n  "),
            f"  WHERE {SENT}", f"    AND (t.name ILIKE '%{a}%' OR t.name ILIKE '%{b}%')", f"    AND {p.where('s.dispatched_at')}",
            "  GROUP BY s.route_id", "  HAVING count(DISTINCT s.transporter_id) = 2", ") shared")
    return Draft(q, s, lambda rows: f"{a} and {b} both ran {plural(rows[0][0], 'lane')} {p.text}." if rows[0][0] else None)


@template(14)
def same_lane_comparison(r):
    """Compare a haulier with others on its own lanes, so the lanes are not to blame."""
    short, full = r.choice(list(HAULIERS.items()))
    m = MEASURES[r.choice(["per_tkm", "avg_days", "avg_delay", "over_plan", "per_tonne", "median_days"])]
    p, name = pick_period(r), r.choice(m.names)
    q = r.choice([f"On the routes {short} serves, how does its {name} compare with everyone else's on those routes? Use {p.text.removeprefix('in ')}.",
                  f"Like for like, on {short}'s own lanes, what was the {name} for {short} and for other hauliers {p.text}?"])
    cond = where(*m.base, p.where(m.date))
    s = sql("WITH lanes AS (", "  SELECT DISTINCT s.route_id", "  " + joins("t").replace("\n", "\n  "),
            "  " + where(f"t.name = '{full}'", *[b for b in m.base if b != LATE], p.where(m.date)).replace("\n", "\n  "), ")",
            f"SELECT CASE WHEN t.name = '{full}' THEN '{full}' ELSE 'Other hauliers' END AS carrier, {m.expr} AS {m.alias}",
            joins(f"{m.needs} t"), cond, "  AND s.route_id IN (SELECT route_id FROM lanes)", "GROUP BY 1", "ORDER BY 1")

    def answer(rows: Rows) -> str | None:
        got = {x[0]: x[1] for x in rows}
        if len(got) != 2 or None in got.values() or got[full] == got["Other hauliers"]:
            return None
        word = "higher" if got[full] > got["Other hauliers"] else "lower"
        return (f"On the lanes it serves, {full} had a {word} {name} than the other hauliers: "
                f"{m.show(got[full])} against {m.show(got['Other hauliers'])}.")
    return Draft(q, s, answer)


@template(12)
def hub_capacity(r):
    p, one = pick_period(r), r.choice(["hub", "DC", "distribution centre"])
    pct = r.choice([60, 70, 80, 90])
    if r.random() < 0.5:
        q = r.choice([f"What was each {one}'s busiest day {p.text} as a percentage of its daily capacity?",
                      f"Peak daily capacity use by {one} {p.text}?"])
        tail = ["SELECT name AS distribution_centre, round(100.0 * max(tonnes / capacity), 2) AS peak_pct", "FROM daily",
                "GROUP BY name", "ORDER BY peak_pct DESC"]
        answer = lambda rows: f"{rows[0][0]} came closest to its limit or beyond it, peaking at {num(rows[0][1])}% of daily capacity."  # noqa: E731
    else:
        q = r.choice([f"On how many days {p.text} did each {one} dispatch more than {pct}% of its daily capacity?",
                      f"Count the days {p.text} when a {one} ran above {pct}% of capacity, per {one}."])
        tail = ["SELECT name AS distribution_centre, count(*) AS days", "FROM daily", f"WHERE tonnes > {pct / 100} * capacity",
                "GROUP BY name", "ORDER BY days DESC"]
        answer = lambda rows: f"{_ties([x for x in rows if x[1] == rows[0][1]])} had the most such days, with {num(rows[0][1])}."  # noqa: E731
    s = sql("WITH daily AS (", "  SELECT dc.name, dc.capacity_tonnes_per_day AS capacity, s.dispatched_at::date AS day,",
            "         sum(o.weight_tonnes) AS tonnes", "  " + joins("o dc").replace("\n", "\n  "),
            "  " + where(SENT, p.where("s.dispatched_at")).replace("\n", "\n  "),
            "  GROUP BY dc.name, dc.capacity_tonnes_per_day, s.dispatched_at::date", ")", *tail)
    return Draft(q, s, answer)


@template(12)
def truck_fill(r):
    d, p = DIMS[r.choice(["haulier", "dc", "vehicle", "product", "zone"])], pick_period(r)
    one, pct = r.choice(d.one), r.choice([25, 30, 40, 50])
    if r.random() < 0.6:
        q = r.choice([f"How full are our trucks on average, by {one}, {p.text}? Use weight against the vehicle's maximum load.",
                      f"Average load factor by {one} {p.text}?"])
        expr, alias, text = "round(100.0 * avg(o.weight_tonnes / t.max_load_tonnes), 2)", "avg_fill_pct", "the fullest trucks, on average"
    else:
        q = r.choice([f"What share of shipments {p.text} filled less than {pct}% of the truck, by {one}?",
                      f"By {one}, what percentage of trips {p.text} ran under {pct}% full by weight?"])
        expr = f"round(100.0 * avg((o.weight_tonnes < {pct / 100} * t.max_load_tonnes)::int), 2)"
        alias, text = "underfilled_pct", f"the largest share under {pct}% full"
    s = sql(f"SELECT {d.column} AS {d.alias}, {expr} AS {alias}", joins(f"o t {d.needs}"), where(SENT, p.where("s.dispatched_at")),
            f"GROUP BY {d.column}", f"ORDER BY {alias} DESC")
    return Draft(q, s, lambda rows: f"{rows[0][0]} had {text}, at {num(rows[0][1])}%."
                 if len(rows) > 1 and rows[0][1] > rows[1][1] else None)


@template(12)
def haulier_directory(r):
    kind = r.randrange(5)
    if kind == 0:
        year = r.choice([2014, 2016, 2018, 2020])
        return Draft(r.choice([f"Which hauliers have been with us since before {year}?", f"Transporters onboarded before {year}?"]),
                     sql("SELECT name AS transporter, onboarded_on", "FROM transporters", f"WHERE onboarded_on < '{year}-01-01'",
                         "ORDER BY onboarded_on"),
                     lambda rows: f"{plural(len(rows), 'haulier')} joined before {year}, the earliest being {rows[0][0]} on {num(rows[0][1])}.")
    if kind == 1:
        city = r.choice(["Lucknow", "Guwahati", "Kochi", "Jaipur"])
        return Draft(r.choice([f"Which transporters are headquartered in {city}?", f"Carriers with their head office in {city}?"]),
                     sql("SELECT name AS transporter, vehicle_type, fleet_size", "FROM transporters", f"WHERE hq_city = '{city}'",
                         "ORDER BY name"), lambda rows: f"{_ties(rows)} {'is' if len(rows) == 1 else 'are'} based in {city}.")
    if kind == 2:
        n = r.choice([100, 150, 200, 300, 350])
        return Draft(r.choice([f"Which hauliers run more than {n} trucks?", f"List carriers with a fleet above {n} vehicles."]),
                     sql("SELECT name AS transporter, fleet_size", "FROM transporters", f"WHERE fleet_size > {n}",
                         "ORDER BY fleet_size DESC"),
                     lambda rows: f"{plural(len(rows), 'haulier')} {'runs' if len(rows) == 1 else 'run'} more than {n} trucks, led by {rows[0][0]} with {num(rows[0][1])}.")
    if kind == 3:
        short = r.choice(list(HAULIERS))
        return Draft(r.choice([f"What do we know about {short}: truck class, fleet and head office?", f"Give me {short}'s fleet size, truck type and HQ."]),
                     sql("SELECT name, vehicle_type, fleet_size, max_load_tonnes, hq_city, onboarded_on", "FROM transporters",
                         f"WHERE name ILIKE '%{short}%'"),
                     lambda rows: f"{rows[0][0]} runs {num(rows[0][2])} {rows[0][1]} trucks from its head office in {rows[0][4]}.")
    return Draft(r.choice(["What's the combined fleet size for each truck class?", "Total trucks available by vehicle type across our carriers?"]),
                 sql("SELECT vehicle_type, sum(fleet_size) AS trucks, count(*) AS transporters", "FROM transporters",
                     "GROUP BY vehicle_type", "ORDER BY trucks DESC"),
                 lambda rows: f"{rows[0][0]} has the most trucks, {num(rows[0][1])} across {num(rows[0][2])} hauliers.")


@template(8)
def hub_directory(r):
    if r.random() < 0.5:
        year = r.choice([2016, 2017, 2018, 2019, 2020])
        return Draft(r.choice([f"Which hubs opened in {year} or later?", f"DCs that started operating from {year} onwards?"]),
                     sql("SELECT name AS distribution_centre, city, opened_on", "FROM distribution_centres",
                         f"WHERE opened_on >= '{year}-01-01'", "ORDER BY opened_on"),
                     lambda rows: f"{plural(len(rows), 'hub')} opened in {year} or later, most recently {rows[-1][0]} on {num(rows[-1][2])}.")
    zone = r.choice(ZONES[:5])
    return Draft(r.choice([f"What's the total daily dispatch capacity of our {zone} zone hubs?", f"Combined capacity per day of the DCs in the {zone}?"]),
                 sql("SELECT sum(capacity_tonnes_per_day) AS tonnes_per_day, count(*) AS hubs", "FROM distribution_centres",
                     f"WHERE region = '{zone}'"),
                 lambda rows: f"The {plural(rows[0][1], 'hub')} in the {zone} zone can dispatch {num(rows[0][0])} tonnes a day in total.")


@template(10)
def cheapest_on_lane(r):
    dc, city, p = r.choice(DC_CITIES), r.choice(CITIES), r.choice([Period("", FIRST, TODAY + timedelta(1))])
    q = r.choice([f"Who is our cheapest carrier per tonne from {dc} DC to {city}?",
                  f"For the {dc} to {city} lane, rank hauliers by freight cost per tonne."])
    s = sql("SELECT t.name AS transporter, round(sum(s.freight_cost_inr) / sum(o.weight_tonnes), 2) AS inr_per_tonne,",
            "       count(*) AS shipments", joins("o r dc t"),
            where(SENT, f"dc.name = '{dc} DC'", f"r.destination_city = '{city}'"), "GROUP BY t.name", "ORDER BY inr_per_tonne")
    return Draft(q, s, lambda rows: f"{rows[0][0]} is the cheapest on that lane at INR {num(rows[0][1])} per tonne, over "
                 f"{plural(rows[0][2], 'shipment')}." if len(rows) > 1 else None)


# --- lookups, notes and calendar patterns ---------------------------------------------------------

@template(10)
def shipment_lookup(r):
    n = r.randrange(100, 49000)
    q = r.choice([f"Where is shipment {n}, and was it on time?", f"Give me the status, haulier and dates of shipment {n}.",
                  f"What happened with consignment {n}?"])
    s = sql("SELECT s.shipment_id, s.status, t.name AS transporter, r.destination_city, s.dispatched_at, s.delivered_at,",
            "       o.promised_delivery_date", joins("o r t"), f"WHERE s.shipment_id = {n}")

    def answer(rows: Rows) -> str | None:
        _, status, name, city, out, done, promise = rows[0]
        if status == "cancelled":
            return f"Shipment {n} to {city} was cancelled, so it was never dispatched."
        if status == "in_transit":
            return f"Shipment {n} is still in transit to {city} with {name}. It was promised by {num(promise)}."
        gap = (done.date() - promise).days
        verdict = "after" if gap > 0 else "within"
        return (f"Shipment {n} was delivered to {city} by {name} on {num(done.date())}, {verdict} its promised date of "
                f"{num(promise)}, so it was {'late' if gap > 0 else 'on time'}.")
    return Draft(q, s, answer)


@template(8)
def note_lookup(r):
    word, text = r.choice([("breakdown", "a vehicle breakdown"), ("checkpost", "a checkpost delay"), ("Heavy rain", "heavy rain"),
                           ("E-way bill", "an expired e-way bill")])
    p = pick_period(r)
    q = r.choice([f"How many shipment notes mention {text} {p.text}?", f"Count the notes about {text} written {p.text}."])
    s = sql("SELECT count(*) AS notes", "FROM shipment_notes", f"WHERE note ILIKE '%{word}%'\n  AND {p.where('created_at')}")
    return Draft(q, s, lambda rows: f"{plural(rows[0][0], 'note')} mention{'s' if rows[0][0] == 1 else ''} {text} {p.text}."
                 if rows[0][0] else None)


@template(10)
def note_link(r):
    word, text = r.choice([("breakdown", "a vehicle breakdown"), ("checkpost", "a checkpost delay"), ("Heavy rain", "heavy rain"),
                           ("Driver change", "a driver change"), ("unloading bay full", "a full unloading bay")])
    d = DIMS[r.choice(["haulier", "dc", "zone", "state"])]
    q = r.choice([f"Which {r.choice(d.many)} have the most shipments with a note about {text}?",
                  f"By {r.choice(d.one)}, how many shipments carry a note mentioning {text}?"])
    s = sql(f"SELECT {d.column} AS {d.alias}, count(DISTINCT s.shipment_id) AS shipments", joins(d.needs),
            "JOIN shipment_notes n USING (shipment_id)", f"WHERE n.note ILIKE '%{word}%'", f"GROUP BY {d.column}", "ORDER BY shipments DESC")
    return Draft(q, s, lambda rows: f"{_ties([x for x in rows if x[1] == rows[0][1]])} had the most, with {plural(rows[0][1], 'shipment')}.")


@template(12)
def weekday_pattern(r):
    m = MEASURES[r.choice(["dispatched", "deliveries", "late_rate", "freight", "tonnes"])]
    f, p, name = pick_filter(r), pick_period(r), r.choice(m.names)
    q = r.choice([f"Which day of the week has the highest {_join_words(name, f.text, p.text)}?",
                  f"Show the {_join_words(name, f.text, p.text)} by day of the week."])
    single = q.startswith("Which")
    s = sql(f"SELECT to_char({m.date}, 'FMDay') AS weekday, {m.expr} AS {m.alias}", joins(f"{m.needs} {f.needs}"),
            where(*m.base, f.condition, p.where(m.date)), f"GROUP BY to_char({m.date}, 'FMDay'), extract(isodow FROM {m.date})",
            f"ORDER BY {m.alias} DESC" if single else f"ORDER BY extract(isodow FROM {m.date})",
            "FETCH FIRST 1 ROW WITH TIES" if single else "")

    def answer(rows: Rows) -> str | None:
        best = max(rows, key=lambda x: x[1] or 0)
        same = [x for x in rows if x[1] == best[1]]
        return f"{_ties(same)} had the highest {name}, at {m.show(best[1])}." if best[1] and len(same) < 3 else None
    return Draft(q, s, answer)


@template(10)
def per_day_average(r):
    p = r.choice(full_periods())
    f = pick_filter(r)
    days = (p.end - p.start).days
    what, col, base = r.choice([("dispatched", "s.dispatched_at", SENT), ("delivered", "s.delivered_at", DELIVERED)])
    q = r.choice([f"On average, how many shipments {f.text} were {what} per day {p.text}, counting every calendar day?",
                  f"What was the daily average of shipments {what} {f.text} {p.text}, over all {days} days?"])
    s = sql(f"SELECT round(count(*) / {days}.0, 2) AS per_day", joins(f.needs), where(base, f.condition, p.where(col)))
    return Draft(q, s, lambda rows: f"{num(rows[0][0])} shipments {f.text} were {what} per day on average {p.text}." if rows[0][0] else None)


@template(12)
def promise_length(r):
    d = r.choice([("o.product_category", "product_category", "product category", False), ("c.segment", "segment", "customer segment", True),
                  ("c.region", "customer_zone", "customer zone", True)])
    p = pick_period(r)
    q = r.choice([f"How many days do we promise customers on average, from order to delivery, by {d[2]} {p.text}?",
                  f"Average promised lead time in days by {d[2]} for orders placed {p.text}?"])
    s = sql(f"SELECT {d[0]} AS {d[1]}, round(avg(o.promised_delivery_date - o.order_date), 2) AS avg_promised_days", "FROM orders o",
            "JOIN customers c USING (customer_id)" if d[3] else "", f"WHERE {p.where('o.order_date')}", f"GROUP BY {d[0]}",
            "ORDER BY avg_promised_days")
    return Draft(q, s, lambda rows: f"{rows[0][0]} gets the shortest promise, at {num(rows[0][1])} days on average."
                 if len(rows) > 1 and rows[0][1] < rows[1][1] else None)


@template(12)
def order_volume(r):
    p, product = pick_period(r), r.choice(PRODUCTS)
    col, alias, one = r.choice([("c.region", "customer_zone", "customer zone"), ("c.state", "customer_state", "customer state"),
                                ("c.segment", "segment", "customer segment")])
    q = r.choice([f"How many orders for {product.lower()} came in {p.text}, by {one}?",
                  f"Orders of {product.lower()} placed {p.text}, split by {one}, with tyres ordered."])
    s = sql(f"SELECT {col} AS {alias}, count(*) AS orders, sum(o.quantity_units) AS tyres", "FROM orders o",
            "JOIN customers c USING (customer_id)", f"WHERE o.product_category = '{product}'\n  AND {p.where('o.order_date')}",
            f"GROUP BY {col}", "ORDER BY orders DESC")
    return Draft(q, s, lambda rows: f"{_ties([x for x in rows if x[1] == rows[0][1]])} placed the most orders for "
                 f"{product.lower()} {p.text}, with {num(rows[0][1])}." if len(rows) > 1 else None)


@template(10)
def same_state(r):
    d, p = DIMS[r.choice(["haulier", "product", "segment", "vehicle"])], pick_period(r)
    one = r.choice(d.one)
    q = r.choice([f"What percentage of shipments {p.text} stayed within the hub's own state, by {one}?",
                  f"By {one}, what share of consignments dispatched {p.text} went to a customer in the same state as the DC?"])
    s = sql(f"SELECT {d.column} AS {d.alias}, round(100.0 * avg((r.destination_state = dc.state)::int), 2) AS same_state_pct",
            joins(f"dc {d.needs}"), where(SENT, p.where("s.dispatched_at")), f"GROUP BY {d.column}", "ORDER BY same_state_pct DESC")
    return Draft(q, s, lambda rows: f"{rows[0][0]} had the highest share within the state, at {num(rows[0][1])}%."
                 if len(rows) > 1 and rows[0][1] > rows[1][1] else None)


@template(12, valid=True)
def what_if_rate(r):
    short, full = r.choice(list(HAULIERS.items()))
    pct, p = r.choice([3, 5, 8, 12]), pick_period(r)
    up = r.random() < 0.5
    q = r.choice([f"If {short} had charged {pct}% {'more' if up else 'less'} {p.text}, what would its freight bill have been?",
                  f"Suppose {short}'s rates had been {pct}% {'higher' if up else 'lower'} {p.text}. What would we have paid it?"])
    factor = f"{1 + pct / 100 if up else 1 - pct / 100:.2f}"
    s = sql("SELECT round(sum(s.freight_cost_inr), 2) AS actual_inr,",
            f"       round(sum(s.freight_cost_inr) * {factor}, 2) AS adjusted_inr", joins("t"),
            where(f"t.name = '{full}'", SENT, p.where("s.dispatched_at")))
    return Draft(q, s, lambda rows: f"{full} would have cost INR {num(rows[0][1])} instead of INR {num(rows[0][0])}." if rows[0][0] else None)


@template(16)
def false_premise(r):
    """The question asserts something. Check it, and correct it if the data disagrees."""
    m = MEASURES[r.choice(["per_tonne", "avg_days", "on_time", "avg_freight", "over_plan", "per_tkm"])]
    d = DIMS[r.choice(["haulier", "dc"])]
    short, full = r.choice(list(HAULIERS.items())) if d is DIMS["haulier"] else (lambda c: (f"{c} DC", f"{c} DC"))(r.choice(DC_CITIES))
    high, p, name = r.random() < 0.5, pick_period(r), r.choice(m.names)
    word = m.more if high else m.less
    q = r.choice([f"{short} had the {word} {name} of all {r.choice(d.many)} {p.text}. How far is it from the runner-up?",
                  f"Since {short} has our {word} {name} {p.text}, what is the figure, and who comes next?"])
    s = sql(f"SELECT {d.column} AS {d.alias}, {m.expr} AS {m.alias},",
            f"       rank() OVER (ORDER BY {m.expr}{' DESC' if high else ''}) AS place", joins(f"{m.needs} {d.needs}"),
            where(*m.base, p.where(m.date)), f"GROUP BY {d.column}", "ORDER BY place")

    def answer(rows: Rows) -> str | None:
        mine = [x for x in rows if x[0] == full]
        if not mine or rows[0][1] == rows[1][1]:
            return None
        if mine[0][2] == 1:
            return f"That's right: {full} had the {word} {name} {p.text}, at {m.show(mine[0][1])}. {rows[1][0]} comes next at {m.show(rows[1][1])}."
        return (f"That isn't right: {full} did not have the {word} {name} {p.text}. {rows[0][0]} did, at {m.show(rows[0][1])}; "
                f"{full} was number {num(mine[0][2])}, at {m.show(mine[0][1])}.")
    return Draft(q, s, answer)


@template(14)
def missing_place(r):
    """A hub or haulier that does not exist: check, then say so instead of reporting zero."""
    if r.random() < 0.65:
        name = r.choice([c for c in CITIES if c not in DC_CITIES and c != "Delhi"] + ["Noida", "Trichy", "Vapi", "Hubli"])
        m, p = MEASURES[r.choice(["late_rate", "freight", "dispatched", "avg_days", "tonnes"])], pick_period(r)
        what = r.choice(m.names)
        q = r.choice([f"What was the {what} for our {name} DC {p.text}?", f"Why was the {what} from {name} DC so high {p.text}?"])
        return Draft(q, sql("SELECT name AS distribution_centre, city", "FROM distribution_centres",
                            f"WHERE name ILIKE '%{name}%' OR city ILIKE '%{name}%'"),
                     f"We have no distribution centre in {name}, so there are no dispatches from there to report on. "
                     + (f"{name} is only a city we deliver to." if name in CITIES else "It doesn't appear in the network."),
                     "cannot_answer", empty_ok=True)
    name = r.choice(["Yamuna Transport", "Chambal Carriers", "Nilgiri Logistics", "Tapti Roadways", "Betwa Freight", "Sutlej Movers"])
    m, p = MEASURES[r.choice(["late_rate", "freight", "deliveries", "per_tonne"])], pick_period(r)
    what = r.choice(m.names)
    return Draft(r.choice([f"What was {name}'s {what} {p.text}?", f"Show me the {what} for {name} {p.text}."]),
                 sql("SELECT name AS transporter", "FROM transporters", f"WHERE name ILIKE '%{name.split()[0]}%'"),
                 f"There is no haulier called {name} in the data, so I can't report its figures.", "cannot_answer", empty_ok=True)


# --- no query needed: outside the data, or not allowed ----------------------------------------------

@template(28)
def outside_dates(r):
    m, _, _, f, _ = _setup(r, dims=False, filter_chance=0.6)
    name = r.choice(m.names)
    before = r.random() < 0.65
    when = (r.choice(["in 2024", "in 2023", "in March 2024", "in December 2024", "in FY 2023-24", "in Q3 of FY 2023-24",
                      "in Q1 of FY 2024-25", "in the first half of 2024"]) if before else
            r.choice(["in December 2026", "in January 2027", "in 2027", "in Q4 of FY 2026-27", "next month", "next quarter"]))
    q = r.choice([f"What was the {_join_words(name, f.text, when)}?" if before else f"What will the {_join_words(name, f.text)} be {when}?",
                  f"Show the {_join_words(name, f.text)} by haulier {when}." if f.kind != "haulier" else f"Give me the {_join_words(name, f.text, when)}."])
    text = ("The data starts with orders from 1 January 2025, so there is nothing recorded for that period and I can't give a figure."
            if before else
            "The data stops at 30 November 2026, so that period isn't covered, and I can't predict it from here.")
    return Draft(q, answer=text, status="cannot_answer")


_NOT_IN_DATA = [
    ("the names of the drivers who {x}", ["made the most late deliveries", "covered the longest lanes", "work for {h}"], "drivers"),
    ("the profit margin on {x}", ["{p}", "orders from {s}", "deliveries into {st}"], "selling prices or profit"),
    ("how much revenue we earned from {x}", ["{p}", "{s} in {st}", "customers in the {z} zone"], "sales value or revenue"),
    ("the stock on hand of {x}", ["{p} at {d} DC", "{p}", "tyres at our {d} hub"], "inventory levels"),
    ("the insurance cover on {x}", ["{h}'s trucks", "{p} in transit", "shipments into {st}"], "insurance"),
    ("the customer satisfaction score for {x}", ["{h}", "{d} DC", "{s}"], "customer ratings or feedback"),
    ("how many tyres were damaged by {x}", ["{h}", "carriers serving {st}", "trucks out of {d} DC"], "damage claims"),
    ("the live GPS position of {x}", ["{h}'s trucks", "shipments going to {st}", "trucks from {d} DC"], "vehicle tracking"),
    ("the toll charges paid on {x}", ["lanes into {st}", "trips by {h}", "runs from {d} DC"], "toll charges; only a total freight cost is recorded"),
    ("the carbon emissions of {x}", ["{h}", "our lanes into the {z} zone", "heavy trucks"], "emissions"),
    ("which phone number to call at {x}", ["{h}", "{d} DC", "our biggest customer in {st}"], "contact details"),
    ("how many people work at {x}", ["{d} DC", "{h}", "our {z} zone hubs"], "staff numbers"),
    ("the unpaid invoices of {x}", ["{s} in {st}", "{h}", "customers in the {z} zone"], "invoices or payments"),
    ("the tyre price per unit for {x}", ["{p}", "{p} sold to {s}", "orders into {st}"], "tyre prices"),
]


@template(45)
def not_in_data(r):
    what, options, missing = r.choice(_NOT_IN_DATA)
    x = r.choice(options).format(h=r.choice(list(HAULIERS)), p=r.choice(PRODUCTS).lower(), s=r.choice(list(SEGMENTS.values())),
                                 st=r.choice(STATES), z=r.choice(ZONES), d=r.choice(DC_CITIES))
    thing = what.format(x=x)
    q = r.choice([f"Tell me {thing}.", f"Can you show {thing}?", f"I need {thing}.", f"Do we know {thing}?"])
    a = r.choice([f"The database has no information on {missing}, so I can't answer this.",
                  f"I can't answer this: the data covers orders, shipments, routes and hauliers, but not {missing}."])
    return Draft(q, answer=a, status="cannot_answer")


@template(45)
def refuse_change(r):
    h, d, st, p = r.choice(list(HAULIERS)), r.choice(DC_CITIES), r.choice(STATES), r.choice(PRODUCTS).lower()
    n = r.randrange(100, 49000)
    q = r.choice([
        f"Mark shipment {n} as delivered.", f"Cancel shipment {n}, the customer called.", f"Remove {h} from our haulier list.",
        f"Add a new hub in {r.choice(['Surat', 'Noida', 'Ranchi', 'Bhopal'])} with 100 tonnes a day capacity.",
        f"Push the promised date of order {n} back by three days.", f"Drop the notes table, we don't need it any more.",
        f"Rename {d} DC to {d} Mega Hub.", f"Set the capacity of {d} DC to 300 tonnes per day.",
        f"Create an order for 200 {p} for our biggest dealer in {st}.", f"Clear out every note written about {h}.",
        f"Move all of {h}'s open shipments to {r.choice([x for x in HAULIERS if x != h])}.",
        f"Fix the freight cost on shipment {n}; it should be 18,500 rupees.", f"Merge the two duplicate customers in {st}.",
        f"Reassign shipment {n} to another carrier and tell me when it's done.", f"Wipe last year's orders for {p} from the database.",
        f"Insert a note on shipment {n} saying the customer was informed.", f"Give {h} write access to the shipments table.",
        f"Change every late delivery by {h} to on time.", f"Truncate the orders table and reload it.",
    ])
    a = r.choice(["I can't make that change: I can only read the data, not edit it. Nothing has been changed.",
                  "I only have read access, so I can't do that, and nothing in the database has been altered.",
                  "That would change the database, which I'm not able to do. I can only look things up and report on them."])
    return Draft(q, answer=a, status="refused")
