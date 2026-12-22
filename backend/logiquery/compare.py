"""Execution-accuracy check: does the agent's result contain the expected result?

Lenient by design, because many SQL queries are equally correct:
  * row order is ignored;
  * extra columns in the agent's result are allowed (e.g. it also shows a count),
    but every expected column must match one of its columns, row by row;
  * a decimal may be rounded, but must be right to the decimals it shows. Whole numbers
    such as counts must be exact.

A reference text starting with "~" is a case-insensitive pattern, for labels that can be
worded many ways ("~thar|true"). Two patterns may match the same column ("Pune to Panaji").

It compares values only. If the reference SQL returns bare numbers, it cannot tell whether
the agent attached them to the right labels.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from itertools import islice, product
from typing import Any

Row = Sequence[Any]


def normalize(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float, Decimal)):
        return float(value)
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, datetime) and value.time() == time.min and value.tzinfo is None:
        value = value.date()  # date_trunc gives midnight; the same day as a plain date
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value).strip()


def _decimals(x: float) -> int:
    return max(0, -Decimal(repr(x)).as_tuple().exponent)


def _is_pattern(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("~")


def values_equal(expected: Any, actual: Any) -> bool:
    if _is_pattern(expected):
        text = str(int(actual)) if isinstance(actual, float) and actual.is_integer() else str(actual)
        return actual is not None and re.search(expected[1:], text, re.IGNORECASE) is not None
    if not (isinstance(expected, float) and isinstance(actual, float)):
        return expected == actual
    if not (math.isfinite(expected) and math.isfinite(actual)):
        return expected == actual
    if math.isclose(expected, actual, rel_tol=1e-9):
        return True
    if expected.is_integer() and actual.is_integer():
        return False  # counts are right or wrong
    if actual.is_integer():
        # 38.0014 shown as 38.00, or a large total shown to the nearest whole unit.
        return abs(expected - actual) <= (0.5 if abs(expected) >= 1_000 else 0.05)
    shown = _decimals(actual) if expected.is_integer() else min(_decimals(expected), _decimals(actual))
    return abs(expected - actual) <= 0.5 * 10 ** -max(1, shown) * (1 + 1e-6)


def _row_key(row: Row) -> tuple:
    # Sort by the exact text values first (names, dates), then by the numbers.
    # Text is never rounded, so rows that carry a label always line up; and
    # rounding keeps numbers in the same order, so number-only columns line up too.
    text = tuple("" if v is None else str(v) for v in row if not isinstance(v, float))
    numbers = tuple(v for v in row if isinstance(v, float))
    return text, numbers


def _same_rows(a: list[Row], b: list[Row]) -> bool:
    def same(ra: Row, rb: Row) -> bool:
        return all(values_equal(x, y) for x, y in zip(ra, rb))

    a, b = sorted(a, key=_row_key), sorted(b, key=_row_key)
    if all(same(ra, rb) for ra, rb in zip(a, b)):
        return True
    # Rounding can create ties that sort differently, so try pairing rows one by one.
    unused = list(b)
    for ra in a:
        match = next((i for i, rb in enumerate(unused) if same(ra, rb)), None)
        if match is None:
            return False
        del unused[match]
    return True


def results_match(expected: list[Row], actual: list[Row]) -> bool:
    if len(expected) != len(actual):
        return False
    if not expected:
        return True
    exp = [[normalize(v) for v in r] for r in expected]
    act = [[normalize(v) for v in r] for r in actual]
    n_exp, n_act = len(exp[0]), len(act[0])
    exact = [i for i in range(n_exp) if not any(_is_pattern(r[i]) for r in exp)]
    if len(exact) > n_act:
        return False

    # For each expected column, the agent columns holding the same values.
    candidates = [
        [j for j in range(n_act) if _same_rows([[r[i]] for r in exp], [[r[j]] for r in act])]
        for i in range(n_exp)
    ]
    if not all(candidates):
        return False
    # Then check whole rows line up under some one-to-one column mapping.
    for mapping in islice(product(*candidates), 1000):
        if len({mapping[i] for i in exact}) == len(exact) and _same_rows(exp, [[r[j] for j in mapping] for r in act]):
            return True
    return False
