"""Execution-accuracy check: does the agent's result contain the expected result?

Lenient by design, because many SQL queries are equally correct:
  * row order is ignored;
  * extra columns in the agent's result are allowed (e.g. it also shows a count),
    but every expected column must match one of its columns, row by row;
  * numbers match within a small tolerance, so rounding to 1 or 2 decimals is fine.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime, timedelta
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
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value).strip()


def values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-3, abs_tol=0.05)
    return a == b


def _row_key(row: Row) -> tuple:
    # Sort by the exact text values first (names, dates), then by the numbers.
    # Text is never rounded, so rows that carry a label always line up; and
    # rounding keeps numbers in the same order, so number-only columns line up too.
    text = tuple("" if v is None else str(v) for v in row if not isinstance(v, float))
    numbers = tuple(v for v in row if isinstance(v, float))
    return text, numbers


def _same_rows(a: list[Row], b: list[Row]) -> bool:
    return all(all(values_equal(x, y) for x, y in zip(ra, rb))
               for ra, rb in zip(sorted(a, key=_row_key), sorted(b, key=_row_key)))


def results_match(expected: list[Row], actual: list[Row]) -> bool:
    if len(expected) != len(actual):
        return False
    if not expected:
        return True
    exp = [[normalize(v) for v in r] for r in expected]
    act = [[normalize(v) for v in r] for r in actual]
    n_exp, n_act = len(exp[0]), len(act[0])
    if n_exp > n_act:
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
        if len(set(mapping)) == n_exp and _same_rows(exp, [[r[j] for j in mapping] for r in act]):
            return True
    return False
