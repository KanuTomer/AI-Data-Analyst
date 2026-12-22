"""Does the sentence the user reads agree with the result it is based on?

The SQL can be right while the sentence states a wrong figure. This finds numbers in the
answer that do not come from the result. A number is supported if it is in the result, in
the question, or follows from the result by simple arithmetic a person would do in their
head: a difference, a total, a share, or a change of unit (lakh, crore, percent).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal
from itertools import combinations
from typing import Any

from .compare import normalize

MAX_ROWS = 100  # beyond this almost any number would be "supported" by accident

_QUOTED = re.compile(r'"[^"]*"|\u201c[^\u201d]*\u201d|\u2018[^\u2019]*\u2019')
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_NOT_FIGURES = re.compile(  # list numbering, times, dates, financial years and calendar years
    rf"(?:^|\s)\d{{1,2}}[.)]\s|\b\d{{1,2}}:\d{{2}}\b|\d{{4}}-\d{{2}}-\d{{2}}|\bfy\s*\d{{2,4}}(?:\s*[-/\u2013]\s*\d{{2,4}})?|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}\b"
    rf"|\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?!,?\d)|\b(?:19|20)\d{{2}}(?:\s*[-/\u2013]\s*\d{{2}})?\b(?![,.]\d)|\bq[1-4]\b|\bh[12]\b",
    re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> list[Decimal]:
    return [Decimal(m.replace(",", "")) for m in _NUMBER.findall(_NOT_FIGURES.sub(" ", text))]


def unsupported_numbers(question: str, answer: str, rows: Sequence[Sequence[Any]]) -> list[str]:
    """Figures in the answer that neither the result nor the question explains."""
    if len(rows) > MAX_ROWS:
        return []
    table = [[normalize(v) for v in row] for row in rows]
    columns = [[r[i] for r in table if isinstance(r[i], float)] for i in range(len(table[0]))] if table else []
    known = {abs(v) for column in columns for v in column} | {float(len(rows))}
    known |= {float(n) for row in table for v in row if isinstance(v, str) for n in _numbers(v)}
    for group in columns + [[v for v in row if isinstance(v, float)] for row in table]:
        known |= {abs(a - b) for a, b in combinations(group, 2)}
        known |= {100 * a / b for a in group for b in group if b}
    known |= {abs(sum(column)) for column in columns}
    known |= {abs(100 - v) for v in known if v <= 100}
    known |= {v / unit for v in known for unit in (1e3, 1e5, 1e6, 1e7)} | {100 * v for v in known if v <= 1}
    asked = set(_numbers(question))

    def explained(n: Decimal) -> bool:
        half_step = 0.5 * 10.0 ** n.as_tuple().exponent * (1 + 1e-6)  # right to the digits it shows
        return n in asked or any(abs(float(n) - k) <= half_step for k in known)

    return [str(n) for n in _numbers(_QUOTED.sub(" ", answer)) if not explained(n)]
