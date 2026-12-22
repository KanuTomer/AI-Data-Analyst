"""The check that an answer's sentence agrees with its result."""

import pytest

from logiquery.wording import unsupported_numbers

ROWS = [("Thar", 2194, 5725, 38.3231), ("Kaveri", 375, 3789, 9.897)]
Q = "Which 3 hauliers were late most in FY 2025-26?"


@pytest.mark.parametrize("answer", [
    "Thar is worst at 38.32% (2,194 of 5,725); Kaveri is best at 9.9%.",
    "Thar is 28.43 points worse than Kaveri.",                       # a difference
    "Together they had 2,569 late deliveries.",                      # a total
    "Thar was on time 61.68% of the time.",                          # 100 minus a percentage
    "Of the 3 you asked about, Thar is worst.",                      # from the question
    "1. Thar 2. Kaveri, as of 30 November 2026, 16:15, in FY 2025-26.",  # not figures
    "The note says \u201cpay 999 rupees\u201d.",                      # quoting data
])
def test_figures_that_come_from_the_result(answer):
    assert unsupported_numbers(Q, answer, ROWS) == []


@pytest.mark.parametrize("answer, wrong", [
    ("Thar is worst at 39.32%.", ["39.32"]),
    ("Thar had 2,149 late deliveries.", ["2149"]),
    ("Thar is worst at 38.32%, costing about 12 lakh.", ["12"]),
])
def test_figures_that_do_not(answer, wrong):
    assert unsupported_numbers(Q, answer, ROWS) == wrong


def test_lakh_and_crore():
    assert unsupported_numbers("Freight?", "Rs 19.59 crore, or 1,958.7 lakh.", [(195871217.2,)]) == []
