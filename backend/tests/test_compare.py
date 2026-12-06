"""The execution-accuracy comparison."""

from datetime import timedelta
from decimal import Decimal

from logiquery.compare import results_match

EXPECTED = [("Thar", Decimal("38.27")), ("Kaveri", Decimal("9.93"))]


def test_identical():
    assert results_match(EXPECTED, list(EXPECTED))


def test_row_order_ignored():
    assert results_match(EXPECTED, [("Kaveri", 9.93), ("Thar", 38.27)])


def test_rounding_tolerated():
    assert results_match(EXPECTED, [("Thar", 38.3), ("Kaveri", 9.9)])


def test_extra_and_reordered_columns_allowed():
    assert results_match(EXPECTED, [(1, 38.27, "Thar"), (2, 9.93, "Kaveri")])


def test_wrong_value_fails():
    assert not results_match(EXPECTED, [("Thar", 30.0), ("Kaveri", 9.93)])


def test_values_swapped_between_rows_fails():
    assert not results_match(EXPECTED, [("Thar", 9.93), ("Kaveri", 38.27)])


def test_missing_column_fails():
    assert not results_match(EXPECTED, [("Thar",), ("Kaveri",)])


def test_row_count_must_match():
    assert not results_match(EXPECTED, EXPECTED[:1])


def test_fraction_vs_percent_fails():
    assert not results_match([(38.27,)], [(0.3827,)])


def test_rows_that_tie_after_rounding_still_line_up():
    # Regression: 2.8998 and 2.9035 both round to 2.90, and a rounded sort key
    # used to pair them with the wrong names.
    expected = [("Coromandel", 2.9035), ("Satpura", 2.6136), ("Kaveri", 2.4507), ("Narmada", 2.8998)]
    actual = [("Kaveri", 2.45), ("Satpura", 2.61), ("Narmada", 2.90), ("Coromandel", 2.90)]
    assert results_match(expected, actual)


def test_intervals_compare_as_seconds():
    assert results_match([(timedelta(days=2),)], [(172800,)])
