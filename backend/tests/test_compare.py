"""The execution-accuracy comparison."""

from datetime import date, datetime, timedelta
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


def test_counts_must_be_exact():
    # Regression: a 0.1% relative tolerance let a count be off by 20.
    assert not results_match([(26130,)], [(26110,)])
    assert not results_match([(133,)], [(134,)])
    assert results_match([(26130,)], [(26130.0,)])


def test_totals_may_be_rounded_but_not_wrong():
    assert results_match([(195666181.77,)], [(195666181.8,)])
    assert results_match([(195666181.77,)], [(195666182,)])
    assert not results_match([(195666181.77,)], [(195476181.77,)])


def test_two_decimals_mean_two_decimals():
    assert results_match([(38.3246,)], [(38.32,)])
    assert not results_match([(38.3246,)], [(38.36,)])
    assert not results_match([(0.04,)], [(0.01,)])
    assert not results_match([(0,)], [(0.04,)])


def test_value_that_rounds_to_a_whole_number():
    assert results_match([(38.0014,)], [(Decimal("38.00"),)])


def test_a_date_equals_the_same_day_at_midnight():
    assert results_match([(date(2026, 1, 1), 5)], [(datetime(2026, 1, 1), 5)])
    assert not results_match([(date(2026, 1, 1), 5)], [(datetime(2026, 1, 1, 9), 5)])


def test_number_only_rows_that_tie_after_rounding_still_line_up():
    assert results_match([(1.04, 5), (1.0, 9)], [(1.0, 5), (1.0, 9)])


def test_label_patterns():
    expected = [("~thar|true", 38.32), ("~other|false", 18.39)]
    assert results_match(expected, [("Other hauliers on Thar lanes", 18.39), ("Thar Transport Services", 38.32)])
    assert results_match(expected, [(True, 38.32), (False, 18.39)])
    assert not results_match(expected, [("Thar", 18.39), ("Others", 38.32)])  # right figures, wrong labels


def test_two_patterns_may_match_one_combined_column():
    expected = [("~Mumbai", "~Panaji", 83)]
    assert results_match(expected, [("Mumbai DC to Panaji", 83)])
    assert results_match(expected, [("Mumbai DC", "Panaji", 83)])
    assert not results_match(expected, [("Mumbai DC", "Nagpur", 83)])


def test_month_pattern_accepts_common_formats():
    for label in ("2026-08", date(2026, 8, 1), "August 2026", "Aug 2026", 8):
        assert results_match([("~^(2026-08|August|Aug\\b|8$)", 1)], [(label, 1)]), label
