"""Тесты общего слоя безопасных табличных операций."""

from __future__ import annotations

import numpy as np
import pandas as pd

from black_box_revelations_table_ops import (
    binary_values_or_none,
    format_compact_value,
    hashable_value,
    is_nested_cell,
    safe_duplicate_count,
    safe_drop_duplicates,
    safe_nunique,
    safe_unique,
    safe_unique_values,
    safe_value_counts,
)


def test_hashable_value_normalizes_nested_cells() -> None:
    value = {
        "array": np.array([2, 1]),
        "list": [3, {"x": 4}],
        "set": {"b", "a"},
    }

    normalized = hashable_value(value)

    assert hash(normalized) is not None
    assert ("array", (2, 1)) in normalized
    assert ("list", (3, (("x", 4),))) in normalized
    assert ("set", ("a", "b")) in normalized


def test_safe_counts_work_with_lists_and_arrays() -> None:
    series = pd.Series([[1, 2], [1, 2], np.array([3]), None], dtype=object)

    assert safe_nunique(series.dropna()) == 2
    assert safe_unique_values(series.dropna()) == [(1, 2), (3,)]

    counts = dict(safe_value_counts(series.dropna()).items())

    assert int(counts[(1, 2)]) == 2
    assert int(counts[(3,)]) == 1


def test_safe_duplicate_count_normalizes_unhashable_cells() -> None:
    frame = pd.DataFrame({"id": [1, 1, 2], "tags": [[1, 2], [1, 2], [1, 2]]})

    assert safe_duplicate_count(frame) == 1


def test_safe_drop_duplicates_works_with_nested_subset() -> None:
    frame = pd.DataFrame({"id": [1, 1, 2], "tags": [[1, 2], [1, 2], [1, 2]]})

    deduped = safe_drop_duplicates(frame, subset=["tags"])

    assert deduped["id"].tolist() == [1]


def test_binary_values_or_none_rejects_nested_treatment_values() -> None:
    assert binary_values_or_none(pd.Series([0, 1, 0, 1])) == [0, 1]
    assert binary_values_or_none(pd.Series([[0], [1], [0]])) is None
    assert binary_values_or_none(pd.Series([np.array([0]), np.array([1])])) is None


def test_nested_cell_aliases_are_explicit() -> None:
    assert is_nested_cell({"a": 1}) is True
    assert is_nested_cell("plain") is False
    assert safe_unique(pd.Series([[1], [1], [2]])) == [(1,), (2,)]


def test_format_compact_value_keeps_report_friendly_representation() -> None:
    assert format_compact_value((1, 2)) == "[1, 2]"
    assert format_compact_value((("a", 1), ("b", 2))) == "{a: 1, b: 2}"
