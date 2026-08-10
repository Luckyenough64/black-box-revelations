from __future__ import annotations

import pandas as pd

from data_shape_examples import (
    DATA_SHAPE_EXAMPLES,
    available_data_shape_examples,
    data_shape_example,
    make_example_dataframe,
)


REQUIRED_EXAMPLES = {
    "ab_test",
    "difference_in_differences",
    "survival_km_cox",
    "propensity_matching",
    "instrumental_variables",
    "regression_discontinuity",
    "synthetic_control",
}


def test_required_public_data_shape_examples_exist() -> None:
    names = set(available_data_shape_examples())

    assert REQUIRED_EXAMPLES <= names


def test_each_data_shape_example_has_user_facing_contract() -> None:
    for name, example in DATA_SHAPE_EXAMPLES.items():
        assert example["method_family"], name
        assert example["grain"], name
        assert example["columns"], name
        assert example["what_to_confirm"], name
        assert example["research_context_hint"], name
        assert example["example_rows"], name
        for column in example["columns"]:
            assert {"name", "type", "meaning"} <= set(column), (name, column)


def test_make_example_dataframe_matches_declared_columns() -> None:
    for name, example in DATA_SHAPE_EXAMPLES.items():
        df = make_example_dataframe(name)
        declared = [column["name"] for column in example["columns"]]

        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == declared
        assert len(df) == len(example["example_rows"])


def test_data_shape_example_returns_copy() -> None:
    first = data_shape_example("ab_test")
    first["columns"].append({"name": "mutated", "type": "bad", "meaning": "bad"})
    second = data_shape_example("ab_test")

    assert all(column["name"] != "mutated" for column in second["columns"])


def test_unknown_data_shape_example_fails_with_available_names() -> None:
    try:
        make_example_dataframe("unknown_method")
    except KeyError as error:
        message = str(error)
    else:
        raise AssertionError("Неизвестный шаблон должен завершаться KeyError")

    assert "unknown_method" in message
    assert "ab_test" in message
