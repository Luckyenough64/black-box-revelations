"""Безопасные операции над табличными значениями для Black Box Revelations.

Этот модуль держит в одном месте защиту от не-хэшируемых значений внутри
ячеек: списков, numpy-массивов, словарей и множеств.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd


def hashable_value(value: Any) -> Any:
    """Преобразует значение ячейки в стабильный хэшируемый вид."""
    if isinstance(value, np.ndarray):
        return tuple(hashable_value(item) for item in value.tolist())
    if isinstance(value, (list, tuple)):
        return tuple(hashable_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((hashable_value(item) for item in value), key=str))
    if isinstance(value, Mapping):
        return tuple(
            sorted(
                ((str(key), hashable_value(item)) for key, item in value.items()),
                key=lambda pair: pair[0],
            )
        )
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def is_nested_cell(value: Any) -> bool:
    """Проверяет, является ли значение ячейки вложенным контейнером."""
    return isinstance(value, (np.ndarray, list, tuple, set, frozenset, Mapping))


def hashable_series(series: pd.Series) -> pd.Series:
    """Возвращает серию, пригодную для nunique/value_counts/unique."""
    if series.empty:
        return series
    return series.map(hashable_value)


def format_compact_value(value: Any) -> str:
    """Форматирует нормализованное значение для компактного отчета."""
    if isinstance(value, tuple):
        if value and all(isinstance(item, tuple) and len(item) == 2 for item in value):
            return "{" + ", ".join(f"{key}: {val}" for key, val in value) + "}"
        return "[" + ", ".join(str(item) for item in value) + "]"
    return str(value)


def has_nested_values(series: pd.Series, *, sample_size: int = 1000) -> bool:
    """Проверяет, есть ли в колонке вложенные значения внутри ячеек."""
    for value in series.head(sample_size):
        if is_nested_cell(value):
            return True
    return False


def safe_nunique(series: pd.Series, *, dropna: bool = True) -> int:
    """Считает число уникальных значений, не падая на вложенных ячейках."""
    if has_nested_values(series.dropna() if dropna else series):
        return int(hashable_series(series).nunique(dropna=dropna))
    try:
        return int(series.nunique(dropna=dropna))
    except TypeError:
        return int(hashable_series(series).nunique(dropna=dropna))


def safe_unique_values(series: pd.Series, *, dropna: bool = True) -> list[Any]:
    """Возвращает уникальные значения, нормализуя не-хэшируемые ячейки."""
    clean = series.dropna() if dropna else series
    if has_nested_values(clean):
        return hashable_series(clean).unique().tolist()
    try:
        return clean.unique().tolist()
    except TypeError:
        return hashable_series(clean).unique().tolist()


def safe_unique(series: pd.Series, *, dropna: bool = True) -> list[Any]:
    """Короткий alias для safe_unique_values."""
    return safe_unique_values(series, dropna=dropna)


def safe_value_counts(
    series: pd.Series,
    *,
    dropna: bool = True,
    normalize: bool = False,
) -> pd.Series:
    """Считает частоты значений, не падая на списках и массивах в ячейках."""
    if has_nested_values(series.dropna() if dropna else series):
        return hashable_series(series).value_counts(dropna=dropna, normalize=normalize)
    try:
        return series.value_counts(dropna=dropna, normalize=normalize)
    except TypeError:
        return hashable_series(series).value_counts(dropna=dropna, normalize=normalize)


def safe_duplicate_count(df: pd.DataFrame) -> int | None:
    """Считает полные дубли или честно возвращает None для не-хэшируемых ячеек."""
    try:
        return int(df.duplicated().sum())
    except TypeError:
        normalized = df.apply(lambda column: column.map(hashable_value))
        return int(normalized.duplicated().sum())


def safe_drop_duplicates(
    df: pd.DataFrame,
    *,
    subset: list[str] | None = None,
    keep: str = "first",
) -> pd.DataFrame:
    """Удаляет дубли, не падая на вложенных значениях в ячейках."""
    columns = subset or list(df.columns)
    if not any(has_nested_values(df[name]) for name in columns if name in df.columns):
        return df.drop_duplicates(subset=subset, keep=keep)
    helper = df[columns].apply(lambda column: column.map(hashable_value))
    duplicated = helper.duplicated(keep=keep)
    return df.loc[~duplicated].copy()


def binary_values_or_none(series: pd.Series, *, reject_nested: bool = True) -> list[Any] | None:
    """Возвращает два значения бинарного признака или None для неподходящей колонки."""
    clean = series.dropna()
    if clean.empty or (reject_nested and has_nested_values(clean)):
        return None
    try:
        values = safe_unique_values(clean, dropna=True)
    except TypeError:
        return None
    if len(values) != 2:
        return None
    return sorted(values, key=lambda item: str(item))
