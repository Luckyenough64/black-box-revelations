"""Профилирование датафрейма для Black Box Revelations.

Модуль содержит только детерминированный профиль колонок и небольшие эвристики типов.
Он не выбирает методы, не вызывает LLM и не строит исследовательские пайплайны.
"""

from __future__ import annotations

import re
from time import perf_counter
from typing import Any, Mapping

import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

from black_box_revelations_common import _round_float
from black_box_revelations_table_ops import (
    format_compact_value as _format_profile_value,
    hashable_series as _hashable_profile_series,
    hashable_value as _hashable_profile_value,
    has_nested_values as _has_nested_profile_values,
    safe_duplicate_count as _safe_duplicate_count,
    safe_nunique as _safe_nunique,
    safe_value_counts as _safe_value_counts,
)


def _build_profile(
    df: pd.DataFrame,
    column_descriptions: Mapping[str, str] | None = None,
    *, check_duplicates: bool = True,
) -> dict[str, Any]:
    """Строит компактный детерминированный профиль датафрейма."""
    rows = int(len(df))
    column_cards: list[dict[str, Any]] = []
    numeric_columns: list[str] = []
    time_columns: list[str] = []
    categorical_columns: list[str] = []
    binary_columns: list[str] = []
    id_like_columns: list[str] = []
    warnings: list[str] = []
    nested_value_columns: list[str] = []

    timings = []
    for raw_name in df.columns:
        started = perf_counter()
        name = str(raw_name)
        series = df[raw_name]
        missing_count = int(series.isna().sum())
        non_null = series.dropna() if missing_count else series
        # Для однородного текста pandas проверяет весь массив без цикла Python.
        has_nested = (series.dtype == object
                      and pd.api.types.infer_dtype(non_null, skipna=False) not in ("string", "bytes")
                      and _has_nested_profile_values(non_null, sample_size=len(non_null)))
        prepared = perf_counter()
        profile_values = _hashable_profile_series(non_null) if has_nested else non_null
        counts = profile_values.value_counts(sort=False)
        if isinstance(series.dtype, pd.CategoricalDtype):
            counts = counts[counts > 0]
        unique_count = len(counts)
        counted = perf_counter()
        missing_rate = 0.0 if rows == 0 else float(missing_count / rows)
        uniqueness_rate = 0.0 if non_null.empty else float(unique_count / len(non_null))
        description = str((column_descriptions or {}).get(name, ""))
        if has_nested:
            nested_value_columns.append(name)
        is_numeric = bool(is_numeric_dtype(series))
        is_time = bool(is_datetime64_any_dtype(series))
        is_binary = bool(is_bool_dtype(series)) or (
            not non_null.empty and unique_count == 2
        )
        is_id_like = _looks_like_id(name, unique_count, rows)
        is_status_code = bool(is_numeric and 1 < unique_count <= 12 and _looks_like_status_code(name))
        is_service_flag = bool(is_binary and _looks_like_service_flag(name, description))
        is_constant = unique_count <= 1
        is_near_constant = bool(unique_count > 1 and counts.max() / len(non_null) >= 0.995)
        is_unique_identifier = bool(is_id_like and rows > 0 and uniqueness_rate >= 0.98)
        is_repeated_entity = bool(is_id_like and unique_count > 1 and uniqueness_rate < 0.98)

        if not is_time and not is_numeric and _has_time_hint(name) and non_null.size:
            parsed_dates = pd.to_datetime(non_null, errors="coerce")
            is_time = float(parsed_dates.notna().mean()) >= 0.8

        if is_numeric:
            numeric_columns.append(name)
        elif is_time:
            time_columns.append(name)
        else:
            categorical_columns.append(name)
        if is_binary:
            binary_columns.append(name)
        if is_id_like:
            id_like_columns.append(name)

        card: dict[str, Any] = {
            "name": name,
            "description": description,
            "dtype": str(series.dtype),
            "kind": _column_kind(
                is_numeric=is_numeric,
                is_time=is_time,
                is_binary=is_binary,
                is_id_like=is_id_like,
            ),
            "missing_rate": round(missing_rate, 4),
            "unique": unique_count,
            "uniqueness_rate": round(uniqueness_rate, 4),
            "is_constant": is_constant,
            "is_near_constant": is_near_constant,
            "is_unique_identifier": is_unique_identifier,
            "is_repeated_entity": is_repeated_entity,
            "is_status_code": is_status_code,
            "is_service_flag": is_service_flag,
            "has_nested_values": has_nested,
            "measurement_stage": _guess_measurement_stage(name, description),
        }

        if is_numeric and not non_null.empty:
            desc = non_null.astype(float).describe(percentiles=[0.25, 0.5, 0.75])
            card["stats"] = {
                "mean": _round_float(desc.get("mean")),
                "std": _round_float(desc.get("std")),
                "min": _round_float(desc.get("min")),
                "p25": _round_float(desc.get("25%")),
                "median": _round_float(desc.get("50%")),
                "p75": _round_float(desc.get("75%")),
                "max": _round_float(desc.get("max")),
            }
        elif not is_id_like:
            card["top_values"] = [
                {"value": _format_profile_value(value), "count": int(count)}
                for value, count in counts.nlargest(5).items()
            ]
        del counts
        if is_time and not non_null.empty:
            parsed_dates = pd.to_datetime(non_null, errors="coerce")
            placeholder_rate = float(
                parsed_dates.dt.normalize().isin(
                    pd.to_datetime(["1900-01-01", "1970-01-01", "1970-01-02"])
                ).mean()
            )
            card["placeholder_date_rate"] = round(placeholder_rate, 4)

        column_cards.append(card)
        timings.append({"Колонка": name, "Подготовка, с": prepared - started,
                        "Частоты, с": counted - prepared, "Всего, с": perf_counter() - started})

    if rows < 30:
        warnings.append("В данных меньше 30 строк; статистические выводы будут хрупкими.")
    if len(df.columns) > 30:
        warnings.append("Много колонок: отчет специально сжат, полный профиль не выводится.")
    duplicate_count = _safe_duplicate_count(df) if check_duplicates else None
    if not check_duplicates:
        warnings.append("Проверка полных дублей пропущена по ресурсному плану. Проверьте ключи наблюдений отдельно.")
    elif duplicate_count is None:
        warnings.append("Проверка полных дублей пропущена: в данных есть списки, массивы или другие нехэшируемые значения.")
    elif duplicate_count:
        warnings.append("Найдены дублирующиеся строки.")

    if nested_value_columns:
        warnings.append(
            "Найдены колонки со списками/массивами внутри ячеек; для профиля они считаются как категориальные представления: "
            f"{', '.join(nested_value_columns[:5])}."
        )

    if nested_value_columns:
        warnings.append(
            "Для колонок со списками/массивами нужна нормализация перед моделями: has_<code>, count_<field> или primary_<field> вместо сырого списка."
        )

    high_missing = [card["name"] for card in column_cards if float(card["missing_rate"]) >= 0.5]
    if high_missing:
        warnings.append(f"Высокая доля пропусков минимум в одной колонке: {', '.join(high_missing[:5])}.")
    if not categorical_columns:
        warnings.append("В данных не найдено категориальных колонок; сегментные сравнения могут быть ограничены.")
    if len(numeric_columns) < 2:
        warnings.append("Числовых колонок меньше двух; корреляционный анализ и большинство регрессий недоступны.")
    near_constant = [card["name"] for card in column_cards if card["is_near_constant"] and not card["is_constant"]]
    if near_constant:
        warnings.append(f"Найдены почти константные поля: {', '.join(near_constant[:5])}.")
    placeholder_dates = [
        card["name"] for card in column_cards if float(card.get("placeholder_date_rate", 0)) >= 0.01
    ]
    if placeholder_dates:
        warnings.append(
            f"Найдены вероятные даты-заглушки в колонках: {', '.join(placeholder_dates[:5])}."
        )

    status_codes = [card["name"] for card in column_cards if card.get("is_status_code")]
    if status_codes:
        warnings.append(
            f"Найдены числовые статусные коды: {', '.join(status_codes[:5])}. Средние и корреляции по ним интерпретируются только если порядок кодов подтверждён."
        )
    service_flags = [card["name"] for card in column_cards if card.get("is_service_flag")]
    if service_flags:
        warnings.append(
            f"Найдены служебные или производные флаги: {', '.join(service_flags[:5])}. Их нельзя считать независимым воздействием без проверки правил расчёта."
        )

    names = {str(c).lower(): str(c) for c in df.columns}
    for key, name in names.items():
        if key.startswith(("previous", "prev_")) and key.split("_", 1)[-1] != key:
            current = key.split("_", 1)[1]
        elif key.startswith("previous"):
            current = key[8:]
        else:
            continue
        if current in names and time_columns:
            warnings.append(f"Возможен журнал переходов {name} → {names[current]}. Проверьте, записаны ли "
                            "только изменения. Сравните время до восстановления и повторного отключения, "
                            "учитывая незавершённые эпизоды и границы наблюдения.")
    volumes = [n for k, n in names.items() if k.endswith(("_total", "_volume"))]
    events = [n for k, n in names.items() if k.endswith(("_sum", "_cnt", "_count"))]
    if volumes and events:
        warnings.append(f"Проверьте зависимость от объёма: {events[0]} может расти вместе с {volumes[0]} "
                        "просто из-за числа возможностей. Перед расчётом доли проверьте общий период, "
                        "единицу наблюдения и ненулевой знаменатель.")
    return {
        "column_timings": timings,
        "rows": rows,
        "columns": int(len(df.columns)),
        "column_cards": column_cards,
        "numeric_columns": numeric_columns,
        "time_columns": time_columns,
        "categorical_columns": categorical_columns,
        "binary_columns": binary_columns,
        "id_like_columns": id_like_columns,
        "warnings": warnings,
    }


def _guess_measurement_stage(name: str, description: str = "") -> str:
    """Грубо определяет, измерена ли колонка до или после воздействия."""
    text = f"{name} {description}".lower()
    if re.search(r"(created|registered|signup|baseline|before|pre_|assignment|variant|experiment|до эксперимент|до воздейств|исходн)", text):
        return "pre"
    if re.search(r"(closed|resolved|success|result|outcome|churn|reopen|rated|rating|after|post_|после эксперимент|после воздейств)", text):
        return "post"
    return "unknown"


def _is_near_constant(series: pd.Series) -> bool:
    """Определяет почти константную колонку по доле самого частого значения."""
    profile_values = _hashable_profile_series(series)
    if profile_values.empty or _safe_nunique(profile_values, dropna=True) <= 1:
        return False
    top_share = float(_safe_value_counts(profile_values, dropna=True, normalize=True).iloc[0])
    return top_share >= 0.995


def _column_kind(*, is_numeric: bool, is_time: bool, is_binary: bool, is_id_like: bool) -> str:
    """Возвращает основной тип колонки для отчёта."""
    if is_id_like:
        return "id"
    if is_time:
        return "time"
    if is_binary:
        return "binary"
    if is_numeric:
        return "numeric"
    return "categorical"


def _looks_like_id(name: str, unique_count: int, rows: int) -> bool:
    """Эвристически определяет идентификаторы и сущности."""
    text = name.lower()
    if "reason" in text:
        return False
    if re.search(
        r"(guid|uuid|login|email|user_id|userid|identifier|message_comm|developer|employee|session_id|session_guid|session_uuid|ticket_id|sku|seller.*key|sourcekey|source_key|_id$|^id$|^(client|account)_(id|guid|uuid|login|key)$)",
        text,
    ):
        return True
    return False


def _looks_like_status_code(name: str) -> bool:
    """Проверяет, похоже ли числовое поле с малым числом уровней на код статуса."""
    return bool(
        re.search(
            r"(status|state|availability|rating|score|grade|level|bucket|type|код|статус|оценк|уровень)",
            name,
            re.I,
        )
    )


def _looks_like_service_flag(name: str, description: str = "") -> bool:
    """Отделяет служебные и производные флаги от внешнего воздействия."""
    text = f"{name} {description}".lower()
    return bool(
        re.search(
            r"(coverage|quality|data_quality|validity|check|flag|derived|rule|service|technical|system|служеб|качест|провер|покрыт)",
            text,
            re.I,
        )
    )


def _has_time_hint(name: str) -> bool:
    """Проверяет, похоже ли имя колонки на дату или время."""
    return bool(
        re.search(
            r"(date|day|time|week|month|created|updated|дата|день|время)",
            name,
            re.I,
        )
    )
