"""Опциональная проверка прогнозов на заранее разделённых данных."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ConformalConfig:
    task: Literal["regression", "binary", "auto"]
    outcome: str
    features: tuple[str, ...]
    split: str
    entity: str | None = None
    time: str | None = None
    alpha: float = 0.1
    censored: bool = False
    segment: str | None = None


@dataclass(frozen=True)
class ConformalResult:
    status: Literal["blocked", "unavailable", "evaluated"]
    method: str
    target_coverage: float
    train_size: int = 0
    calibration_size: int = 0
    test_size: int = 0
    observed_coverage: float | None = None
    mean_interval_width: float | None = None
    mean_set_size: float | None = None
    empty_set_rate: float | None = None
    median_interval_width: float | None = None
    segments: tuple[dict, ...] = ()
    guarantee_scope: str = "Не применимо"
    blocking_reasons: tuple[str, ...] = ()


AUTO_ROW_LIMIT = 500_000


def discover_prediction(df: pd.DataFrame, *, entity=None, time=None, outcome=None, allow_large=False,
                        descriptions=None):
    """Фиксирует одну постановку до разведки; вне обучения читает только ключи разбиения."""
    def skip(reason):
        return None, None, reason

    names = [name for name in df if isinstance(name, str)]
    if not df.columns.is_unique or len(df) < 150:
        return skip("Автопоиск требует уникальных имён и минимум 150 строк.")
    if len(df) > AUTO_ROW_LIMIT and not allow_large:
        return skip('Свыше 500 000 строк: подтвердите длительный расчёт с повышенным расходом памяти через conformal="auto_full".')
    if any(re.search(r"censor|duration|survival|цензур", n, re.I) for n in names):
        return skip("Проверьте цензурирование длительностей перед явным выбором задачи.")
    ids = [n for n in names if re.search(r"(^id$|_id$|_login$|_guid$|Id$|ID$|^sku$)", n)
           or n.lower() == "sku"]
    dates = [n for n in names if pd.api.types.is_datetime64_any_dtype(df[n])
             or re.search(r"(^|_)(date|day|time|timestamp|month|week|dt|дата)$|created_?at$", n, re.I)]
    if (not entity and len(ids) > 1) or (not time and len(dates) > 1):
        return skip("Уточните единицу наблюдения и время в research_context.")
    entity = entity or next(iter(ids), None)
    time = time or next(iter(dates), None)
    if entity and (entity not in df or df[entity].isna().any()):
        return skip("Для разбиения нужны заполненные идентификаторы объектов.")
    if time and time not in df:
        return skip("Колонка времени не найдена.")
    split = "__bbr_part"
    while split in df:
        split += "_"
    try:
        if time:
            if pd.api.types.is_numeric_dtype(df[time]):
                return skip("Преобразуйте числовой код периода в дату.")
            timestamps = pd.to_datetime(df[time], errors="coerce", utc=True)
            if timestamps.isna().any():
                return skip("Проверьте пропуски и формат дат.")
            codes, keys = pd.factorize(timestamps, sort=True)
            order = np.arange(len(keys))
            strategy = "по времени"
        else:
            if entity:
                codes, keys = pd.factorize(df[entity], sort=False)
                count = len(keys)
            else:
                count = len(df)
                codes = np.arange(count)
            order = np.random.default_rng(42).permutation(count)
            strategy = "по объектам" if entity else "случайно по строкам"
        parts = np.array(["train", "calibration", "test"], dtype=object)
        labels = parts[np.searchsorted([len(order)*3//5, len(order)*4//5], order[codes], side="right")]
        if min(np.sum(labels == p) for p in parts) < 30:
            return skip("В каждой части нужно хотя бы 30 строк.")
        if entity:
            units = df[entity]
            if units.isna().any() or pd.Series(labels).groupby(units.to_numpy()).nunique().gt(1).any():
                return skip("Есть пропуски ID или пересечение объектов между периодами.")
    except (ValueError, TypeError, OverflowError, IndexError):
        return skip("Не удалось безопасно разделить данные по ключам.")

    train = labels == "train"
    targets = ["target", "outcome", "label", "y", "conversion", "revenue", "cost", "price",
               "is_churn", "churn", "att_is_good_rated", "выручка", "стоимость"]
    descriptions = descriptions or {}
    hinted = [n for n in names if re.search(r"целевая (метрика|переменная)|target variable|prediction target",
                                           descriptions.get(n, ""), re.I)]
    if not outcome and len(hinted) > 1:
        return skip("Несколько целей в описаниях. Укажите outcome.")
    candidates = [outcome] if outcome else hinted or [n for t in targets for n in names if n.lower() == t]

    def prior(name):
        desc = descriptions.get(name, "")
        if re.search(r"после|будущ|неизвест|не извест|after|future|post[-_ ]", desc, re.I):
            return False
        return bool(re.fullmatch(r"(?:pre|prior|baseline|lag|previous)_.+|x\d*|feature_?\d+|age|tenure_months|distance|weight|возраст", name, re.I)
                    or re.search(r"извест\w* до (воздействия|события|прогноза)|pre-treatment|known before", desc, re.I))

    def numeric(name):
        if name not in names or name in (entity, time) or getattr(df[name].dtype, "kind", "O") not in "biuf":
            return None
        values = df[name].iloc[train].to_numpy(dtype=float, na_value=np.nan)
        return values if np.isfinite(values).all() and np.ptp(values) > 0 else None

    if not candidates and any(prior(n) for n in names):
        # Однозначный бинарный исход на обучении; не ранжируем цели по качеству прогноза.
        for name in names:
            if prior(name) or name in ids or name in dates or re.search(
                r"flag|quality|variant|treat|experiment|group|split|control|assignment|eligible|служеб", name, re.I
            ):
                continue
            values = numeric(name)
            if values is not None and np.isin(values, [0, 1]).all():
                candidates.append(name)
                if len(candidates) > 1:
                    return skip("Несколько бинарных кандидатов на обучении. Задайте outcome.")
    for target in candidates:
        y = numeric(target)
        if y is None:
            continue
        levels = np.unique(y)
        if len(levels) < 10 and not np.array_equal(levels, [0, 1]):
            continue
        features = []
        for name in sorted(names):
            if name in candidates or name in ids or name in dates or target.lower() in name.lower().split("_"):
                continue
            if not prior(name):
                continue
            if re.search(r"(^|_)(post|future|after|id|label|target|outcome|total|final)(_|$)", name, re.I):
                continue
            x = numeric(name)
            if x is not None and abs(np.corrcoef(x, y)[0, 1]) < 0.995:
                features.append(name)
            if len(features) == 8:
                break
        if features:
            columns = [target, *features, *[n for n in (entity, time) if n]]
            work = df.loc[:, columns].copy(deep=False)
            work[split] = labels
            return work, ConformalConfig("auto", target, tuple(features), split, entity, time), strategy
    return skip("Не найдена однозначная цель с исходными числовыми признаками. Укажите ConformalConfig.")


def evaluate_conformal(df: pd.DataFrame, config: ConformalConfig) -> ConformalResult:
    """Обучает отдельную модель без использования результатов разведочного поиска."""
    c = config
    if c.task not in ("regression", "binary", "auto") or not 0 < c.alpha < 1:
        raise ValueError("Ожидаются auto, regression или binary и 0 < alpha < 1.")
    binary = c.task == "binary"
    method = "SplitConformalClassifier (LAC)" if binary else "SplitConformalRegressor"
    base = dict(method=method, target_coverage=1 - c.alpha)

    def stop(reason: str) -> ConformalResult:
        return ConformalResult("blocked", **base, blocking_reasons=(reason,))

    if c.censored:
        return stop("Обычная калибровка не поддерживает цензурированные исходы.")
    names = [c.outcome, c.split, *c.features]
    names.extend(name for name in (c.entity, c.time) if name is not None)
    if (not c.features or isinstance(c.features, str) or not df.columns.is_unique
            or len(set(names)) != len(names) or not set(names).issubset(df.columns)):
        return stop("Проверьте наличие колонок и разделение ролей признаков, исхода и разбиения.")
    parts = ("train", "calibration", "test")
    try:
        split = df[c.split]
        if not split.isin(parts).all():
            return stop("Допустимы только train, calibration и test без пропусков.")
        train, cal, test = masks = tuple((split == p).to_numpy(dtype=bool) for p in parts)
        n, m, k = (int(mask.sum()) for mask in masks)
        base.update(train_size=n, calibration_size=m, test_size=k)
        if not min(n, m, k) or (m + 1) * Fraction(str(c.alpha)) < 1:
            return stop("Нужны три непустые части и достаточная калибровка для выбранного покрытия.")
        if c.entity is not None:
            units = df[c.entity]
            if units.isna().any() or split.groupby(units, observed=True).nunique().gt(1).any():
                return stop("Не допускаются пропуски и пересечения сущностей между частями.")
        if c.time is not None:
            time = pd.to_datetime(df[c.time], utc=True, errors="coerce")
            if time.isna().any() or not all(
                time[a].max() < time[b].min() for a, b in zip(masks, masks[1:])
            ):
                return stop("Нужен строгий порядок по времени: обучение, калибровка, проверка.")
        for name in (*c.features, c.outcome):
            dtype = df[name].dtype
            if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_complex_dtype(dtype):
                return stop("Нужны числовые признаки и исход.")
        # Выделяем только одну часть за раз, не копируем полную матрицу признаков.
        def features(mask):
            block = np.empty((int(mask.sum()), len(c.features)), dtype=float)
            for j, name in enumerate(c.features):
                block[:, j] = df[name].iloc[mask].to_numpy(dtype=float, na_value=np.nan)
            if not np.isfinite(block).all():
                raise ValueError("Нечисловые или пропущенные признаки.")
            return block

        y = df[c.outcome].to_numpy(dtype=float)
        if not np.isfinite(y).all():
            return stop("Проверьте пропуски и бесконечные значения.")
        if c.task == "auto":
            levels = np.unique(y[train])
            binary = np.array_equal(levels, [0, 1])
            if not binary and len(levels) < 10:
                return stop("Неоднозначный исход: укажите тип задачи явно.")
            if binary:
                base["method"] = "SplitConformalClassifier (LAC)"
        if c.segment is not None and (c.segment not in df or c.segment in (c.outcome, c.split, c.entity)):
            return stop("Укажите отдельную колонку сегмента, не идентификатор или исход.")
        if binary and not np.isin(y, [0, 1]).all():
            return stop("Для классификации нужны метки 0 и 1.")
        if n <= len(c.features) + 1 or np.ptp(y[train]) == 0:
            return stop("Недостаточно обучающих строк или нет вариации исхода.")
        try:
            from pyconformal import SplitConformalClassifier, SplitConformalRegressor
            from sklearn.linear_model import LinearRegression, LogisticRegression
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            return ConformalResult("unavailable", **base, blocking_reasons=(
                "Проверьте установку black-box-revelations[conformal].",))

        # Никакие параметры преобразования не оцениваются на калибровке или тесте.
        scaler = StandardScaler(copy=False)
        model = LogisticRegression(max_iter=1000) if binary else LinearRegression(copy_X=False)
        model.fit(scaler.fit_transform(features(train)), y[train])
        if binary and model.n_iter_.max() >= model.max_iter:
            return stop("Логистическая регрессия не сошлась.")
        predict = model.predict_proba if binary else model.predict
        calibration = predict(scaler.transform(features(cal)))
        predictions = predict(scaler.transform(features(test)))
        if binary:
            cp = SplitConformalClassifier(alpha=c.alpha, score="lac")
            cp.calibrate(proba=calibration, y=y[cal].astype(int))
            sets = cp.predict_set(proba=predictions)
            covered = sets[np.arange(k), y[test].astype(int)]
            sizes = sets.sum(axis=1)
            base.update(mean_set_size=float(sizes.mean()), empty_set_rate=float((sizes == 0).mean()))
        else:
            cp = SplitConformalRegressor(alpha=c.alpha)
            cp.calibrate(y_pred=calibration, y=y[cal])
            low, high = cp.predict_interval(y_pred=predictions).T
            width = high - low
            if not np.isfinite(width).all() or (width < 0).any():
                return stop("Не удалось построить конечные прогнозные интервалы.")
            covered = (low <= y[test]) & (y[test] <= high)
            base.update(mean_interval_width=float(width.mean()), median_interval_width=float(np.median(width)))
        if c.segment is not None:
            groups = df.loc[test, c.segment].reset_index(drop=True)
            if groups.isna().any() or groups.nunique() > 20:
                return stop("Нужны до 20 сегментов без пропусков.")
            rows = []
            for label, idx in groups.groupby(groups, observed=True).indices.items():
                if len(idx) >= 30:
                    rows.append({"Сегмент": str(label), "Строк": len(idx),
                                 "Покрытие": f"{covered[idx].mean():.1%}",
                                 "Среднее число классов" if binary else "Средняя ширина":
                                     round(float((sizes if binary else width)[idx].mean()), 4)})
            base["segments"] = tuple(rows)
    except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError):
        return stop("Проверьте типы данных, разбиение и численную устойчивость модели.")
    scope = ("Только наблюдаемое покрытие на тесте." if c.time is not None or c.entity is not None
             else "Маргинальное покрытие при обменности калибровки и теста, не для каждой строки.")
    return ConformalResult("evaluated", **base, observed_coverage=float(covered.mean()),
                           guarantee_scope=scope)


def prediction_gate(result: ConformalResult) -> dict:
    """Разрешает только описательную публикацию проверки прогноза."""
    allowed = result.status == "evaluated"
    return {"decision": "draft" if allowed else "blocked",
            "publication": "shown_with_caveats" if allowed else "hidden",
            "causal_interpretation_allowed": False,
            "reason": ("Проверка прогноза, не оценка эффекта. Покрытие отдельных сегментов не гарантируется."
                       if allowed else " ".join(result.blocking_reasons))}
