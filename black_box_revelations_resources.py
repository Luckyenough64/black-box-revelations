"""Планирование ресурсов без чтения значений и изменения выборки."""
from __future__ import annotations

import math
import threading
import time
import pandas as pd
from black_box_revelations_conformal import AUTO_ROW_LIMIT


def plan_resources(df: pd.DataFrame, *, large_data="auto", memory_budget_mb=None,
                   confirmatory=False, full_prediction=None) -> dict:
    """Грубая оценка рабочего набора в МиБ, не верхняя граница RSS."""
    if large_data not in ("auto", "bounded", "full"):
        raise ValueError("large_data: auto, bounded или full.")
    if memory_budget_mb is not None and (
        isinstance(memory_budget_mb, bool) or not isinstance(memory_budget_mb, (int, float))
        or not math.isfinite(memory_budget_mb) or memory_budget_mb <= 0
    ):
        raise ValueError("memory_budget_mb должен быть положительным конечным числом.")
    n, p = df.shape
    mode = ("bounded" if n > 500_000 else "standard") if large_data == "auto" else large_data
    bounded = mode == "bounded"
    source = int(df.memory_usage(index=True, deep=False).sum())
    # Хеширование, маски и копии числовых блоков; объекты Python учтены без содержимого.
    scratch = n * (128 + 8 * min(p, 32))
    corr = min(n, 100_000) * p * 48 + p * p * 32
    if full_prediction is None:
        full_prediction = not confirmatory and 150 <= n <= AUTO_ROW_LIMIT
    prediction = n * 320 if full_prediction else 0
    estimate = math.ceil((source + max(scratch, corr, prediction, 0 if bounded else source * 3)) / 2**20)
    deferred = {}
    if bounded:
        for method in ("Propensity Score Matching", "Doubly Robust Estimator",
                       "Double Machine Learning", "Instrumental Variables", "Regression Discontinuity",
                       "Synthetic Control"):
            deferred[method] = "Ресурсная остановка: требуется отдельный расчёт без автоматического сокращения данных."
    if confirmatory and n > 100_000:
        for method in ("Logistic Regression", "Poisson Regression"):
            deferred[method] = "Подтверждающий расчёт не заменяется оценкой на подвыборке."
    return {"mode": mode, "rows": n, "columns": p, "input_mib": round(source / 2**20, 2),
            "estimated_mib": estimate, "budget_mib": memory_budget_mb,
            "over_budget": memory_budget_mb is not None and estimate > memory_budget_mb,
            "deferred": deferred, "alternative_specs": not bounded, "measurements": [],
            "association_limit": 100_000, "duplicate_check": not bounded}


def measure(plan, method, func, *args):
    """Замеряем RSS всего процесса, а не память, принадлежащую только модели."""
    try:
        import psutil
        process = psutil.Process()
        baseline = process.memory_info().rss
    except (ImportError, OSError):
        baseline = None
    peak = baseline
    done = threading.Event()

    def observe():
        nonlocal peak
        try:
            while True:
                peak = max(peak, process.memory_info().rss)
                if done.is_set():
                    break
                done.wait(0.05)
        except (OSError, psutil.Error):
            return

    if baseline is not None:
        worker = threading.Thread(target=observe, daemon=True)
        worker.start()
    start = time.perf_counter()
    try:
        result = func(*args)
    finally:
        elapsed = time.perf_counter() - start
        done.set()
        if baseline is not None:
            worker.join()
    plan["measurements"].append({
        "method": method, "seconds": round(elapsed, 6),
        "process_peak_mib": None if peak is None else round(peak / 2**20, 2),
        "rss_growth_mib": None if peak is None else round((peak - baseline) / 2**20, 2),
        "status": result.get("status", "computed") if isinstance(result, dict) else
                  ("not_applicable" if result is None else "computed"),
    })
    return result
