"""Планирование ресурсов без чтения значений и изменения выборки."""
from __future__ import annotations

import math
from pathlib import Path
from contextvars import ContextVar
from functools import wraps
import threading
import time
import pandas as pd
from black_box_revelations_conformal import AUTO_ROW_LIMIT

CGROUP_ROOT = Path("/sys/fs/cgroup")
_active = ContextVar("bbr_runtime", default=None)


def _counter(path):
    try:
        value = int(path.read_text().strip())
        return value if 0 <= value < 2**60 else None
    except (OSError, ValueError):
        return None


def _container():
    """Выбираем минимальный остаток среди видимых уровней cgroup v1/v2."""
    candidates = []
    try:
        entries = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        entries = []
    for root, limit, usage in (
        (CGROUP_ROOT, "memory.max", "memory.current"),
        (CGROUP_ROOT / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes"),
        (CGROUP_ROOT, "memory.limit_in_bytes", "memory.usage_in_bytes"),
    ):
        paths = {root}
        for line in entries:
            parts = line.split(":", 2)
            if len(parts) != 3 or (parts[1] and "memory" not in parts[1].split(",")):
                continue
            child = root / parts[2].lstrip("/")
            if ".." not in child.parts and child.is_relative_to(root):
                paths.update(p for p in (child, *child.parents) if p.is_relative_to(root))
        for path in paths:
            cap, used = _counter(path / limit), _counter(path / usage)
            if used is not None:
                candidates.append((cap - used if cap is not None else math.inf, cap, used, path / usage))
    if not candidates:
        return {}, None
    free, cap, used, path = min(candidates, key=lambda row: row[0])
    return {"limit_mib": None if cap is None else cap / 2**20, "current_mib": used / 2**20,
            "available_mib": None if cap is None else max(0, free) / 2**20}, path


class _Runtime:
    def __init__(self):
        self.start = time.perf_counter()
        self.stage_start = self.start
        self.stage = "setup"
        self.rows = []
        self.peaks = [None, None]
        self.total = self.peaks.copy()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.path = _container()[1]
        try:
            import psutil
        except ImportError:
            self.rss = lambda: None
        else:
            def rss():
                try:
                    return psutil.Process().memory_info().rss
                except (psutil.Error, OSError):
                    return None
            self.rss = rss
        self.initial = self.sample()

    def sample(self):
        with self.lock:
            values = [self.rss(), _counter(self.path) if self.path else None]
            for i, value in enumerate(values):
                if value is not None:
                    self.peaks[i] = max(self.peaks[i] or 0, value)
                    self.total[i] = max(self.total[i] or 0, value)
            return values

    def watch(self):
        while not self.stop.wait(0.05):
            self.sample()

    def advance(self, stage):
        current = self.sample()
        with self.lock:
            now = time.perf_counter()
            self.rows.append({"stage": self.stage, "seconds": round(now - self.stage_start, 6),
                              "rss_mib": _mib(self.peaks[0]), "cgroup_mib": _mib(self.peaks[1])})
            self.stage, self.stage_start, self.peaks = stage, now, current


def _mib(value):
    return None if value is None else round(value / 2**20, 2)


def runtime_stage(stage):
    runtime = _active.get()
    if runtime:
        runtime.advance(stage)


def runtime_snapshot():
    runtime = _active.get()
    if not runtime:
        return {}
    return {"seconds": round(time.perf_counter() - runtime.start, 6), "stages": list(runtime.rows),
            "rss_start_mib": _mib(runtime.initial[0]), "rss_peak_mib": _mib(runtime.total[0]),
            "cgroup_start_mib": _mib(runtime.initial[1]), "cgroup_peak_mib": _mib(runtime.total[1])}


def monitor_run(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        runtime = _Runtime()
        worker = threading.Thread(target=runtime.watch, daemon=True)
        worker.start()
        token = _active.set(runtime)
        try:
            report = func(*args, **kwargs)
            runtime.advance("return")
            report["resource_plan"]["runtime"] = runtime_snapshot()
            return report
        finally:
            runtime.stop.set()
            worker.join()
            _active.reset(token)
    return wrapper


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
    extra = max(scratch, corr, prediction, 0 if bounded else source * 3)
    estimate = math.ceil((source + extra) / 2**20)
    container, _ = _container()
    free = container.get("available_mib")
    insufficient = free is not None and extra / 2**20 > free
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
            "container": container, "extra_mib": math.ceil(extra / 2**20),
            "container_exceeded": insufficient,
            "over_budget": insufficient or (memory_budget_mb is not None and estimate > memory_budget_mb),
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
