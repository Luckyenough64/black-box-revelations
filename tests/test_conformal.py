import sys

import numpy as np
import pandas as pd
import pytest


def noisy_sample():
    df = sample()
    df["y"] += np.random.default_rng(77).normal(size=len(df))
    return df


def test_auto_isolation():
    from black_box_revelations_conformal import discover_prediction
    df = noisy_sample().rename(columns={"x": "pre_score", "y": "outcome"})
    df["pre_copy"] = df.outcome
    df["user_id"] = np.arange(len(df)) // 2
    df["post_value"] = df.outcome
    work, cfg, _ = discover_prediction(df)
    assert cfg.features == ("pre_score",)
    assert work.groupby("user_id")[cfg.split].nunique().max() == 1
    df.loc[work[cfg.split] != "train", "outcome"] = 0
    assert discover_prediction(df)[1] == cfg
    assert cfg.split not in df


def test_auto_time():
    from black_box_revelations_conformal import discover_prediction
    df = noisy_sample().rename(columns={"y": "target"})
    df["day"] = pd.date_range("2020-01-01", periods=len(df))
    work, cfg, _ = discover_prediction(df.iloc[::-1])
    assert work.loc[work[cfg.split] == "train", "day"].max() < work.loc[work[cfg.split] == "calibration", "day"].min()
    df["user_id"] = np.arange(len(df)) % 10
    assert discover_prediction(df)[1] is None


def test_default_search():
    pytest.importorskip("pyconformal")
    pytest.importorskip("sklearn")
    df = noisy_sample().rename(columns={"y": "target"})
    result = reveal_dataframe(df)["predictive_uncertainty"]
    assert result["features"] == ["x"]
    assert result["outcome"] == "target"
    assert "predictive_uncertainty" not in reveal_dataframe(df, conformal=None)


@pytest.mark.parametrize("ids", [[None]*300, [None]+list(range(299)), [1]*300,
                                 [[1]]*300, [0]*298+[1, 2]])
def test_invalid_entities(ids):
    from black_box_revelations_conformal import discover_prediction
    df = noisy_sample().assign(user_id=ids)
    assert discover_prediction(df)[1] is None


def test_missing_auto_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyconformal", None)
    report = reveal_dataframe(noisy_sample())
    assert "predictive_uncertainty" not in report
    assert "conformal" in report["prediction_search"]
    assert 'data-report-tab="prediction"' not in report["html"]


def test_auto_memory_budget():
    from black_box_revelations import plan_resources
    df = pd.DataFrame({"x": np.arange(450000), "target": np.zeros(450000)})
    assert plan_resources(df, memory_budget_mb=100)["over_budget"]
    with pytest.raises(MemoryError):
        reveal_dataframe(df, memory_budget_mb=100)


def test_isolated_prediction_failure(monkeypatch):
    import black_box_revelations as bbr
    def broken(*args):
        raise RuntimeError("PRIVATE_DIAGNOSTIC")
    monkeypatch.setattr(bbr, "evaluate_conformal", broken)
    report = reveal_dataframe(noisy_sample())
    assert "PRIVATE_DIAGNOSTIC" not in str(report)
    assert report["predictive_uncertainty"]["governance"]["publication"] == "hidden"


def test_large_auto_requires_confirmation(monkeypatch):
    import black_box_revelations_conformal as cp

    df = noisy_sample().rename(columns={"y": "target"})
    expected, cfg, _ = cp.discover_prediction(df)
    monkeypatch.setattr(cp, "AUTO_ROW_LIMIT", 200)
    assert "auto_full" in reveal_dataframe(df)["prediction_search"]
    actual, full_cfg, _ = cp.discover_prediction(df, allow_large=True)
    assert cfg == full_cfg
    pd.testing.assert_frame_equal(actual, expected)
    result = reveal_dataframe(df, conformal="auto_full")["predictive_uncertainty"]
    assert result["outcome"] == "target"
    if result["status"] == "evaluated":
        assert sum(result[key] for key in ("train_size", "calibration_size", "test_size")) == len(df)

from black_box_revelations import reveal_dataframe
from black_box_revelations_conformal import ConformalConfig, evaluate_conformal


def sample():
    x = np.random.default_rng(42).normal(size=300)
    return pd.DataFrame({"x": x, "y": 2*x + np.sin(x), "flag": (x > 0).astype(int),
                         "part": np.repeat(["train", "calibration", "test"], 100)})


def test_optional_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyconformal", None)
    cfg = ConformalConfig("regression", "y", ("x",), "part")
    report = reveal_dataframe(sample(), conformal=cfg)
    assert report["predictive_uncertainty"]["status"] == "unavailable"
    assert '<section class="band report-section"><h2>Прогнозная неопределённость' in report["html"]
    assert report["predictive_uncertainty"]["governance"]["publication"] == "hidden"
    assert "observed_coverage" not in report["predictive_uncertainty"]


def test_conformal_report_and_simulation():
    pytest.importorskip("pyconformal")
    pytest.importorskip("sklearn")
    from validation_harness import run_conformal_validation

    df = sample()
    df["region"] = ["a", "b"] * 150
    cfg = ConformalConfig("auto", "y", ("x",), "part", segment="region")
    report = reveal_dataframe(df, conformal=cfg)
    assert len(report["predictive_uncertainty"]["segments"]) == 2
    assert 'data-report-tab="prediction"' in report["html"]
    assert "Сегменты от 30" in report["html"]
    assert all(row["passed"] for row in run_conformal_validation().values())


@pytest.mark.parametrize("problem", ["overlap", "time", "missing", "leak", "small", "censored"])
def test_split_checks(problem):
    df = sample()
    df["unit"] = np.arange(len(df))
    df["date"] = pd.date_range("2020-01-01", periods=len(df))
    if problem == "overlap":
        df.loc[200, "unit"] = 0
    if problem == "time":
        df.loc[299, "date"] = df.loc[0, "date"]
    if problem == "missing":
        df.loc[0, "part"] = None
    if problem == "small":
        df.loc[100:195, "part"] = "train"
    cfg = ConformalConfig("regression", "y", ("y" if problem == "leak" else "x",),
                          "part", entity="unit", time="date", censored=problem == "censored")
    result = evaluate_conformal(df, cfg)
    assert result.status == "blocked"
    assert result.observed_coverage is None


@pytest.mark.parametrize("task,target", [("regression", "y"), ("binary", "flag")])
def test_real_backend(task, target):
    pytest.importorskip("pyconformal")
    pytest.importorskip("sklearn")
    cfg = ConformalConfig(task, target, ("x",), "part")
    result = evaluate_conformal(sample(), cfg)
    assert result.status == "evaluated", result
    assert 0 <= result.observed_coverage <= 1
    assert result.calibration_size == result.test_size == 100
    if task == "binary":
        assert 0 <= result.mean_set_size <= 2
    else:
        assert result.mean_interval_width > 0
