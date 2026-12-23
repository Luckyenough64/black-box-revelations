import numpy as np
import pandas as pd
import pytest

import black_box_revelations as bbr


@pytest.mark.parametrize("seed", [12, 42, 456])
def test_performance_parity(seed):
    from validation_harness import run_performance_validation
    result = run_performance_validation(seed)
    assert all(result.values()), result


@pytest.mark.parametrize("version", [1, 2])
def test_container_budget(tmp_path, monkeypatch, version):
    import black_box_revelations_resources as res
    root = tmp_path if version == 2 else tmp_path / "memory"
    root.mkdir(exist_ok=True)
    limit, current = (("memory.max", "memory.current") if version == 2 else
                      ("memory.limit_in_bytes", "memory.usage_in_bytes"))
    (root / limit).write_text(str(100 * 2**20))
    (root / current).write_text(str(99 * 2**20))
    monkeypatch.setattr(res, "CGROUP_ROOT", tmp_path)
    df = pd.DataFrame({"x": np.arange(20000)})
    assert bbr.plan_resources(df)["container"]["available_mib"] == 1
    with pytest.raises(MemoryError, match="cgroup"):
        bbr.reveal_dataframe(df)
    (root / limit).write_text("max")
    assert not bbr.plan_resources(df)["over_budget"]


def test_full_trace(tmp_path):
    path = tmp_path / "report.html"
    result = bbr.reveal_dataframe(pd.DataFrame({"x": np.arange(100)}), html_path=str(path))
    trace = result["resource_plan"]["runtime"]
    assert {"profile", "associations", "render", "write_html"} <= {r["stage"] for r in trace["stages"]}
    assert trace["seconds"] > 0
    assert "Память процесса" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("seed", [42, 123, 20260615])
def test_scaling_parity(seed):
    from validation_harness import run_scaling_validation
    results = run_scaling_validation(seed)
    assert set(results) == {"OLS", "KM", "Cox", "Propensity"}
    assert all(results.values()), results


def test_resource_measurements():
    df = pd.DataFrame({"x": np.arange(180), "target": np.arange(180) % 17})
    report = bbr.reveal_dataframe(df, large_data="bounded", conformal=None)
    plan = report["resource_plan"]
    assert not set(plan["deferred"]) & {"OLS", "Cox Proportional Hazards", "Kaplan-Meier", "IPTW"}
    assert any(r["method"] == "OLS" and r["seconds"] >= 0 for r in plan["measurements"])
    assert all("process_peak_mib" in r for r in plan["measurements"])


def test_large_plan_controls_execution(monkeypatch):
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"x": rng.normal(size=300), "target": rng.normal(size=300)})
    monkeypatch.setattr(bbr, "_build_psm_pipeline", lambda *args: pytest.fail("Запущен PSM"))
    report = bbr.reveal_dataframe(df, large_data="bounded", conformal=None)
    assert report["resource_plan"]["rows"] == len(df)
    assert "Ресурсы анализа" in report["html"]
    assert '<section class="band report-section"><h2>Ресурсы анализа' in report["html"]
    assert '<details class="compact-details"><summary>Время и память методов' in report["html"]
    row = next(r for r in report["method_safety_matrix"] if r["method"] == "Propensity Score Matching")
    assert row["decision"] == "blocked" and row["resource_blocked"]
    assert list(df) == ["x", "target"]


def test_budget_stops_before_analysis(monkeypatch):
    monkeypatch.setattr(bbr, "_build_profile", lambda *a, **k: pytest.fail("Поздняя остановка"))
    with pytest.raises(MemoryError):
        bbr.reveal_dataframe(pd.DataFrame({"x": np.arange(10000)}), memory_budget_mb=1)


def test_large_policy():
    df = pd.DataFrame({"x": np.zeros(500001, dtype="int8")})
    assert bbr.plan_resources(df)["mode"] == "bounded"
    assert not bbr.plan_resources(df, large_data="full")["deferred"]
    assert bbr.plan_resources(df, confirmatory=True)["deferred"]["Logistic Regression"]
    assert bbr.plan_resources(df, large_data="full", confirmatory=True)["deferred"]["Poisson Regression"]
    with pytest.raises(ValueError):
        bbr.plan_resources(df, large_data="fast")
