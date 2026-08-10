import pandas as pd

import black_box_revelations as bbr
import black_box_revelations_survival as survival


def test_survival_builders_are_exported_from_survival_module():
    assert bbr._build_survival_pipeline is survival._build_survival_pipeline
    assert bbr._build_cox_pipeline is survival._build_cox_pipeline
    assert bbr._kaplan_meier_rows is survival._kaplan_meier_rows
    assert bbr._greenwood_log_log_interval is survival._greenwood_log_log_interval


def test_survival_module_helpers_work_without_main_runtime_configuration():
    rows = survival._kaplan_meier_rows(
        pd.Series([1.0, 2.0, 3.0, 4.0]),
        pd.Series([1, 0, 1, 1]),
    )

    assert rows
    assert rows[0]["time"] == 1.0
    assert 0 <= rows[-1]["ci_low"] <= rows[-1]["survival"] <= rows[-1]["ci_high"] <= 1
