from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import pandas as pd

import black_box_revelations as bbr
from black_box_revelations import reveal_dataframe
from black_box_revelations_contracts import GovernanceContract, MethodSupportContract, ResearchContext
from black_box_revelations_governance import INFERENTIAL_RESULT_FIELDS
from ideal_research_scenarios import ADVERSARIAL_SCENARIOS, SCENARIOS


def _method(report, name):
    return next(method for method in report["methods"] if method["method"] == name)


def _safety(report, name):
    return next(item for item in report["method_safety_matrix"] if item["method"] == name)


def test_function_accepts_dataframe_and_builds_compact_report():
    df = pd.DataFrame(
        {
            "day": pd.date_range("2026-01-01", periods=120, freq="D"),
            "user_id": [f"u{i % 30}" for i in range(120)],
            "new_feature_flag": [0, 1] * 60,
            "sessions": list(range(120)),
            "spend": [value * 1.5 for value in range(120)],
            "region": ["EU", "US", "LATAM"] * 40,
        }
    )

    report = reveal_dataframe(df)

    assert report["summary"]["rows"] == 120
    assert report["build_info"]["library_version"] == bbr.__version__
    assert report["build_info"]["module_path"].endswith("black_box_revelations.py")
    assert "micro_story_v1" in report["build_info"]["feature_flags"]
    assert "day" in report["auto_roles"]["time_candidates"]
    assert report["auto_roles"]["outcome_candidates"][0] == "sessions"
    assert report["auto_roles"]["treatment_candidates"][0] == "new_feature_flag"
    assert report["stats_backend"]["preferred_backend"] == "scipy.stats"
    assert report["role_hypotheses"]["outcome_candidates"][0]["source"]
    assert 0 < report["role_hypotheses"]["outcome_candidates"][0]["confidence"] <= 1
    assert len(report["columns"]) == 6
    assert report["column_understanding"] == report["auto_roles"]
    assert "text" in report
    assert "html" in report
    assert report["method_cards"]
    assert report["method_safety_matrix"]
    assert report["executive_summary"]
    assert report["method_priority"]["start_here"]
    assert report["pre_modeling_checklist"]
    assert report["next_steps"]
    assert report["micro_study"]["code"]
    assert report["micro_study"]["story_title"]
    assert report["micro_study"]["observation"]
    assert report["micro_study"]["hypothesis"]
    assert report["micro_study"]["next_dataframe"]
    assert report["micro_study"]["story_contract"]["raw_rows_used"] is False
    assert report["visual_overview"]["kinds"]
    assert report["research_pipelines"]
    assert report["research_pipelines"][0]["result_table"]
    assert report["research_questions"]
    assert report["research_questions"][0]["source"] == "deterministic_research_question"
    assert report["research_questions"][0]["question_trace"]["what_was_seen"]
    assert report["research_questions"][0]["question_trace"]["what_can_be_checked_now"]
    assert report["research_questions"][0]["question_trace"]["what_data_is_needed_next"]
    assert "Главное" in report["text"]
    assert "Как система поняла данные" in report["text"]
    assert "Как применить методы" in report["text"]
    assert "Рекомендованный план анализа" in report["text"]
    assert "Исследовательская история" in report["text"]
    assert "Первое микро-исследование" in report["text"]
    assert "<!doctype html>" in report["html"]
    assert "Главное" in report["html"]
    assert "Технический паспорт отчёта" in report["html"]
    assert "Сюжетный слой" in report["html"]
    assert "black_box_revelations.py" in report["html"]
    assert "Быстрые графики" in report["html"]
    assert "Исследовательская история" in report["html"]
    assert "Исследовательская история: что проверить первым" in report["html"]
    assert "Автоматически выбранный старт" in report["html"]
    assert "Следующий датафрейм" in report["html"]
    assert "Готовые исследовательские пайплайны" in report["html"]
    assert "pipeline-tab-1" in report["html"]
    assert "safety-grid" in report["html"]
    assert "Исследовательские направления" in report["html"]
    assert "Карта исследовательских вопросов" in report["html"]
    assert "Почему появился этот вопрос" in report["html"]
    assert "Что можно проверить сейчас" in report["html"]
    assert "Какой датафрейм нужен дальше" in report["html"]
    assert "Спецификация:" in report["html"]
    assert "Приоритеты методов" in report["html"]
    assert "Предполагаемые роли колонок" in report["html"]
    assert '<details class="safety-card">' in report["html"]
    assert 'class="safety-group"' in report["html"]
    assert "Надёжность публикации результатов" in report["html"]



def test_reveal_dataframe_handles_sku_like_nested_cells_end_to_end():
    rows = []
    reasons = [[109], [15, 109], [14, 15], None]
    previous_reasons = [None, [15], np.array([15]), None]
    for index in range(96):
        rows.append(
            {
                "Sku": 10_000 + index % 24,
                "SellerSourceKey": 1_000 + index % 12,
                "CreatedAt": pd.Timestamp("2024-01-01") + pd.Timedelta(days=index % 18),
                "Availability": index % 3,
                "PreviousAvailability": (index + 1) % 3,
                "ReasonSourceKey": reasons[index % len(reasons)],
                "PreviousReasonSourceKey": previous_reasons[index % len(previous_reasons)],
                "stockout_duration_days": 1 + index % 10,
                "restored_event": int(index % 4 != 0),
            }
        )
    df = pd.DataFrame(rows)

    report = reveal_dataframe(df)
    cards = {card["name"]: card for card in report["columns"]}

    assert report["summary"]["rows"] == len(df)
    assert "html" in report and "Black Box Revelations" in report["html"]
    assert cards["ReasonSourceKey"]["unique"] == 3
    assert cards["PreviousReasonSourceKey"]["unique"] == 1
    assert cards["Sku"]["kind"] == "id"
    assert cards["SellerSourceKey"]["kind"] == "id"
    assert cards["Availability"]["is_status_code"] is True
    assert any("ReasonSourceKey" in warning for warning in report["summary"]["warnings"])
    assert any("статусные коды" in warning for warning in report["summary"]["warnings"])
    assert any("has_<code>" in step for step in report["next_steps"])
    assert not any(
        set(item["columns"]) == {"Sku", "SellerSourceKey"}
        for item in report["associations"]
    )


def test_reveal_dataframe_rejects_empty_dataframe_with_friendly_error():
    try:
        reveal_dataframe(pd.DataFrame())
    except ValueError as error:
        assert "без колонок" in str(error)
    else:
        raise AssertionError("Пустой датафрейм должен отклоняться до пайплайнов")


def test_reveal_dataframe_rejects_zero_row_dataframe_with_friendly_error():
    try:
        reveal_dataframe(pd.DataFrame({"target_metric": [], "group_flag": []}))
    except ValueError as error:
        assert "без строк" in str(error)
    else:
        raise AssertionError("Датафрейм без строк должен отклоняться до пайплайнов")


def test_reveal_dataframe_rejects_duplicate_columns_before_pandas_ambiguity():
    df = pd.DataFrame([[1, 0], [2, 1]], columns=["target_metric", "target_metric"])

    try:
        reveal_dataframe(df)
    except ValueError as error:
        assert "повторяющиеся имена колонок" in str(error)
        assert "target_metric" in str(error)
    else:
        raise AssertionError("Дубли имён колонок должны отклоняться понятной ошибкой")


def test_reveal_dataframe_rejects_column_names_that_collide_after_string_cast():
    df = pd.DataFrame([[1, 0], [2, 1]], columns=[1, "1"])

    try:
        reveal_dataframe(df)
    except ValueError as error:
        assert "строковые имена колонок" in str(error)
        assert "1" in str(error)
    else:
        raise AssertionError("Нестрочные имена колонок должны отклоняться до приведения типов")


def test_reveal_dataframe_rejects_numeric_column_names_even_without_collision():
    df = pd.DataFrame([[1, 0], [2, 1]], columns=[0, 1])

    try:
        reveal_dataframe(df)
    except ValueError as error:
        assert "строковые имена колонок" in str(error)
        assert "0" in str(error)
    else:
        raise AssertionError("Нестрочные имена колонок должны отклоняться до эвристик")


def test_reveal_dataframe_rejects_multiindex_columns_with_flattening_hint():
    df = pd.DataFrame(
        [[1, 0], [2, 1]],
        columns=pd.MultiIndex.from_tuples([("metric", "target"), ("group", "flag")]),
    )

    try:
        reveal_dataframe(df)
    except ValueError as error:
        assert "MultiIndex-колонки" in str(error)
        assert "плоские имена" in str(error)
    else:
        raise AssertionError("MultiIndex-колонки должны отклоняться с подсказкой")


def test_reveal_dataframe_rejects_nested_treatment_in_user_context_without_crashing():
    df = pd.DataFrame(
        {
            "Sku": [10_000 + index % 8 for index in range(80)],
            "CreatedAt": [pd.Timestamp("2024-01-01") + pd.Timedelta(days=index % 10) for index in range(80)],
            "Availability": [float(index % 3) for index in range(80)],
            "ReasonSourceKey": [
                np.array([109, 15]) if index % 2 == 0 else [15]
                for index in range(80)
            ],
        }
    )

    report = reveal_dataframe(
        df,
        research_context={"outcome": "Availability", "treatment": "ReasonSourceKey"},
    )

    assert report["summary"]["rows"] == len(df)
    assert "Black Box Revelations" in report["html"]
    assert any("ReasonSourceKey" in warning for warning in report["summary"]["warnings"])
    assert "ReasonSourceKey" not in report["auto_roles"]["treatment_candidates"]
    assert any(
        conflict["column"] == "ReasonSourceKey"
        and "nested_values" in conflict["roles"]
        for conflict in report["auto_roles"]["role_conflicts"]
    )


def test_reveal_dataframe_skips_group_comparison_for_text_outcome_without_crashing():
    df = pd.DataFrame(
        {
            "dialog_id": [index for index in range(80)],
            "experiment_group": ["control", "variant"] * 40,
            "bot_outcome_text": [
                "Было событие call_operator" if index % 4 == 0 else "Не было события"
                for index in range(80)
            ],
            "sessions": [1 + index % 5 for index in range(80)],
        }
    )

    report = reveal_dataframe(
        df,
        research_context={"outcome": "bot_outcome_text", "treatment": "experiment_group"},
    )

    assert report["summary"]["rows"] == len(df)
    assert "Black Box Revelations" in report["html"]


def test_service_and_coverage_flags_are_marked_as_derived_risks():
    df = pd.DataFrame(
        {
            "developer_login": [f"dev_{index % 10}" for index in range(120)],
            "month": pd.date_range("2025-01-01", periods=120, freq="D"),
            "share_no_backlog_return": [0.7 + (index % 7) / 100 for index in range(120)],
            "low_speed_coverage_flag": [index % 3 == 0 for index in range(120)],
            "data_quality_flag": [index % 4 == 0 for index in range(120)],
            "tasks_total": [10 + index % 8 for index in range(120)],
        }
    )

    report = reveal_dataframe(df)
    cards = {card["name"]: card for card in report["columns"]}

    assert cards["low_speed_coverage_flag"]["is_service_flag"] is True
    assert cards["data_quality_flag"]["is_service_flag"] is True
    assert any("служебные или производные флаги" in warning for warning in report["summary"]["warnings"])
    assert any("derived flag" in step for step in report["next_steps"])


def test_column_descriptions_improve_role_mapping_for_opaque_names():
    df = pd.DataFrame(
        {
            "c001": [f"u{i % 30}" for i in range(120)],
            "flg_chk": [0, 1] * 60,
            "m777": [10 + i % 9 + 3 * (i % 2) for i in range(120)],
            "x12": [i % 7 for i in range(120)],
        }
    )

    report = reveal_dataframe(
        df,
        column_descriptions={
            "c001": "идентификатор клиента",
            "flg_chk": "назначенная группа воздействия в эксперименте",
            "m777": "целевая метрика выручки после эксперимента",
            "x12": "активность клиента до эксперимента",
        },
    )

    assert report["auto_roles"]["outcome_candidates"][0] == "m777"
    assert report["auto_roles"]["treatment_candidates"][0] == "flg_chk"
    assert report["input_contract"]["column_descriptions"]["flg_chk"].startswith("назначенная группа")
    assert report["role_hypotheses"]["outcome_candidates"][0]["source"][0] == "описание колонки пользователя"


def test_research_context_has_priority_over_heuristics_and_is_audited():
    df = pd.DataFrame(
        {
            "client_key": [f"u{i % 30}" for i in range(120)],
            "flg_chk": [0, 1] * 60,
            "metric_a": [10 + i % 9 for i in range(120)],
            "metric_b": [20 + i % 5 + 4 * (i % 2) for i in range(120)],
            "month_key": pd.date_range("2025-01-01", periods=120, freq="D"),
        }
    )

    report = reveal_dataframe(
        df,
        research_context=ResearchContext(
            outcome="metric_b",
            treatment="flg_chk",
            entity="client_key",
            time="month_key",
            grain="одна строка на клиента в день",
        ),
    )

    assert report["auto_roles"]["outcome_candidates"][0] == "metric_b"
    assert report["auto_roles"]["treatment_candidates"][0] == "flg_chk"
    assert report["auto_roles"]["entity_candidates"][0] == "client_key"
    assert report["grain_hypothesis"]["source"] == "research_context"
    assert report["grain_hypothesis"]["label"] == "одна строка на клиента в день"
    assert report["input_contract"]["research_context"]["status"] == "accepted_with_safety_checks"
    assert "Контекст пользователя" in report["html"]


def test_research_context_accepts_free_text_study_brief_without_treating_it_as_column():
    df = pd.DataFrame(
        {
            "user_id": [f"u{i % 10}" for i in range(80)],
            "experiment_group": ["control", "variant"] * 40,
            "sessions": [1 + i % 7 for i in range(80)],
        }
    )

    report = reveal_dataframe(
        df,
        research_context={
            "study_brief": "Данные про авторизацию пользователей и надежность OTP.",
            "research_goal": "Найти гипотезы про падение конверсии и стоимость каналов.",
            "grain": "одна строка на пользователя в эксперименте",
        },
    )

    context = report["input_contract"]["research_context"]
    assert context["status"] == "accepted_with_safety_checks"
    assert context["study_brief"].startswith("Данные про авторизацию")
    assert context["research_goal"].startswith("Найти гипотезы")
    assert report["grain_hypothesis"]["source"] == "research_context"


def test_research_context_rejects_unknown_columns():
    df = pd.DataFrame({"target_metric": range(40), "feature_flag": [0, 1] * 20})

    try:
        reveal_dataframe(df, research_context={"outcome": "missing_column"})
    except ValueError as error:
        assert "missing_column" in str(error)
    else:
        raise AssertionError("Неизвестная колонка в research_context должна отклоняться")


def test_conflicting_explicit_roles_do_not_bypass_causal_safety():
    df = pd.DataFrame(
        {
            "same_field": [0, 1] * 80,
            "target_metric": [10 + i % 7 for i in range(160)],
            "baseline_score": [i % 11 for i in range(160)],
        }
    )

    report = reveal_dataframe(
        df,
        research_context={"outcome": "same_field", "treatment": "same_field"},
    )

    assert report["auto_roles"]["role_conflicts"]
    assert report["input_contract"]["research_context"]["conflicts"]
    assert _safety(report, "Doubly Robust Estimator")["decision"] == "blocked"


def test_column_description_prevents_post_treatment_field_from_becoming_control():
    df = pd.DataFrame(
        {
            "client_id": [f"u{i % 40}" for i in range(160)],
            "feature_flag": [0, 1] * 80,
            "target_metric": [10 + i % 9 for i in range(160)],
            "x_after": [i % 13 for i in range(160)],
            "x_before": [i % 7 for i in range(160)],
        }
    )

    report = reveal_dataframe(
        df,
        column_descriptions={
            "x_after": "активность клиента после воздействия",
            "x_before": "исходная активность клиента до воздействия",
        },
    )

    assert "x_after" not in report["auto_roles"]["control_candidates"]
    assert "x_before" in report["auto_roles"]["control_candidates"]
    assert report["column_semantics"]["x_after"]["measurement_stage"] == "post"


def test_research_context_can_define_specialized_survival_roles():
    rows = 120
    report = reveal_dataframe(
        pd.DataFrame(
            {
                "c001": [5 + i % 40 for i in range(rows)],
                "c002": [1 if i < 70 else 0 for i in range(rows)],
                "x001": [i % 11 for i in range(rows)],
            }
        ),
        research_context={
            "duration": "c001",
            "event": "c002",
            "controls": ["x001"],
        },
    )

    pipeline_ids = {pipeline["id"] for pipeline in report["research_pipelines"]}
    assert "survival" in pipeline_ids
    assert "cox" in pipeline_ids
    assert report["input_contract"]["research_context"]["applied_roles"]["duration"] == "c001"


def test_explicit_post_treatment_control_is_excluded_and_reported_as_conflict():
    df = pd.DataFrame(
        {
            "user_id": [f"u{i % 40}" for i in range(160)],
            "feature_flag": [0, 1] * 80,
            "target_metric": [10 + i % 9 for i in range(160)],
            "future_activity": [i % 13 for i in range(160)],
            "baseline_activity": [i % 7 for i in range(160)],
        }
    )

    report = reveal_dataframe(
        df,
        column_descriptions={"future_activity": "активность после воздействия"},
        research_context={
            "outcome": "target_metric",
            "treatment": "feature_flag",
            "controls": ["future_activity", "baseline_activity"],
        },
    )

    assert "future_activity" not in report["auto_roles"]["control_candidates"]
    assert "baseline_activity" in report["auto_roles"]["control_candidates"]
    assert any(
        conflict["column"] == "future_activity"
        for conflict in report["input_contract"]["research_context"]["conflicts"]
    )
    assert _safety(report, "Doubly Robust Estimator")["decision"] == "blocked"


def test_associations_are_limited_and_marked_as_non_causal():
    df = pd.DataFrame(
        {
            "spend": list(range(100)),
            "revenue": [value * 2 for value in range(100)],
            "noise": [1, 0] * 50,
        }
    )

    report = reveal_dataframe(df)

    assert report["associations"]
    assert report["associations"][0]["columns"] == ["spend", "revenue"]
    assert report["associations"][0]["p_value_adjusted_holm"] <= 0.05
    assert "не причинный эффект" in report["associations"][0]["risk_note"]


def test_html_report_can_be_saved_to_file():
    df = pd.DataFrame(
        {
            "month": pd.date_range("2026-01-01", periods=20, freq="ME"),
            "developer_id": [f"dev_{i % 4}" for i in range(20)],
            "low_task_count_flag": [0, 1] * 10,
            "tasks_total": list(range(20)),
            "md_sum": [value * 2 for value in range(20)],
        }
    )

    with TemporaryDirectory() as tmp_dir:
        html_path = Path(tmp_dir) / "black_box_revelations_report.html"
        report = reveal_dataframe(df, html_path=str(html_path))

        saved_html = html_path.read_text(encoding="utf-8")

    assert saved_html == report["html"]
    assert "Black Box Revelations" in saved_html
    assert "Как применить методы" in saved_html
    assert "Что проверить перед моделированием" in saved_html
    assert "Быстрые графики" in saved_html
    assert "Готовые исследовательские пайплайны" in saved_html


def test_propensity_methods_are_possible_when_binary_treatment_and_controls_exist():
    df = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(120)],
            "experiment_group": [0, 1] * 60,
            "conversion": [0, 1, 1, 0] * 30,
            "age": list(range(20, 140)),
            "spend": list(range(120)),
        }
    )

    report = reveal_dataframe(df)

    assert _method(report, "Propensity Score Matching")["status"] == "possible"
    assert _method(report, "A/B Test")["status"] == "possible"
    assert _safety(report, "A/B Test")["decision"] == "draft"
    assert _safety(report, "Propensity Score Matching")["decision"] == "draft"
    assert _safety(report, "Instrumental Variables")["decision"] == "blocked"


def test_method_safety_matrix_blocks_high_risk_methods_without_design_columns():
    df = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(60)],
            "target_metric": [i % 9 for i in range(60)],
            "activity": [i % 7 for i in range(60)],
            "spend": [i * 1.2 for i in range(60)],
        }
    )

    report = reveal_dataframe(df)

    assert _safety(report, "Instrumental Variables")["decision"] == "blocked"
    assert _safety(report, "Regression Discontinuity")["decision"] == "blocked"
    assert _safety(report, "Double Machine Learning")["decision"] == "blocked"
    assert _safety(report, "OLS")["do_not_interpret_as"]


def test_method_safety_matrix_blocks_explicit_but_weak_iv_candidate():
    df = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(160)],
            "assignment_lottery": [0, 1] * 80,
            "feature_flag": [0, 1, 1, 0] * 40,
            "target_metric": [10 + i % 13 for i in range(160)],
            "age": [20 + i % 30 for i in range(160)],
        }
    )

    report = reveal_dataframe(df)
    iv = _safety(report, "Instrumental Variables")

    assert iv["decision"] == "blocked"
    assert "assignment_lottery" in iv["required_columns"]
    assert iv["do_not_interpret_as"]


def test_research_pipelines_include_real_ols_and_group_comparison_results():
    df = pd.DataFrame(
        {
            "day": pd.date_range("2026-01-01", periods=80, freq="D"),
            "user_id": [f"u{i % 20}" for i in range(80)],
            "feature_flag": [0, 1] * 40,
            "target_metric": [(value % 11) * 3 + (value % 2) * 5 + value // 20 for value in range(80)],
            "activity": [(value * 7) % 19 for value in range(80)],
            "cost": [(value * 5) % 23 for value in range(80)],
        }
    )

    report = reveal_dataframe(df)
    pipelines = {pipeline["id"]: pipeline for pipeline in report["research_pipelines"]}

    assert "ols" in pipelines
    assert "group-comparison" in pipelines
    assert pipelines["ols"]["result_table"]
    assert pipelines["group-comparison"]["metrics"]["difference"] is not None
    assert pipelines["group-comparison"]["metrics"]["ci_low"] is not None
    assert pipelines["group-comparison"]["metrics"]["ci_high"] is not None
    assert pipelines["group-comparison"]["metrics"]["standardized_effect"] is not None
    assert "model.summary2" in pipelines["ols"]["code"]
    assert pipelines["ols"]["calculation_status"] == "ready"
    assert pipelines["ols"]["status"] == _safety(report, "OLS")["decision"]
    assert pipelines["group-comparison"]["uncertainty"]["available"] is True


def test_research_navigator_stops_formula_like_ols():
    df = pd.DataFrame(
        {
            "developer_id": [f"dev_{i % 10}" for i in range(80)],
            "low_task_count_flag": [0, 1] * 40,
            "tasks_task_cnt": [i % 7 for i in range(80)],
            "tasks_bug_cnt": [i % 3 for i in range(80)],
            "tasks_story_cnt": [i % 5 for i in range(80)],
        }
    )
    df["tasks_total"] = df["tasks_task_cnt"] + df["tasks_bug_cnt"] + df["tasks_story_cnt"]

    report = reveal_dataframe(df)
    pipelines = {pipeline["id"]: pipeline for pipeline in report["research_pipelines"]}

    assert "ols-stopped" in pipelines
    assert pipelines["ols-stopped"]["status"] == "stopped"
    assert "остановлено навигатором" in report["html"]


def test_llm_markup_is_none_without_token_and_gateway():
    df = pd.DataFrame({"duration_days": [1, 2, 3], "churn_event": [1, 0, 1]})

    report = reveal_dataframe(df)

    assert report["llm_markup"] is None
    assert report["llm_status"]["enabled"] is False
    assert "LLM-статус: не настроена" in report["text"]


def test_reveal_dataframe_progress_callback_reports_major_stages():
    events = []
    df = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(80)],
            "group_flag": [0, 1] * 40,
            "target_metric": [float(i % 7) for i in range(80)],
        }
    )

    report = reveal_dataframe(df, progress=events.append)

    stages = [event["stage"] for event in events]
    assert report["summary"]["rows"] == 80
    assert stages[0] == "start"
    assert "profile" in stages
    assert "pipelines" in stages
    assert "governance" in stages
    assert stages[-1] == "done"
    assert all("api" not in json.dumps(event, ensure_ascii=False).lower() for event in events)


def test_reveal_dataframe_progress_true_prints_notebook_friendly_status(capsys):
    df = pd.DataFrame({"target_metric": [1.0, 2.0, 3.0], "group_flag": [0, 1, 0]})

    reveal_dataframe(df, progress=True)

    captured = capsys.readouterr()
    assert "[BBR] start:" in captured.out
    assert "[BBR] done:" in captured.out


def test_reveal_dataframe_accepts_explicit_llm_provider():
    from black_box_revelations_llm import StaticLLMProvider

    provider = StaticLLMProvider(
        {
            "research_questions": [
                {
                    "question": "Связана ли группа с целевой метрикой?",
                    "method": "OLS",
                    "evidence_seen": "LLM увидела target_metric, group_flag и агрегированный профиль без сырых строк.",
                    "outcome": "target_metric",
                    "treatment": "group_flag",
                    "needed_columns": ["target_metric", "group_flag"],
                }
            ],
            "insights": [
                {
                    "title": "Проверить группу",
                    "body": "LLM предложила исследовательский вопрос по агрегированному профилю.",
                    "caution": "Это не причинный вывод.",
                }
            ],
            "method_cards": [],
            "recommended_next_steps": ["Проверить баланс групп."],
        }
    )
    df = pd.DataFrame(
        {
            "target_metric": [1.0, 2.0, 1.5, 2.5, 1.2, 2.2],
            "group_flag": [0, 1, 0, 1, 0, 1],
        }
    )

    report = reveal_dataframe(df, llm_provider=provider)

    assert report["llm_markup"]["provider"] == "static"
    assert report["llm_status"]["preflight_ok"] is True
    assert report["llm_status"]["used_for_markup"] is True
    assert "LLM: preflight ok, разметка получена" in report["html"]
    assert report["research_questions"][0]["outcome"] == "target_metric"
    assert report["research_questions"][0]["llm_trace"]["what_llm_saw"].startswith("LLM увидела")
    assert report["research_questions"][0]["safety_trace"]["allowed_to_say"]
    assert report["research_questions"][0]["question_trace"]["candidate_methods"] == ["OLS"]
    assert "Почему появился этот вопрос" in report["html"]
    assert "Что можно проверить сейчас" in report["html"]
    assert "Какой датафрейм нужен дальше" in report["html"]
    assert "Что разрешила матрица" in report["html"]
    assert "технический слой" in report["html"]
    assert provider.calls[0]["schema_name"] == "dataframe_markup"
    assert "сырые строки" in provider.calls[0]["prompt"]
    assert "evidence_seen" in provider.calls[0]["prompt"]


def test_reveal_dataframe_stops_llm_markup_when_preflight_fails():
    class BrokenProvider:
        provider_name = "broken"
        model = "broken-model"

        def __init__(self):
            self.generate_calls = 0

        def preflight(self):
            return {"ok": False, "status": "auth_error", "message": "401 unauthorized"}

        def generate_json(self, prompt, *, schema_name):
            self.generate_calls += 1
            return {"research_questions": [{"question": "не должно быть вызвано"}]}

    provider = BrokenProvider()
    df = pd.DataFrame({"target_metric": [1, 2, 3, 4], "group_flag": [0, 1, 0, 1]})

    report = reveal_dataframe(df, llm_provider=provider)

    assert provider.generate_calls == 0
    assert report["llm_status"]["enabled"] is True
    assert report["llm_status"]["preflight_ok"] is False
    assert report["llm_status"]["preflight_status"] == "auth_error"
    assert report["llm_status"]["used_for_markup"] is False
    assert report["llm_markup"]["error"] == "401 unauthorized"
    assert "preflight failed" in report["html"]


def test_llm_preflight_returned_message_is_redacted():
    secret = "sk-" + "sensitive-preflight-token"

    class ProviderWithUnsafePreflightMessage:
        provider_name = "custom"
        model = "test-model"

        def preflight(self):
            return {"ok": False, "status": "error", "message": f"api_key={secret}"}

        def generate_json(self, prompt, *, schema_name):
            raise AssertionError("Основной вызов не должен выполняться после неуспешного preflight.")

    report = reveal_dataframe(
        pd.DataFrame({"outcome": [0, 1, 0, 1], "group": [0, 0, 1, 1]}),
        llm_provider=ProviderWithUnsafePreflightMessage(),
    )

    assert secret not in str(report["llm_status"])
    assert "[redacted]" in report["llm_status"]["message"]


def test_deterministic_question_trace_distinguishes_available_llm_from_llm_source():
    from black_box_revelations_llm import StaticLLMProvider

    provider = StaticLLMProvider({"column_markup": [{"name": "target_metric", "role": "outcome"}]})
    df = pd.DataFrame(
        {
            "target_metric": [1.0, 2.0, 1.5, 2.5, 1.2, 2.2],
            "group_flag": [0, 1, 0, 1, 0, 1],
        }
    )

    report = reveal_dataframe(df, llm_provider=provider)
    deterministic_questions = [
        question
        for question in report["research_questions"]
        if str(question.get("source", "")).startswith("deterministic")
    ]

    assert report["llm_status"]["used_for_markup"] is True
    assert deterministic_questions
    assert "LLM-разметка была получена" in deterministic_questions[0]["question_trace"]["what_was_seen"]
    assert "LLM не использовалась" not in deterministic_questions[0]["question_trace"]["what_was_seen"]


def test_reveal_dataframe_rejects_mixed_llm_provider_and_legacy_credentials():
    from black_box_revelations_llm import StaticLLMProvider

    df = pd.DataFrame({"target_metric": [1, 2, 3]})

    try:
        reveal_dataframe(
            df,
            api_token="secret",
            llm_gateway="https://example.test/v1",
            llm_provider=StaticLLMProvider({}),
        )
    except ValueError as error:
        assert "llm_provider" in str(error)
    else:
        raise AssertionError("Нельзя одновременно передавать llm_provider и legacy LLM-параметры")


def test_reveal_dataframe_requires_explicit_model_for_legacy_llm_credentials():
    df = pd.DataFrame({"target_metric": [1, 2, 3]})

    try:
        reveal_dataframe(
            df,
            api_token="secret",
            llm_gateway="https://example.test/v1",
        )
    except ValueError as error:
        assert "model" in str(error)
    else:
        raise AssertionError("Legacy LLM-вызов должен требовать явное название модели")


def test_llm_research_questions_are_sanitized_to_known_columns():
    from black_box_revelations import _sanitize_llm_research_questions

    profile = {
        "column_cards": [
            {"name": "success"},
            {"name": "channel"},
            {"name": "created_at"},
            {"name": "user_id"},
        ]
    }
    markup = {
        "research_questions": [
            {
                "question": "Какой канал входа дает больше успешных авторизаций?",
                "business_value": "Поможет выбрать дешевый и надежный канал",
                "evidence_seen": "Есть outcome success, группировка channel и временная колонка created_at.",
                "method": "Logistic Regression",
                "outcome": "success",
                "treatment": "channel",
                "time": "created_at",
                "entity": "user_id",
                "needed_columns": ["success", "channel", "unknown_column"],
                "missing_data_needed": [],
            },
            {
                "question": "Можно ли оценить эффект релиза?",
                "method": "Difference in Differences",
                "outcome": "made_up_outcome",
                "missing_data_needed": ["дата релиза"],
            },
        ]
    }

    questions = _sanitize_llm_research_questions(markup, profile)

    assert questions[0]["outcome"] == "success"
    assert questions[0]["treatment"] == "channel"
    assert questions[0]["needed_columns"] == ["success", "channel"]
    assert questions[0]["status"] == "draft"
    assert questions[0]["llm_trace"]["what_llm_saw"].startswith("Есть outcome")
    assert "сырых строк" in questions[0]["llm_trace"]["privacy_boundary"]
    assert questions[1]["outcome"] is None
    assert questions[1]["status"] == "needs_data"


def test_research_question_audit_adds_data_needed_trace():
    from black_box_revelations import _audit_research_questions

    questions = [
        {
            "id": "rq-1",
            "question": "Можно ли оценить эффект релиза?",
            "method": "Difference in Differences",
            "outcome": "conversion",
            "treatment": "feature_flag",
            "status": "draft",
            "needed_columns": ["conversion", "feature_flag"],
            "missing_data_needed": [],
            "llm_trace": {
                "what_llm_saw": "Есть метрика conversion и флаг feature_flag.",
                "privacy_boundary": "Сырые строки не использовались.",
            },
        }
    ]
    matrix = [
        {
            "method": "Difference in Differences",
            "decision": "blocked",
            "why": "Нужна панель, группа сравнения и момент воздействия.",
            "data_needed": {
                "minimum_structure": ["строка = entity x time", "есть pre-period и post-period"],
                "example_columns": ["entity_id", "period", "treated", "post", "conversion"],
                "current_columns_found": ["conversion", "feature_flag"],
                "next_dataframe_steps": ["добавить entity", "добавить дату события"],
            },
        }
    ]

    audited = _audit_research_questions(questions, matrix)
    trace = audited[0]["question_trace"]

    assert audited[0]["status"] == "blocked"
    assert trace["safety_decision"]["decision"] == "blocked"
    assert trace["what_can_be_checked_now"].startswith("Difference in Differences пока не запускать")
    assert trace["what_data_is_needed_next"] == ["добавить entity", "добавить дату события"]
    assert trace["data_shape_hint"]["example_columns"] == ["entity_id", "period", "treated", "post", "conversion"]


def test_llm_research_question_trace_redacts_sensitive_text():
    from black_box_revelations import _sanitize_llm_research_questions

    profile = {"column_cards": [{"name": "success"}, {"name": "channel"}]}
    questions = _sanitize_llm_research_questions(
        {
            "research_questions": [
                {
                    "question": "Проверить канал для client@example.com",
                    "method": "Logistic Regression",
                    "evidence_seen": (
                        "api_token='FAKE_TEST_TOKEN_SHOULD_BE_REDACTED_1234567890' "
                        "и email client@example.com"
                    ),
                    "outcome": "success",
                    "treatment": "channel",
                }
            ]
        },
        profile,
    )

    serialized = json.dumps(questions, ensure_ascii=False)
    assert "FAKE_TEST_TOKEN_SHOULD_BE_REDACTED_1234567890" not in serialized
    assert "client@example.com" not in serialized
    assert "[REDACTED_SECRET]" in serialized


def test_llm_research_questions_can_add_ranked_specifications():
    from black_box_revelations import (
        _build_research_specifications,
        _infer_roles,
        _merge_llm_research_specifications,
        _sanitize_llm_research_questions,
    )

    df = pd.DataFrame(
        {
            "success": [1, 0, 1, 1, 0, 1],
            "channel": ["sms", "sms", "push", "push", "call", "call"],
            "created_at": pd.date_range("2026-01-01", periods=6),
        }
    )
    profile = bbr._build_profile(df)
    roles = _infer_roles(profile)
    questions = _sanitize_llm_research_questions(
        {
            "research_questions": [
                {
                    "question": "Как канал входа связан с успешной авторизацией?",
                    "method": "Logistic Regression",
                    "outcome": "success",
                    "treatment": "channel",
                    "time": "created_at",
                    "business_value": "Найти надежный канал входа",
                }
            ]
        },
        profile,
    )

    specifications = _merge_llm_research_specifications(
        _build_research_specifications(profile, roles),
        questions,
        profile,
        roles,
    )

    llm_spec = next(
        item
        for item in specifications
        if item.get("outcome") == "success" and item.get("treatment") == "channel"
    )
    assert llm_spec["source"] in {"llm_research_question", "heuristic_and_llm_research_question"}
    assert llm_spec["selected_for_calculation"] in {True, False}


def test_extracts_json_from_markdown_fence():
    from black_box_revelations import _extract_json

    raw = '```json\n{"insights": [], "method_cards": []}\n```'

    assert _extract_json(raw) == '{"insights": [], "method_cards": []}'


def test_did_and_twfe_see_panel_structure():
    df = pd.DataFrame(
        {
            "day": pd.date_range("2026-01-01", periods=120, freq="D"),
            "user_id": [f"u{i % 20}" for i in range(120)],
            "treatment": [0] * 60 + [1] * 60,
            "target_metric": list(range(120)),
        }
    )

    report = reveal_dataframe(df)

    assert _method(report, "Difference in Differences")["status"] == "blocked"
    assert _method(report, "TWFE")["status"] == "blocked"


def test_research_pipeline_prefers_did_when_panel_pre_post_is_available():
    rows = []
    for unit in range(20):
        is_treated_unit = unit < 10
        for period in range(6):
            is_post = period >= 3
            rows.append(
                {
                    "unit_id": f"u{unit}",
                    "day": pd.Timestamp("2026-01-01") + pd.Timedelta(days=period),
                    "treatment": int(is_treated_unit and is_post),
                    "target_metric": 10 + period + unit * 0.1 + (5 if is_treated_unit and is_post else 0),
                    "baseline_score": unit + period * 0.2,
                }
            )
    df = pd.DataFrame(rows)

    report = reveal_dataframe(df)
    pipelines = {pipeline["id"]: pipeline for pipeline in report["research_pipelines"]}

    assert report["research_pipelines"][0]["id"] == "did"
    assert pipelines["did"]["calculation_status"] == "ready"
    assert pipelines["did"]["status"] == _safety(report, "Difference in Differences")["decision"]
    assert pipelines["did"]["metrics"]["did_estimate"] > 0


def test_research_pipeline_detects_survival_case():
    df = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(80)],
            "duration_days": [5 + i % 20 for i in range(80)],
            "churn_event": [1 if i % 3 == 0 else 0 for i in range(80)],
            "age": [20 + i % 35 for i in range(80)],
            "monthly_spend": [100 + i % 11 for i in range(80)],
        }
    )

    report = reveal_dataframe(df)
    pipelines = {pipeline["id"]: pipeline for pipeline in report["research_pipelines"]}

    assert "survival" in pipelines
    assert pipelines["survival"]["metrics"]["events"] >= 10
    assert pipelines["survival"]["result_table"]
    assert pipelines["survival"]["claim_type"] == "descriptive"
    assert "Гринвуда" in pipelines["survival"]["uncertainty"]["method"]
    for row in pipelines["survival"]["result_table"]:
        assert 0 <= row["ci_low"] <= row["survival"] <= row["ci_high"] <= 1


def test_research_pipeline_checks_propensity_balance():
    df = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(120)],
            "feature_flag": [0, 1] * 60,
            "target_metric": [10 + (i % 7) + (i % 2) * 2 for i in range(120)],
            "age": [25 + i % 30 for i in range(120)],
            "tenure_months": [3 + i % 18 for i in range(120)],
            "previous_activity": [50 + i % 13 for i in range(120)],
        }
    )

    report = reveal_dataframe(df)
    pipelines = {pipeline["id"]: pipeline for pipeline in report["research_pipelines"]}

    assert "propensity" in pipelines
    assert pipelines["propensity"]["metrics"]["treated"] == 60
    assert pipelines["propensity"]["metrics"]["control"] == 60
    assert pipelines["propensity"]["result_table"]


def test_constant_column_is_not_selected_as_outcome_or_control():
    df = pd.DataFrame(
        {
            "message_id": [f"m{i}" for i in range(120)],
            "cnt_sent": [1] * 120,
            "cnt_success": [0, 1] * 60,
            "platform": ["ios", "android"] * 60,
        }
    )

    report = reveal_dataframe(df)

    assert "cnt_sent" not in report["auto_roles"]["outcome_candidates"]
    assert "cnt_sent" not in report["auto_roles"]["control_candidates"]
    assert report["column_semantics"]["cnt_sent"]["is_constant"] is True
    assert _safety(report, "OLS")["decision"] == "blocked"


def test_binary_outcome_is_not_automatically_treatment():
    df = pd.DataFrame(
        {
            "ticket_id": [f"t{i}" for i in range(120)],
            "is_churn_flag": [0, 1] * 60,
            "cnt_actions": [i % 7 for i in range(120)],
            "quality": [i % 3 for i in range(120)],
        }
    )

    report = reveal_dataframe(df)

    assert "is_churn_flag" in report["auto_roles"]["outcome_candidates"]
    assert "is_churn_flag" not in report["auto_roles"]["treatment_candidates"]


def test_unique_identifier_does_not_create_panel_structure():
    df = pd.DataFrame(
        {
            "ticket_id": [f"t{i}" for i in range(120)],
            "ticket_closed_date": pd.date_range("2026-01-01", periods=120, freq="h"),
            "feature_flag": [0, 1] * 60,
            "target_metric": [i % 11 for i in range(120)],
        }
    )

    report = reveal_dataframe(df)

    assert report["auto_roles"]["panel_entity_candidates"] == []
    assert _safety(report, "Difference in Differences")["decision"] == "blocked"
    assert _safety(report, "TWFE")["decision"] == "blocked"


def test_stopped_ols_is_removed_from_priorities_and_micro_study():
    df = pd.DataFrame(
        {
            "developer_id": [f"dev_{i % 10}" for i in range(100)],
            "tasks_task_cnt": [i % 7 for i in range(100)],
            "tasks_bug_cnt": [i % 3 for i in range(100)],
            "tasks_story_cnt": [i % 5 for i in range(100)],
        }
    )
    df["tasks_total"] = df["tasks_task_cnt"] + df["tasks_bug_cnt"] + df["tasks_story_cnt"]

    report = reveal_dataframe(df)
    priority_methods = {
        item["method"]
        for group in report["method_priority"].values()
        for item in group
        if item["tier"] != "пока рано"
    }

    assert _safety(report, "OLS")["decision"] == "blocked"
    assert "OLS" not in priority_methods
    assert report["micro_study"]["method"] != "OLS"


def test_micro_study_does_not_model_count_outcome_with_its_components():
    df = pd.DataFrame(
        {
            "developer_id": [f"dev_{i % 20}" for i in range(240)],
            "tasks_task_cnt": [i % 7 for i in range(240)],
            "tasks_bug_cnt": [i % 3 for i in range(240)],
            "tasks_story_cnt": [i % 5 for i in range(240)],
        }
    )
    df["tasks_total"] = df["tasks_task_cnt"] + df["tasks_bug_cnt"] + df["tasks_story_cnt"]

    report = reveal_dataframe(df)

    assert report["micro_study"]["method"] != "Poisson Regression"
    assert "tasks_task_cnt" not in report["micro_study"]["code"]


def test_binary_outcome_routes_to_logistic_regression():
    df = pd.DataFrame(
        {
            "message_id": [f"m{i}" for i in range(240)],
            "cnt_success": [int((i * 7) % 11 > 3) for i in range(240)],
            "otp_type": ["sms", "push", "email", "sms"] * 60,
            "platform": ["ios", "android"] * 120,
            "attempt_number": [1 + i % 17 for i in range(240)],
        }
    )

    report = reveal_dataframe(df)
    pipelines = {pipeline["id"]: pipeline for pipeline in report["research_pipelines"]}

    assert report["outcome_model"]["family"] == "binary"
    assert report["research_tracks"]
    assert _safety(report, "OLS")["decision"] == "blocked"
    assert _safety(report, "Logistic Regression")["decision"] == "draft"
    assert "logistic" in pipelines
    assert pipelines["logistic"]["result_table"]
    assert pipelines["logistic"]["claim_type"] == "predictive"
    assert pipelines["logistic"]["uncertainty"]["available"] is True
    assert "odds_ratio_ci_low" in pipelines["logistic"]["result_table"][0]
    assert pipelines["logistic"]["do_not_claim"]
    assert report["micro_study"]["method"] == "Logistic Regression"


def test_unstable_logistic_pipeline_is_stopped_and_intervals_are_not_interpretable():
    df = pd.DataFrame(
        {
            "message_id": [f"m{i}" for i in range(300)],
            "cnt_success": [0] * 30 + [1] * 270,
            "perfect_segment": ["failure"] * 30 + ["success"] * 270,
            "platform": ["ios", "android", "web"] * 100,
        }
    )

    report = reveal_dataframe(df)
    pipelines = {pipeline["id"]: pipeline for pipeline in report["research_pipelines"]}

    assert pipelines["logistic"]["status"] == "stopped"
    assert pipelines["logistic"]["uncertainty"]["available"] is False
    assert pipelines["logistic"]["specification"]["preflight_passed"] is False
    assert pipelines["logistic"]["specification"]["blocking_reasons"]


def test_time_column_without_intervention_does_not_unlock_causal_time_series():
    df = pd.DataFrame(
        {
            "day": pd.date_range("2026-01-01", periods=120, freq="D"),
            "target_metric": [i % 17 for i in range(120)],
            "activity": [i % 11 for i in range(120)],
        }
    )

    report = reveal_dataframe(df)

    assert _safety(report, "Causal Impact")["decision"] == "blocked"
    assert _safety(report, "Interrupted Time Series")["decision"] == "blocked"
    assert _safety(report, "Synthetic Control")["decision"] == "blocked"


def test_count_outcome_routes_to_poisson_regression():
    df = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(240)],
            "sessions_count": [i % 8 for i in range(240)],
            "age": [20 + i % 40 for i in range(240)],
            "previous_activity": [1 + i % 13 for i in range(240)],
        }
    )

    report = reveal_dataframe(df)
    pipelines = {pipeline["id"]: pipeline for pipeline in report["research_pipelines"]}

    assert report["outcome_model"]["family"] == "count"
    assert _safety(report, "OLS")["decision"] == "blocked"
    assert _safety(report, "Poisson Regression")["decision"] == "draft"
    assert "poisson" in pipelines
    assert pipelines["poisson"]["uncertainty"]["available"] is True
    assert "incidence_rate_ratio_ci_low" in pipelines["poisson"]["result_table"][0]
    assert pipelines["poisson"]["metrics"]["coefficient_scale"] == "исходная единица числового признака или сравнение с референсной категорией"
    assert report["micro_study"]["method"] == "Poisson Regression"


def test_every_research_pipeline_has_evidence_contract():
    df = pd.DataFrame(
        {
            "day": pd.date_range("2026-01-01", periods=160, freq="D"),
            "user_id": [f"u{i % 40}" for i in range(160)],
            "feature_flag": [0, 1] * 80,
            "target_metric": [10 + i % 9 + (i % 2) * 2 for i in range(160)],
            "activity": [i % 13 for i in range(160)],
            "cost": [i % 17 for i in range(160)],
        }
    )

    report = reveal_dataframe(df)

    for pipeline in report["research_pipelines"]:
        assert pipeline["claim_type"] in {"descriptive", "predictive", "causal candidate"}
        assert "available" in pipeline["uncertainty"]
        assert pipeline["practical_significance"]
        assert pipeline["do_not_claim"]
        assert pipeline["specification"]["method"] == pipeline["method"]
        assert pipeline["specification"]["claim_type"] == pipeline["claim_type"]
        assert "preflight_passed" in pipeline["specification"]


def test_predictive_and_descriptive_methods_are_not_marked_as_causal():
    from black_box_revelations import _method_claim_type

    assert _method_claim_type("Gradient Boosting") == "predictive"
    assert _method_claim_type("ROC-AUC") == "predictive"
    assert _method_claim_type("Chi-square test") == "descriptive"
    assert _method_claim_type("Daily time-series analysis") == "descriptive"
    assert _method_claim_type("Сегментационный дашборд") == "descriptive"
    assert _method_claim_type("Анализ ассоциаций (Apriori)") == "descriptive"
    assert _method_claim_type("Неизвестный новый метод") == "descriptive"
    assert _method_claim_type("Difference in Differences") == "causal candidate"


def test_method_card_with_different_outcome_is_filtered():
    from black_box_revelations import _filter_method_cards_by_specification

    cards = [
        {
            "method": "Logistic Regression",
            "claim_type": "predictive",
            "research_question": "Что предсказывает is_churn_flag?",
            "example": "Построить модель is_churn_flag.",
        },
        {
            "method": "Poisson Regression",
            "claim_type": "predictive",
            "research_question": "Что связано с cnt_back_button?",
            "example": "Построить модель cnt_back_button.",
        },
    ]
    roles = {
        "outcome_candidates": ["cnt_back_button", "is_churn_flag"],
        "treatment_candidates": [],
    }

    filtered = _filter_method_cards_by_specification(cards, roles)

    assert [card["method"] for card in filtered] == ["Poisson Regression"]


def test_profile_warns_about_missingness_and_limited_column_types():
    df = pd.DataFrame(
        {
            "target_metric": [1.0, None, None, None, 5.0],
            "other_number": [1, 2, 3, 4, 5],
        }
    )

    report = reveal_dataframe(df)

    assert any("пропуск" in warning.lower() for warning in report["summary"]["warnings"])
    assert any("категориаль" in warning.lower() for warning in report["summary"]["warnings"])


def test_pipeline_selection_includes_most_important_stop_without_id_exception():
    from black_box_revelations import _select_research_pipelines

    pipelines = [
        {"id": "ready-a", "status": "ready", "score": 90},
        {"id": "ready-b", "status": "ready", "score": 80},
        {"id": "draft-a", "status": "draft", "score": 70},
        {"id": "poisson-stopped", "status": "stopped", "score": 20, "blocking_reasons": ["важный стоп"]},
    ]

    selected = _select_research_pipelines(pipelines, limit=3)

    assert "poisson-stopped" in {pipeline["id"] for pipeline in selected}


def test_invalid_llm_text_does_not_become_an_insight():
    from black_box_revelations import _sanitize_llm_markup

    result = _sanitize_llm_markup(
        {
            "raw_text": "```json\n{сломанный ответ",
            "insights": [{"title": "JSON-мусор", "body": "не показывать"}],
        }
    )

    assert result is not None
    assert "insights" not in result
    assert "diagnostic_raw_text" not in result
    assert result["diagnostic"] == "Сырой ответ LLM скрыт; включите debug_llm_raw_response для локальной отладки."


def test_invalid_llm_text_can_be_debugged_only_with_explicit_flag():
    from black_box_revelations import _sanitize_llm_markup

    result = _sanitize_llm_markup(
        {
            "raw_text": "```json\n{сломанный ответ",
            "insights": [{"title": "JSON-мусор", "body": "не показывать"}],
        },
        include_raw_diagnostics=True,
    )

    assert result is not None
    assert "insights" not in result
    assert result["diagnostic_raw_text"].startswith("```json")


def test_valid_llm_raw_text_is_removed_from_public_report_payload():
    from black_box_revelations_llm import StaticLLMProvider

    provider = StaticLLMProvider(
        {
            "raw_text": "внутренний сырой ответ модели с потенциально чувствительным контекстом",
            "research_questions": [
                {
                    "question": "Есть ли связь группы и метрики?",
                    "business_value": "Проверить исследовательскую гипотезу.",
                    "evidence_seen": "Есть target_metric и group_flag в агрегированном профиле.",
                    "method": "OLS",
                    "outcome": "target_metric",
                    "treatment": "group_flag",
                    "needed_columns": ["target_metric", "group_flag"],
                    "missing_data_needed": [],
                }
            ],
        }
    )
    df = pd.DataFrame(
        {
            "target_metric": [1, 2, 3, 4, 5, 6],
            "group_flag": [0, 1, 0, 1, 0, 1],
        }
    )

    report = reveal_dataframe(df, llm_provider=provider)

    assert report["llm_markup"] is not None
    assert "raw_text" not in report["llm_markup"]
    assert "diagnostic_raw_text" not in report["llm_markup"]
    assert "внутренний сырой ответ модели" not in report["html"]


def test_invalid_llm_raw_text_is_hidden_from_public_report_by_default():
    from black_box_revelations_llm import StaticLLMProvider

    provider = StaticLLMProvider(
        {
            "raw_text": "секретный невалидный LLM-output с приватным бизнес-контекстом",
            "insights": [{"title": "JSON-мусор", "body": "не показывать"}],
        }
    )
    df = pd.DataFrame({"target_metric": [1, 2, 3], "group_flag": [0, 1, 0]})

    report = reveal_dataframe(df, llm_provider=provider)

    assert report["llm_markup"] is not None
    assert "diagnostic_raw_text" not in report["llm_markup"]
    assert "секретный невалидный" not in report["html"]


def test_invalid_llm_raw_text_debug_mode_is_explicit_in_research_context():
    from black_box_revelations_llm import StaticLLMProvider

    provider = StaticLLMProvider({"raw_text": "локальный debug LLM-output"})
    df = pd.DataFrame({"target_metric": [1, 2, 3], "group_flag": [0, 1, 0]})

    report = reveal_dataframe(
        df,
        llm_provider=provider,
        research_context={"debug_llm_raw_response": True},
    )

    assert report["llm_markup"] is not None
    assert report["llm_markup"]["diagnostic_raw_text"] == "локальный debug LLM-output"


def test_llm_schema_garbage_is_removed_before_report_sections():
    from black_box_revelations_llm import StaticLLMProvider

    provider = StaticLLMProvider(
        {
            "column_markup": [1, {"name": "target_metric", "role": "outcome"}],
            "research_questions": None,
            "method_cards": [1],
            "insights": [
                {
                    "title": "LLM claims proof",
                    "body": "Нашла эффект.",
                    "evidence_refs": ["pipeline:fake"],
                    "evidence_status": "linked_to_computed_evidence",
                }
            ],
        }
    )
    df = pd.DataFrame({"target_metric": [1, 2, 3, 4], "group_flag": [0, 1, 0, 1]})

    report = reveal_dataframe(df, llm_provider=provider)

    assert report["llm_markup"]["column_markup"] == [{"name": "target_metric", "role": "outcome"}]
    assert report["llm_markup"]["method_cards"] == []
    assert report["llm_markup"]["schema_warnings"]
    assert report["insights"][0]["evidence_refs"] == []
    assert report["insights"][0]["evidence_status"] == "hypothesis_without_direct_evidence"


def test_custom_llm_provider_exception_is_redacted_from_status_and_html():
    class BrokenProvider:
        provider_name = "broken"

        def preflight(self):
            token = "vamcl" + "4jFINe7NXJQ7JUWvAL90KU8eiBNBeM0YUtHbMJZvIQF_t43qnaPaHtVj6nH"
            gateway = "https://llm-gateway" + "-proton.t.o3.ru/api/"
            raise RuntimeError(
                f"bad token {token} "
                f"at {gateway}"
            )

        def generate_json(self, prompt, *, schema_name):
            return {}

    report = reveal_dataframe(
        pd.DataFrame({"target_metric": [1, 2, 3], "group_flag": [0, 1, 0]}),
        llm_provider=BrokenProvider(),
    )

    assert "vamcl" not in report["llm_status"]["message"]
    assert ("llm-gateway" + "-proton") not in report["llm_status"]["message"]
    assert "vamcl" not in report["html"]
    assert ("llm-gateway" + "-proton") not in report["html"]


def test_short_conventional_outcome_name_is_recognized_as_hypothesis():
    df = pd.DataFrame(
        {
            "y": list(range(60)),
            "feature": [value % 7 for value in range(60)],
        }
    )

    report = reveal_dataframe(df)

    assert "y" in report["auto_roles"]["outcome_candidates"]


def test_client_text_is_not_mistaken_for_entity_but_client_id_is():
    df = pd.DataFrame(
        {
            "client_id": [f"c{i % 20}" for i in range(100)],
            "client_text": [f"сообщение клиента номер {i}" for i in range(100)],
            "target_metric": [i % 9 for i in range(100)],
        }
    )

    report = reveal_dataframe(df)

    assert "client_id" in report["auto_roles"]["entity_candidates"]
    assert "client_text" not in report["auto_roles"]["entity_candidates"]


def test_outcome_derived_treatment_blocks_causal_methods():
    df = pd.DataFrame(
        {
            "developer_id": [f"d{i % 20}" for i in range(160)],
            "month": pd.date_range("2025-01-01", periods=160, freq="D"),
            "tasks_total": [i % 12 for i in range(160)],
            "low_task_count_flag": [int(i % 12 < 4) for i in range(160)],
            "baseline_activity": [i % 7 for i in range(160)],
        }
    )

    report = reveal_dataframe(df)

    assert report["auto_roles"]["role_conflicts"]
    assert _safety(report, "Difference in Differences")["decision"] == "blocked"
    assert _safety(report, "Propensity Score Matching")["decision"] == "blocked"
    assert _safety(report, "Double Machine Learning")["decision"] == "blocked"


def test_placeholder_dates_are_reported_deterministically():
    df = pd.DataFrame(
        {
            "sent_time": pd.to_datetime(["1970-01-01"] * 60 + ["2026-01-01"] * 40),
            "cnt_success": [0, 1] * 50,
            "platform": ["ios", "web"] * 50,
        }
    )

    report = reveal_dataframe(df)

    assert any("дат" in warning.lower() and "заглуш" in warning.lower() for warning in report["summary"]["warnings"])


def test_stopped_logistic_does_not_expose_coefficients_for_interpretation():
    df = pd.DataFrame(
        {
            "message_id": [f"m{i}" for i in range(300)],
            "cnt_success": [0] * 30 + [1] * 270,
            "perfect_segment": ["failure"] * 30 + ["success"] * 270,
            "platform": ["ios", "android", "web"] * 100,
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "logistic")

    assert pipeline["status"] == "stopped"
    assert all("coef" not in row and "odds_ratio" not in row for row in pipeline["result_table"])


def test_ideal_scenarios_unlock_expected_research_designs():
    expectations = {
        "ideal_did": ("Difference in Differences", {"draft"}),
        "ideal_survival": ("Kaplan-Meier", {"draft"}),
        "ideal_propensity": ("Propensity Score Matching", {"draft"}),
        "ideal_ab": ("A/B Test", {"draft"}),
        "ideal_iv": ("Instrumental Variables", {"draft"}),
        "ideal_rd": ("Regression Discontinuity", {"draft"}),
        "ideal_time_series": ("Interrupted Time Series", {"draft"}),
        "ideal_synthetic_control": ("Synthetic Control", {"draft"}),
    }

    for scenario, (method, allowed) in expectations.items():
        report = reveal_dataframe(SCENARIOS[scenario]())
        assert _safety(report, method)["decision"] in allowed, scenario


def test_ideal_scenarios_build_real_pipelines_where_supported():
    expected_pipeline_ids = {
        "ideal_did": "did",
        "ideal_survival": "survival",
        "ideal_propensity": "propensity",
        "ideal_ols": "ols",
        "ideal_poisson": "poisson",
        "ideal_ab": "ab-test",
    }

    for scenario, pipeline_id in expected_pipeline_ids.items():
        report = reveal_dataframe(SCENARIOS[scenario]())
        pipelines = {pipeline["id"]: pipeline for pipeline in report["research_pipelines"]}
        assert pipeline_id in pipelines, scenario
        assert pipelines[pipeline_id]["result_table"], scenario


def test_safety_matrix_is_single_source_of_truth_for_ideal_scenarios():
    for scenario, factory in SCENARIOS.items():
        report = reveal_dataframe(factory())
        safety = {item["method"]: item["decision"] for item in report["method_safety_matrix"]}
        priorities = {
            item["method"]: group
            for group, items in report["method_priority"].items()
            for item in items
        }

        for method in report["methods"]:
            expected_status = "blocked" if safety[method["method"]] == "blocked" else "possible"
            assert method["status"] == expected_status, (scenario, method["method"])
            if safety[method["method"]] == "draft":
                assert priorities.get(method["method"]) != "too_early", (scenario, method["method"])


def test_pipeline_separates_calculation_status_from_safety_decision():
    report = reveal_dataframe(SCENARIOS["ideal_did"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "did")

    assert pipeline["calculation_status"] == "ready"
    assert pipeline["status"] == "draft"
    assert pipeline["safety_decision"] == "draft"


def test_recognized_km_iv_and_rd_are_not_shown_as_too_early():
    scenarios = {
        "ideal_survival": {"Kaplan-Meier", "Cox Proportional Hazards"},
        "ideal_iv": {"Instrumental Variables"},
        "ideal_rd": {"Regression Discontinuity"},
    }

    for scenario, expected_methods in scenarios.items():
        report = reveal_dataframe(SCENARIOS[scenario]())
        after_checks = {item["method"] for item in report["method_priority"]["after_checks"]}
        too_early = {item["method"] for item in report["method_priority"]["too_early"]}
        assert expected_methods <= after_checks, scenario
        assert not expected_methods & too_early, scenario


def test_html_uses_russian_service_labels_and_contains_relevant_glossary():
    report = reveal_dataframe(SCENARIOS["ideal_propensity"]())

    assert "Целевая метрика:" in report["html"]
    assert "Предварительная проверка:" in report["html"]
    assert "Outcome:" not in report["html"]
    assert "preflight:" not in report["html"]
    assert "Словарь терминов" in report["html"]
    assert "Подбор похожих наблюдений" in report["html"]
    assert "Пересечение распределений групп" in report["html"]


def test_glossary_only_includes_terms_relevant_to_report():
    report = reveal_dataframe(SCENARIOS["ideal_rd"]())

    assert "Пороговый дизайн" in report["html"]
    assert "Функция выживаемости" not in report["html"]


def test_survival_pipeline_does_not_claim_cox_without_cox_fit():
    report = reveal_dataframe(SCENARIOS["ideal_survival"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "survival")

    assert pipeline["method"] == "Kaplan-Meier"
    assert pipeline["calculation_scope"] == "kaplan_meier_curve"
    assert pipeline["metrics"]["cox_fitted"] is False
    assert all("hazard_ratio" not in row for row in pipeline["result_table"])


def test_ab_pipeline_calculates_sample_ratio_mismatch_check():
    report = reveal_dataframe(SCENARIOS["ideal_ab"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")

    assert pipeline["metrics"]["srm"]["calculated"] is True
    assert 0 <= pipeline["metrics"]["srm"]["p_value"] <= 1
    assert pipeline["metrics"]["srm"]["decision"] in {"ok", "warning"}


def test_did_pipeline_reports_numeric_pretrend_diagnostic():
    report = reveal_dataframe(SCENARIOS["ideal_did"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "did")

    assert pipeline["metrics"]["pretrend"]["calculated"] is True
    assert "treated_slope" in pipeline["metrics"]["pretrend"]
    assert "control_slope" in pipeline["metrics"]["pretrend"]
    assert pipeline["metrics"]["pretrend"]["decision"] in {"ok", "warning", "insufficient"}


def test_did_hides_effect_when_parallel_trends_diagnostic_fails():
    frame = ADVERSARIAL_SCENARIOS["did_pretrend_violation"]()

    pipeline = next(
        item for item in reveal_dataframe(frame)["research_pipelines"] if item["id"] == "did"
    )

    assert pipeline["metrics"]["pretrend"]["decision"] == "warning"
    assert pipeline["status"] == "stopped"
    assert pipeline["result_publication"]["status"] == "hidden"
    assert pipeline["effect_published"] is False
    assert "diagnostic_failure" in pipeline["blocking_reason_codes"]


def test_did_pretrend_uses_outcome_scale_instead_of_near_zero_slope_ratio():
    dates = pd.date_range("2026-01-01", periods=24, freq="D")
    x = np.arange(len(dates), dtype=float)
    noise = np.sin(x)
    noise = noise - np.polyval(np.polyfit(x, noise, 1), x)
    rows = []
    for group, drift in (("control", 0.0), ("treated", 1e-6)):
        for date, value in zip(dates, noise + drift * x):
            rows.append({"_group": group, "date": date, "outcome": value})

    diagnostic = bbr._did_pretrend_diagnostic(
        pd.DataFrame(rows),
        "date",
        "outcome",
        dates.max() + pd.Timedelta(days=1),
    )

    assert diagnostic["decision"] == "ok"
    assert diagnostic["standardized_slope_gap"] < 0.01


def test_did_pretrend_accepts_identical_flat_groups_with_zero_variance():
    dates = pd.date_range("2026-01-01", periods=8, freq="D")
    frame = pd.DataFrame(
        [
            {"_group": group, "date": date, "outcome": 0.0}
            for group in ("control", "treated")
            for date in dates
        ]
    )

    diagnostic = bbr._did_pretrend_diagnostic(
        frame,
        "date",
        "outcome",
        dates.max() + pd.Timedelta(days=1),
    )

    assert diagnostic["decision"] == "ok"
    assert diagnostic["standardized_slope_gap"] == 0.0


def test_did_pretrend_uses_within_group_scale_despite_large_level_gap():
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    rows = []
    for index, date in enumerate(dates):
        common_noise = float(np.sin(index))
        rows.append({"_group": "control", "date": date, "outcome": 10.0 + common_noise})
        rows.append(
            {
                "_group": "treated",
                "date": date,
                "outcome": 1_000.0 + common_noise + index * 0.20,
            }
        )

    diagnostic = bbr._did_pretrend_diagnostic(
        pd.DataFrame(rows),
        "date",
        "outcome",
        dates.max() + pd.Timedelta(days=1),
    )

    assert diagnostic["decision"] == "warning"
    assert diagnostic["scale_method"] == "pooled_within_group_std"
    assert diagnostic["standardized_slope_gap"] > diagnostic["threshold"]


def test_did_pipeline_published_estimate_matches_cluster_uncertainty_estimand():
    report = reveal_dataframe(SCENARIOS["ideal_did"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "did")

    uncertainty = pipeline["metrics"]["cluster_uncertainty"]
    if uncertainty["calculated"]:
        assert pipeline["metrics"]["published_estimand"] == "unit_level_change_difference"
        assert pipeline["metrics"]["did_estimate"] == uncertainty["estimate"]
        unit_row = next(row for row in pipeline["result_table"] if row["period"] == "unit_level_estimate")
        assert unit_row["mean"] == uncertainty["estimate"]


def test_propensity_pipeline_is_explicitly_a_preflight_not_an_effect_estimate():
    report = reveal_dataframe(SCENARIOS["ideal_propensity"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "propensity")

    assert pipeline["calculation_scope"] == "propensity_preflight"
    assert pipeline["effect_estimated"] is False
    assert "предварительная проверка" in pipeline["title"].lower()


def test_safety_matrix_declares_calculation_support_for_every_method():
    report = reveal_dataframe(SCENARIOS["ideal_iv"]())
    safety = {item["method"]: item for item in report["method_safety_matrix"]}

    assert all(item["calculation_support"] in {"full", "partial", "recognized_only"} for item in safety.values())
    assert safety["Instrumental Variables"]["calculation_support"] == "partial"
    assert safety["Kaplan-Meier"]["calculation_support"] == "full"


def test_role_confidence_is_explicitly_heuristic_not_probability():
    report = reveal_dataframe(SCENARIOS["ideal_did"]())
    hypothesis = report["role_hypotheses"]["outcome_candidates"][0]

    assert hypothesis["confidence_kind"] == "heuristic_rank_score"
    assert hypothesis["status"] == "гипотеза, требует предметной проверки"


def test_large_model_pipeline_uses_explicit_deterministic_sample():
    size = 100_010
    df = pd.DataFrame(
        {
            "conversion": [index % 2 for index in range(size)],
            "baseline_score": [index % 17 for index in range(size)],
            "previous_activity": [index % 23 for index in range(size)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "logistic")

    assert pipeline["status"] == "draft"
    assert pipeline["result_publication"]["status"] == "shown_with_caveats"
    assert pipeline["metrics"]["sampling"]["used"] is True
    assert pipeline["metrics"]["sampling"]["decision"] == "sampled"
    assert pipeline["metrics"]["sampling"]["policy"] == "deterministic_capped_sample_for_large_inference"
    assert pipeline["metrics"]["sampling"]["kind"] == "stratified_by_outcome"
    assert pipeline["metrics"]["sampling"]["source_rows"] == size
    assert pipeline["metrics"]["sampling"]["analysis_rows"] == bbr.MAX_INFERENCE_ROWS
    assert pipeline["metrics"]["sampling"]["random_state"]
    assert pipeline["metrics"]["subsample_stability"]["calculated"] is True
    assert pipeline["metrics"]["subsample_stability"]["policy"] == "multi_seed_subsample_stability_for_large_inference"
    assert pipeline["metrics"]["subsample_stability"]["successful_fits"] >= 3
    assert "sampling_required" not in pipeline["blocking_reason_codes"]


def test_report_exposes_grain_and_alternative_research_specifications():
    report = reveal_dataframe(SCENARIOS["ideal_did"]())

    assert report["grain_hypothesis"]["status"] == "гипотеза, требует data contract"
    assert report["research_specifications"][0]["status"] == "primary_for_automatic_calculations"
    assert all("caution" in item for item in report["research_specifications"])


def test_insights_disclose_whether_they_have_computed_evidence():
    report = reveal_dataframe(SCENARIOS["ideal_propensity"]())

    assert all("evidence_status" in insight for insight in report["insights"])
    assert all("evidence_refs" in insight for insight in report["insights"])


def test_key_heuristic_thresholds_are_disclosed_in_report():
    report = reveal_dataframe(SCENARIOS["ideal_rd"]())

    assert report["heuristic_rules"]
    assert all(item["status"] == "эвристика MVP" or "ограничение" in item["status"] for item in report["heuristic_rules"])


def test_structured_report_keeps_all_pipeline_candidates_but_marks_only_three_as_featured():
    report = reveal_dataframe(SCENARIOS["ideal_did"]())

    assert len(report["research_pipelines"]) > 3
    assert sum(bool(item["featured_in_html"]) for item in report["research_pipelines"]) == 3


def test_every_method_has_unified_research_contract():
    report = reveal_dataframe(SCENARIOS["ideal_did"]())
    required = {
        "method",
        "question",
        "estimand",
        "required_grain",
        "required_columns",
        "role_hypotheses",
        "structural_checks",
        "leakage_checks",
        "diagnostics",
        "external_assumptions",
        "calculation_support",
        "calculation_status",
        "safety_decision",
        "result",
        "result_publication",
        "interpretation",
        "uncertainty",
        "practical_significance",
        "do_not_claim",
        "what_would_change_decision",
        "evidence_refs",
        "decision_gates",
        "blocking_reason_codes",
        "decision_gate_failure_codes",
        "support_level",
        "sampling_policy",
    }

    assert len(report["method_contracts"]) >= len(report["method_safety_matrix"])
    assert all(required <= set(contract) for contract in report["method_contracts"])
    assert all(pipeline["method_contract"] for pipeline in report["research_pipelines"])


def test_every_pipeline_exposes_typed_governance_contract():
    report = reveal_dataframe(SCENARIOS["ideal_did"]())

    for pipeline in report["research_pipelines"]:
        contract = GovernanceContract.from_dict(pipeline["governance_contract"])
        assert contract.method == pipeline["method"]
        assert contract.pipeline_id == pipeline["id"]
        assert contract.publication.status == pipeline["result_publication"]["status"]
        assert contract.interpretation.computed_result


def test_method_support_registry_is_exposed_without_claiming_strict_support():
    report = reveal_dataframe(SCENARIOS["ideal_ab"]())
    registry = report["method_support_registry"]

    assert registry
    assert all(item["support_level"] in {"navigation_only", "mvp_estimator", "strict_candidate", "strictly_supported"} for item in registry)
    assert not any(item["support_level"] == "strictly_supported" for item in registry)
    assert all("reference_implementation" in item for item in registry)
    assert all("sampling_policy" in item for item in registry)
    assert all(contract["support_level"] for contract in report["method_contracts"])


def test_method_support_contract_rejects_unknown_level():
    try:
        MethodSupportContract(
            method="Test",
            support_level="unknown",  # type: ignore[arg-type]
            calculation_support="full",
            sampling_policy="full_dataset",
            reference_implementation="test",
            certification_note="test",
        )
    except ValueError as error:
        assert "уровень поддержки" in str(error)
    else:
        raise AssertionError("Неизвестный уровень поддержки должен отклоняться")


def test_typed_governance_contract_rejects_inconsistent_hidden_result():
    pipeline = {
        "id": "bad",
        "method": "OLS",
        "status": "stopped",
        "safety_decision": "blocked",
        "calculation_status": "stopped",
        "claim_type": "descriptive",
        "result_publication": {
            "status": "hidden",
            "interpretation_scope": "только диагностики",
            "causal_interpretation_allowed": False,
        },
        "interpretation": {
            "computed_result": "Расчёт остановлен.",
            "allowed_conclusions": ["Можно читать причины остановки."],
            "forbidden_conclusions": [],
            "next_decision_steps": [],
        },
        "result_interpretable": True,
        "blocking_reason_codes": ["diagnostic_failure"],
    }

    try:
        GovernanceContract.from_pipeline(pipeline)
    except ValueError as error:
        assert "hidden" in str(error)
    else:
        raise AssertionError("Неконсистентный governance-контракт должен отклоняться")


def test_research_context_does_not_become_confirmatory_without_primary_method():
    report = reveal_dataframe(
        SCENARIOS["ideal_ab"](),
        research_context={"outcome": "conversion", "treatment": "experiment_group"},
    )

    audit = report["multiple_testing_audit"]
    assert audit["analysis_mode"] == "guided_exploratory"
    assert audit["tests_count"] >= 1
    assert audit["correction_method"] == "Benjamini-Hochberg"


def test_confirmatory_context_requires_predeclared_method():
    try:
        reveal_dataframe(
            SCENARIOS["ideal_ab"](),
            research_context={
                "analysis_mode": "confirmatory",
                "outcome": "conversion",
                "treatment": "experiment_group",
            },
        )
    except ValueError as error:
        assert "primary_method" in str(error)
    else:
        raise AssertionError("Подтверждающий анализ без основного метода должен отклоняться")


def test_exploratory_p_values_receive_bh_adjustment_and_publication_caution():
    report = reveal_dataframe(SCENARIOS["multi_outcome"]())
    audit = report["multiple_testing_audit"]
    rows = [
        row
        for pipeline in report["research_pipelines"]
        for row in pipeline.get("result_table") or []
        if row.get("p_value") is not None
    ]

    assert audit["analysis_mode"] == "exploratory"
    assert audit["tests_count"] >= len(rows) >= 1
    assert all("p_value_adjusted_bh" in row for row in rows)
    assert all(float(row["p_value_adjusted_bh"]) >= float(row["p_value"]) for row in rows)
    assert not any(
        pipeline["result_publication"]["status"] == "published"
        for pipeline in report["research_pipelines"]
        if any(row.get("p_value") is not None for row in pipeline.get("result_table") or [])
    )
    assert report["reliability_summary"]["decision"] == "ok"
    assert any("Benjamini-Hochberg" in caution for caution in audit["cautions"])
    assert any("исследовательским сигналом" in caution for caution in audit["cautions"])
    assert "Benjamini-Hochberg" in report["html"]


def test_multiple_testing_marks_possible_derived_metric_families():
    pipelines, audit = bbr._apply_multiple_testing_audit(
        [
            {
                "id": "metric-family-demo",
                "title": "demo",
                "method": "OLS",
                "claim_type": "descriptive",
                "status": "ready",
                "score": 50,
                "question": "demo",
                "sample_size": 100,
                "metrics": {},
                "result_table": [
                    {"metric": "tasks_total", "estimate": 1.0, "p_value": 0.01},
                    {"metric": "tasks_count", "estimate": 1.1, "p_value": 0.02},
                ],
                "result_publication": {
                    "status": "published",
                    "interpretation_scope": "описательный результат",
                    "causal_interpretation_allowed": False,
                },
                "interpretation": {
                    "computed_result": "Расчёт выполнен.",
                    "allowed_conclusions": ["Можно читать оценку."],
                    "forbidden_conclusions": [],
                    "next_decision_steps": [],
                },
            }
        ],
        [{"selected_for_calculation": True}],
        ResearchContext(),
    )

    assert audit["derived_metric_families"]
    assert pipelines[0]["multiple_testing"]["cautions"]


def test_multiple_testing_ignores_technical_pairwise_paths_as_metric_families():
    from black_box_revelations import _derived_metric_families_from_tests

    tests = [
        {
            "container": {"p_value": 0.01},
            "path": ["pairwise_comparisons", str(index)],
            "p_value": 0.01,
            "test_role": "inferential",
        }
        for index in range(25)
    ]

    assert _derived_metric_families_from_tests(tests) == []


def test_reliability_summary_rejects_p_value_without_multiple_testing_audit():
    summary = bbr._build_reliability_summary(
        [
            {
                "id": "unsafe-p",
                "method": "OLS",
                "status": "ready",
                "safety_decision": "ready",
                "calculation_status": "ready",
                "claim_type": "descriptive",
                "result_publication": {
                    "status": "published",
                    "interpretation_scope": "описательный результат",
                    "causal_interpretation_allowed": False,
                },
                "interpretation": {
                    "computed_result": "Расчёт выполнен.",
                    "allowed_conclusions": ["Можно читать оценку."],
                    "forbidden_conclusions": [],
                    "next_decision_steps": [],
                },
                "result_interpretable": True,
                "result_table": [{"estimate": 1.0, "p_value": 0.01}],
                "blocking_reason_codes": [],
            }
        ]
    )

    assert "missing_multiple_testing_audit" in {
        item["code"] for item in summary["invariant_violations"]
    }


def test_confirmatory_primary_method_is_separated_from_exploratory_secondary_results():
    report = reveal_dataframe(
        SCENARIOS["ideal_ab"](),
        research_context={
            "analysis_mode": "confirmatory",
            "primary_method": "A/B Test",
            "primary_estimator": "unadjusted_difference",
            "outcome": "conversion",
            "treatment": "experiment_group",
        },
    )
    audit = report["multiple_testing_audit"]

    assert audit["analysis_mode"] == "confirmatory"
    assert audit["primary_method"] == "A/B Test"
    assert audit["confirmatory_tests_count"] == 1
    assert audit["primary_tests_count"] == 1
    assert audit["confirmatory_correction_method"] == "Holm"
    assert audit["diagnostic_tests_count"] >= 1
    assert audit["exploratory_tests_count"] >= 0
    ab_pipeline = next(
        pipeline for pipeline in report["research_pipelines"] if pipeline["method"] == "A/B Test"
    )
    assert ab_pipeline["metrics"]["p_value_adjusted_holm"] >= ab_pipeline["metrics"]["p_value"]
    assert "p_value_adjusted_holm" not in ab_pipeline["metrics"]["srm"]
    assert ab_pipeline["metrics"]["cuped"]["multiple_testing_family"] == "exploratory_search"


def test_research_questions_follow_final_method_safety_decision():
    report = reveal_dataframe(SCENARIOS["ideal_ab"]())
    safety = {
        item["method"]: item["decision"]
        for item in report["method_safety_matrix"]
    }

    for question in report["research_questions"]:
        method = question.get("method")
        if method in safety:
            assert question["method_decision"] == safety[method]
            if safety[method] == "blocked":
                assert question["status"] in {"blocked", "needs_data"}


def test_confirmatory_context_rejects_unknown_primary_method():
    try:
        reveal_dataframe(
            SCENARIOS["ideal_ab"](),
            research_context={
                "analysis_mode": "confirmatory",
                "primary_method": "Magic Regression",
                "primary_estimator": "unadjusted_difference",
                "outcome": "conversion",
                "treatment": "experiment_group",
            },
        )
    except ValueError as error:
        assert "primary_method" in str(error)
    else:
        raise AssertionError("Неизвестный основной метод должен отклоняться")


def test_confirmatory_ab_requires_predeclared_primary_estimator():
    try:
        reveal_dataframe(
            SCENARIOS["ideal_ab"](),
            research_context={
                "analysis_mode": "confirmatory",
                "primary_method": "A/B Test",
                "outcome": "conversion",
                "treatment": "experiment_group",
            },
        )
    except ValueError as error:
        assert "primary_estimator" in str(error)
    else:
        raise AssertionError("Подтверждающий A/B без основного оценивателя должен отклоняться")


def test_ab_contract_uses_explicit_randomization_plan_and_power_parameters():
    report = reveal_dataframe(
        SCENARIOS["ideal_ab"]().drop(columns=["expected_treatment_share"]),
        research_context={
            "analysis_mode": "confirmatory",
            "primary_method": "A/B Test",
            "primary_estimator": "unadjusted_difference",
            "outcome": "conversion",
            "treatment": "experiment_group",
            "randomization_unit": "randomization_unit",
            "planned_treatment_share": 0.5,
            "alpha": 0.01,
            "target_power": 0.9,
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["method"] == "A/B Test")

    assert pipeline["metrics"]["srm"]["source"] == "research_context.planned_treatment_share"
    assert pipeline["metrics"]["randomization_unit"]["column"] == "randomization_unit"
    assert pipeline["metrics"]["mde"]["alpha"] == 0.01
    assert pipeline["metrics"]["mde"]["target_power"] == 0.9
    assert pipeline["metrics"]["experiment_contract"]["primary_estimator"] == "unadjusted_difference"


def test_ab_repeated_looks_without_sequential_correction_stop_effect_publication():
    report = reveal_dataframe(
        SCENARIOS["ideal_ab"](),
        research_context={
            "analysis_mode": "confirmatory",
            "primary_method": "A/B Test",
            "primary_estimator": "unadjusted_difference",
            "outcome": "conversion",
            "treatment": "experiment_group",
            "analysis_looks": 4,
            "sequential_method": "fixed_horizon",
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["method"] == "A/B Test")

    assert pipeline["status"] == "stopped"
    assert pipeline["metrics"]["sequential_testing"]["decision"] == "failed"
    assert "unadjusted_repeated_looks" in pipeline["blocking_reason_codes"]
    assert pipeline["result_publication"]["status"] == "hidden"


def test_ab_sequential_plan_exposes_alpha_spending_without_claiming_exact_boundary():
    report = reveal_dataframe(
        SCENARIOS["ideal_ab"](),
        research_context={
            "analysis_mode": "confirmatory",
            "primary_method": "A/B Test",
            "primary_estimator": "unadjusted_difference",
            "outcome": "conversion",
            "treatment": "experiment_group",
            "analysis_looks": 4,
            "sequential_method": "obrien_fleming",
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["method"] == "A/B Test")
    sequential = pipeline["metrics"]["sequential_testing"]

    assert pipeline["status"] == "stopped"
    assert sequential["decision"] == "failed"
    assert sequential["history_complete"] is False
    assert len(sequential["alpha_spending_schedule"]) == 4
    assert sequential["alpha_spending_schedule"][-1]["cumulative_alpha"] == 0.05


def test_ab_sequential_history_is_checked_against_spending_boundaries():
    report = reveal_dataframe(
        SCENARIOS["ideal_ab"](),
        research_context={
            "analysis_mode": "confirmatory",
            "primary_method": "A/B Test",
            "primary_estimator": "unadjusted_difference",
            "outcome": "conversion",
            "treatment": "experiment_group",
            "analysis_looks": 3,
            "sequential_method": "obrien_fleming",
            "observed_information_fractions": [0.33, 0.67, 1.0],
            "observed_p_values": [0.40, 0.08, 0.0004],
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["method"] == "A/B Test")
    sequential = pipeline["metrics"]["sequential_testing"]

    assert pipeline["status"] != "stopped"
    assert sequential["decision"] == "ok"
    assert sequential["history_complete"] is True
    assert sequential["history_matches_current_result"] is True
    assert sequential["exact_boundary_available"] is True
    assert all("nominal_p_boundary" in row for row in sequential["alpha_spending_schedule"])


def test_ab_sequential_history_must_match_current_result():
    report = reveal_dataframe(
        SCENARIOS["ideal_ab"](),
        research_context={
            "analysis_mode": "confirmatory",
            "primary_method": "A/B Test",
            "primary_estimator": "unadjusted_difference",
            "outcome": "conversion",
            "treatment": "experiment_group",
            "analysis_looks": 2,
            "sequential_method": "pocock",
            "observed_information_fractions": [0.5, 1.0],
            "observed_p_values": [0.2, 0.2],
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["method"] == "A/B Test")

    assert pipeline["status"] == "stopped"
    assert pipeline["metrics"]["sequential_testing"]["history_matches_current_result"] is False
    assert "inconsistent_sequential_history" in pipeline["blocking_reason_codes"]


def test_confirmatory_ab_exposes_exposure_exclusion_and_interference_contract():
    df = SCENARIOS["ideal_ab"]().copy()
    df["exposed"] = 1
    report = reveal_dataframe(
        df,
        research_context={
            "analysis_mode": "confirmatory",
            "primary_method": "A/B Test",
            "primary_estimator": "unadjusted_difference",
            "outcome": "conversion",
            "treatment": "experiment_group",
            "randomization_unit": "randomization_unit",
            "planned_treatment_share": 0.5,
            "exposure_column": "exposed",
            "exclusion_rule": "intent_to_treat",
            "interference_assumption": "no_interference",
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["method"] == "A/B Test")
    protocol = pipeline["metrics"]["protocol_audit"]

    assert protocol["decision"] == "ok"
    assert protocol["exposure"]["column"] == "exposed"
    assert protocol["exclusion_rule"] == "intent_to_treat"
    assert protocol["interference_assumption"] == "no_interference"


def test_confirmatory_ab_without_protocol_contract_remains_insufficient():
    report = reveal_dataframe(
        SCENARIOS["ideal_ab"](),
        research_context={
            "analysis_mode": "confirmatory",
            "primary_method": "A/B Test",
            "primary_estimator": "unadjusted_difference",
            "outcome": "conversion",
            "treatment": "experiment_group",
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["method"] == "A/B Test")

    assert pipeline["metrics"]["protocol_audit"]["decision"] == "insufficient"
    assert pipeline["metrics"]["certification"]["decision"] == "insufficient"


def test_multi_variant_ab_reports_all_control_comparisons():
    rows = 450
    groups = ["control", "variant_a", "variant_b"] * (rows // 3)
    df = pd.DataFrame(
        {
            "randomization_unit": [f"u{i}" for i in range(rows)],
            "experiment_group": groups,
            "conversion": [
                int((i % 10) < {"control": 3, "variant_a": 4, "variant_b": 5}[group])
                for i, group in enumerate(groups)
            ],
            "pre_activity": [i % 7 for i in range(rows)],
        }
    )
    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["method"] == "A/B Test")

    assert pipeline["metrics"]["variant_count"] == 3
    assert len(pipeline["metrics"]["pairwise_comparisons"]) == 2
    assert all("p_value_adjusted_holm" in row for row in pipeline["metrics"]["pairwise_comparisons"])
    assert "<strong>pairwise comparisons</strong>: [" not in report["html"]


def test_ab_audits_numeric_and_categorical_guardrail_metrics():
    df = SCENARIOS["ideal_ab"]().copy()
    df["error_rate"] = ((df.index + df["experiment_group"]) % 13 == 0).astype(int)
    df["quality_bucket"] = [
        "bad" if (i + group) % 9 == 0 else "good"
        for i, group in zip(df.index, df["experiment_group"])
    ]
    report = reveal_dataframe(
        df,
        research_context={
            "outcome": "conversion",
            "treatment": "experiment_group",
            "guardrail_metrics": ["error_rate", "quality_bucket"],
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["method"] == "A/B Test")
    guardrails = pipeline["metrics"]["guardrail_audit"]

    assert guardrails["calculated"] is True
    assert {row["metric"] for row in guardrails["comparisons"]} == {"error_rate", "quality_bucket"}
    assert all("p_value_adjusted_holm" in row for row in guardrails["comparisons"])


def test_confirmatory_categorical_guardrail_counts_categories_once():
    df = SCENARIOS["ideal_ab"]().copy()
    df["quality_bucket"] = [
        "bad" if (index + group) % 9 == 0 else "good"
        for index, group in zip(df.index, df["experiment_group"])
    ]
    report = reveal_dataframe(
        df,
        research_context={
            "analysis_mode": "confirmatory",
            "primary_method": "A/B Test",
            "primary_estimator": "unadjusted_difference",
            "outcome": "conversion",
            "treatment": "experiment_group",
            "guardrail_metrics": ["quality_bucket"],
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")
    category_count = len(
        pipeline["metrics"]["guardrail_audit"]["comparisons"][0]["categories"]
    )

    assert category_count == 2
    assert report["multiple_testing_audit"]["guardrail_tests_count"] == category_count


def test_confirmatory_metric_families_are_separated_before_correction():
    df = SCENARIOS["ideal_ab"]().copy()
    df["revenue"] = 10 + df["conversion"] * 4 + (df.index % 5)
    df["error_rate"] = ((df.index + df["experiment_group"]) % 11 == 0).astype(int)
    report = reveal_dataframe(
        df,
        research_context={
            "analysis_mode": "confirmatory",
            "primary_method": "A/B Test",
            "primary_estimator": "unadjusted_difference",
            "outcome": "conversion",
            "secondary_metrics": ["revenue"],
            "guardrail_metrics": ["error_rate"],
            "treatment": "experiment_group",
        },
    )
    audit = report["multiple_testing_audit"]

    assert audit["primary_tests_count"] >= 1
    assert audit["secondary_tests_count"] >= 0
    assert audit["guardrail_tests_count"] >= 1
    assert audit["confirmatory_tests_count"] == (
        audit["primary_tests_count"]
        + audit["secondary_tests_count"]
        + audit["guardrail_tests_count"]
    )
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")
    guardrail_rows = pipeline["metrics"]["guardrail_audit"]["comparisons"]
    assert all(row["multiple_testing_family"] == "confirmatory_guardrail" for row in guardrail_rows)
    primary_rows = [row for row in pipeline["result_table"] if row.get("p_value") is not None]
    assert all(row["multiple_testing_family"] == "confirmatory_primary" for row in primary_rows)


def test_stopped_pipeline_diagnostics_do_not_enter_multiple_testing_family():
    pipeline = {
        "id": "stopped-model",
        "method": "OLS",
        "status": "stopped",
        "claim_type": "predictive",
        "question": "Тестовая остановка",
        "sample_size": 100,
        "metrics": {
            "coefficient_audit": [{"term": "x", "coef": 2.0, "p_value": 0.001}],
            "primary_coefficient_stability": {"p_value": 0.002},
        },
        "result_table": [],
        "diagnostic_result_table": [{"term": "x", "coef": 2.0, "p_value": 0.001}],
        "result_publication": {"status": "hidden"},
        "interpretation": {
            "computed_result": "Модель остановлена.",
            "allowed_conclusions": ["Можно изучить причину остановки."],
            "forbidden_conclusions": ["Нельзя интерпретировать коэффициент."],
            "next_decision_steps": [],
        },
        "research_specification": {"outcome": "y"},
    }
    governed = bbr._enforce_result_publication_contract(pipeline)
    _, audit = bbr._apply_multiple_testing_audit(
        [governed],
        [],
        ResearchContext(outcome="y", primary_method="OLS", analysis_mode="confirmatory"),
    )

    assert audit["inferential_tests_count"] == 0
    assert audit["confirmatory_tests_count"] == 0
    assert governed["chart"] == []
    assert all(
        not (INFERENTIAL_RESULT_FIELDS & set(row))
        for row in governed["diagnostic_result_table"]
    )
    assert all(
        not (INFERENTIAL_RESULT_FIELDS & set(row))
        for row in governed["metrics"]["coefficient_audit"]
    )


def test_decision_gates_are_machine_readable_and_align_with_safety():
    report = reveal_dataframe(SCENARIOS["ideal_iv"]())
    contracts = {item["method"]: item for item in report["method_contracts"]}
    iv = contracts["Instrumental Variables"]

    assert [gate["code"] for gate in iv["decision_gates"]] == [
        "question_defined",
        "required_structure",
        "role_and_leakage_safety",
        "calculation_available",
        "calculation_completed",
        "observed_diagnostics",
        "external_assumptions",
    ]
    assert all(gate["status"] in {"passed", "warning", "failed", "not_applicable"} for gate in iv["decision_gates"])
    assert all(gate["evidence_refs"] for gate in iv["decision_gates"])
    assert all(gate["resolution"] for gate in iv["decision_gates"] if gate["status"] != "passed")
    assert iv["safety_decision"] == "draft"
    assert iv["decision_gates"][-1]["status"] == "warning"


def test_blocked_method_contract_contains_failed_gate_and_reason_code():
    report = reveal_dataframe(SCENARIOS["ideal_propensity"]())
    contract = next(item for item in report["method_contracts"] if item["method"] == "Instrumental Variables")

    failed = [gate for gate in contract["decision_gates"] if gate["status"] == "failed"]
    assert failed
    assert any(gate["code"] == "required_structure" for gate in failed)
    assert contract["safety_decision"] == "blocked"
    assert contract["blocking_reason_codes"]


def test_pipeline_contract_reuses_authoritative_method_decision():
    report = reveal_dataframe(SCENARIOS["ideal_did"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "did")

    assert pipeline["method_contract"]["method"] == pipeline["method"]
    assert pipeline["method_contract"]["calculation_status"] == pipeline["calculation_status"]
    assert pipeline["method_contract"]["safety_decision"] == pipeline["safety_decision"]
    assert pipeline["method_contract"]["result"]["available"] is True


def test_html_explains_decision_gates_for_methods_and_pipelines():
    report = reveal_dataframe(SCENARIOS["ideal_did"]())

    assert "Ворота принятия решения" in report["html"]
    assert "Вопрос определён" in report["html"]
    assert "Внешние предпосылки" in report["html"]


def test_research_specifications_are_ranked_with_explainable_scores():
    report = reveal_dataframe(SCENARIOS["multi_outcome"]())
    specifications = report["research_specifications"]

    assert len(specifications) >= 3
    assert [item["rank"] for item in specifications] == list(range(1, len(specifications) + 1))
    assert all(item["specification_id"] for item in specifications)
    assert all(item["score_reasons"] for item in specifications)
    assert all(0 <= item["score"] <= 100 for item in specifications)
    assert specifications[0]["status"] == "primary_for_automatic_calculations"
    assert specifications[0]["selected_for_calculation"] is True


def test_selected_specifications_include_multiple_outcomes():
    report = reveal_dataframe(SCENARIOS["multi_outcome"]())
    selected = [
        item for item in report["research_specifications"]
        if item["selected_for_calculation"]
    ]

    assert len(selected) >= 2
    assert len({item["outcome"] for item in selected}) >= 2


def test_alternative_outcome_receives_its_own_pipeline_and_contract():
    report = reveal_dataframe(SCENARIOS["multi_outcome"]())
    primary = report["research_specifications"][0]
    alternative = next(
        item for item in report["research_specifications"]
        if item["selected_for_calculation"] and item["outcome"] != primary["outcome"]
    )
    pipelines = [
        pipeline for pipeline in report["research_pipelines"]
        if pipeline.get("specification_id") == alternative["specification_id"]
    ]

    assert pipelines
    assert any(pipeline["specification"]["outcome"] == alternative["outcome"] for pipeline in pipelines)
    assert all(pipeline["method_contract"]["role_hypotheses"]["outcome"] == alternative["outcome"] for pipeline in pipelines)
    assert all(pipeline["id"].endswith(alternative["specification_id"]) for pipeline in pipelines)


def test_alternative_specification_uses_its_own_outcome_family_and_safety():
    report = reveal_dataframe(SCENARIOS["multi_outcome"]())
    selected = {
        item["outcome"]: item for item in report["research_specifications"]
        if item["selected_for_calculation"]
    }

    binary_spec = selected["conversion"]
    binary_pipelines = [
        pipeline for pipeline in report["research_pipelines"]
        if pipeline.get("specification_id") == binary_spec["specification_id"]
    ]
    assert any(pipeline["method"] == "Logistic Regression" for pipeline in binary_pipelines)

    continuous_outcome = next(name for name in selected if name != "conversion")
    continuous_spec = selected[continuous_outcome]
    continuous_pipelines = [
        pipeline for pipeline in report["research_pipelines"]
        if pipeline.get("specification_id") == continuous_spec["specification_id"]
    ]
    assert any(pipeline["method"] == "OLS" for pipeline in continuous_pipelines)


def test_html_shows_ranked_specifications_and_pipeline_specification_labels():
    report = reveal_dataframe(SCENARIOS["multi_outcome"]())

    assert "Рейтинг постановки" in report["html"]
    assert "Выбрана для расчёта" in report["html"]
    assert "Постановка:" in report["html"]


def test_ab_pipeline_uses_explicit_planned_allocation_for_srm():
    rows = 200
    df = pd.DataFrame(
        {
            "randomization_unit": [f"u{i}" for i in range(rows)],
            "experiment_group": [0] * 80 + [1] * 120,
            "conversion": [i % 2 for i in range(rows)],
            "expected_treatment_share": [0.60] * rows,
            "pre_activity": [i % 9 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")

    assert pipeline["metrics"]["srm"]["expected_allocation"] == "40.0/60.0"
    assert pipeline["metrics"]["srm"]["source"] == "expected_treatment_share"
    assert pipeline["metrics"]["srm"]["decision"] == "ok"


def test_ab_pipeline_aggregates_repeated_rows_to_randomization_unit():
    units = 80
    df = pd.DataFrame(
        {
            "randomization_unit": [f"u{i}" for i in range(units) for _ in range(3)],
            "experiment_group": [i % 2 for i in range(units) for _ in range(3)],
            "conversion": [int((i + repeat) % 4 == 0) for i in range(units) for repeat in range(3)],
            "pre_activity": [i % 7 for i in range(units) for _ in range(3)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")

    assert pipeline["metrics"]["randomization_unit"]["column"] == "randomization_unit"
    assert pipeline["metrics"]["randomization_unit"]["raw_rows"] == units * 3
    assert pipeline["metrics"]["randomization_unit"]["analysis_units"] == units
    assert pipeline["metrics"]["randomization_unit"]["aggregated"] is True
    assert pipeline["sample_size"] == units


def test_ab_pipeline_stops_when_randomization_unit_is_in_both_groups():
    df = pd.DataFrame(
        {
            "randomization_unit": [f"u{i // 2}" for i in range(120)],
            "experiment_group": [i % 2 for i in range(120)],
            "conversion": [i % 3 == 0 for i in range(120)],
            "pre_activity": [i % 8 for i in range(120)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")

    assert pipeline["metrics"]["randomization_unit"]["contaminated_units"] == 60
    assert pipeline["metrics"]["randomization_unit"]["decision"] == "failed"
    assert pipeline["calculation_status"] == "stopped"


def test_ab_pipeline_reports_baseline_balance_and_cuped_adjustment():
    report = reveal_dataframe(SCENARIOS["ideal_ab"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")

    balance = pipeline["metrics"]["baseline_balance"]
    cuped = pipeline["metrics"]["cuped"]

    assert balance["calculated"] is True
    assert balance["features"]
    assert "max_abs_standardized_difference" in balance
    assert cuped["calculated"] is True
    assert cuped["baseline_column"] == "pre_activity"
    assert "adjusted_difference" in cuped
    assert "variance_reduction" in cuped
    assert cuped["variance_reduction"] > 0
    assert cuped["selection_policy"] == "auto_in_sample_max_variance_reduction"
    assert cuped["interval_coverage_reliable"] is False
    assert cuped["publication_status"] == "exploratory_diagnostic_only"
    assert pipeline["metrics"]["srm"]["source"] == "expected_treatment_share"
    assert pipeline["calculation_status"] == "ready"
    assert pipeline["safety_decision"] == "draft"
    assert "cuped" in pipeline["code"].lower()
    assert "Диагностика: cuped" in report["html"]
    assert "Диагностика: baseline balance" in report["html"]
    assert "{&#x27;calculated&#x27;:" not in report["html"]


def test_auto_cuped_selects_best_baseline_but_does_not_publish_strict_interval():
    rows = []
    for index in range(240):
        treatment = index % 2
        strong_baseline = index % 20
        weak_baseline = index % 3
        rows.append(
            {
                "randomization_unit": f"u{index}",
                "experiment_group": treatment,
                "conversion": 20 + 0.5 * treatment + 2.0 * strong_baseline + (index % 5) * 0.1,
                "weak_pre_activity": weak_baseline,
                "strong_pre_activity": strong_baseline,
                "expected_treatment_share": 0.5,
            }
        )
    report = reveal_dataframe(pd.DataFrame(rows))
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")
    cuped = pipeline["metrics"]["cuped"]
    raw = pipeline["metrics"]

    assert cuped["calculated"] is True
    assert cuped["baseline_column"] == "strong_pre_activity"
    assert cuped["selection_policy"] == "auto_in_sample_max_variance_reduction"
    assert cuped["interval_coverage_reliable"] is False
    assert cuped["publication_status"] == "exploratory_diagnostic_only"
    assert cuped["variance_reduction"] > 0.5
    assert cuped["ci_high"] - cuped["ci_low"] < raw["ci_high"] - raw["ci_low"]
    assert len(cuped["candidate_baselines"]) >= 2
    assert all(row.get("group") != "CUPED-разница" for row in pipeline["result_table"])


def test_predeclared_cuped_baseline_publishes_adjusted_interval():
    rows = []
    for index in range(240):
        treatment = index % 2
        strong_baseline = index % 20
        weak_baseline = index % 3
        rows.append(
            {
                "randomization_unit": f"u{index}",
                "experiment_group": treatment,
                "conversion": 20 + 0.5 * treatment + 2.0 * strong_baseline + (index % 5) * 0.1,
                "weak_pre_activity": weak_baseline,
                "strong_pre_activity": strong_baseline,
                "expected_treatment_share": 0.5,
            }
        )

    report = reveal_dataframe(
        pd.DataFrame(rows),
        research_context={
            "outcome": "conversion",
            "treatment": "experiment_group",
            "randomization_unit": "randomization_unit",
            "cuped_baseline": "strong_pre_activity",
            "cuped_mode": "predeclared",
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")
    cuped = pipeline["metrics"]["cuped"]
    raw = pipeline["metrics"]

    assert cuped["calculated"] is True
    assert cuped["baseline_column"] == "strong_pre_activity"
    assert cuped["selection_policy"] == "predeclared_research_context"
    assert cuped["interval_coverage_reliable"] is True
    assert cuped["publication_status"] == "publishable"
    assert cuped["ci_high"] - cuped["ci_low"] < raw["ci_high"] - raw["ci_low"]
    assert any(row.get("group") == "CUPED-разница" for row in pipeline["result_table"])


def test_crossfit_cuped_mode_is_not_faked_as_publishable_result():
    rows = []
    for index in range(120):
        treatment = index % 2
        rows.append(
            {
                "randomization_unit": f"u{index}",
                "experiment_group": treatment,
                "conversion": 10 + treatment + (index % 7),
                "pre_activity": index % 7,
                "expected_treatment_share": 0.5,
            }
        )

    report = reveal_dataframe(
        pd.DataFrame(rows),
        research_context={
            "outcome": "conversion",
            "treatment": "experiment_group",
            "randomization_unit": "randomization_unit",
            "cuped_mode": "crossfit",
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")
    cuped = pipeline["metrics"]["cuped"]

    assert cuped["calculated"] is False
    assert cuped["selection_policy"] == "crossfit_requested_not_implemented"
    assert cuped["interval_coverage_reliable"] is False
    assert cuped["publication_status"] == "not_available"
    assert all(row.get("group") != "CUPED-разница" for row in pipeline["result_table"])


def test_binary_ab_uses_newcombe_difference_interval_not_subtracted_wilson_bounds():
    left = pd.Series([1] * 30 + [0] * 70)
    right = pd.Series([1] * 50 + [0] * 50)
    result = bbr._two_group_difference(left, right)

    assert abs(result["difference"] - 0.2) < 1e-12
    assert abs(result["ci_low"] - 0.0642) < 0.001
    assert abs(result["ci_high"] - 0.3258) < 0.001


def test_continuous_ab_uses_welch_degrees_of_freedom_and_t_interval():
    left = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    right = pd.Series([2.0, 4.0, 6.0, 8.0, 10.0])
    result = bbr._two_group_difference(left, right)

    assert abs(result["difference"] - 3.0) < 1e-12
    assert abs(result["degrees_of_freedom"] - 5.8824) < 0.001
    assert result["ci_low"] < 0 < result["ci_high"]
    assert 0.10 < result["p_value"] < 0.12


def test_ab_pipeline_exposes_strict_candidate_certification_and_mde():
    report = reveal_dataframe(SCENARIOS["ideal_ab"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")
    certification = pipeline["metrics"]["certification"]

    assert certification["support_level"] == "strict_candidate"
    assert certification["decision"] == "candidate"
    assert certification["mde"]["calculated"] is True
    assert certification["mde"]["absolute_effect"] > 0
    assert certification["mde"]["alpha"] == 0.05
    assert certification["mde"]["target_power"] == 0.8
    assert certification["external_assumptions"]
    assert "Newcombe" in pipeline["metrics"]["inference_method"]
    assert "Wilson" in pipeline["metrics"]["inference_method"]
    registry = {item["method"]: item for item in report["method_support_registry"]}
    assert registry["A/B Test"]["support_level"] == "strict_candidate"
    assert "сертификационный паспорт A/B" in report["html"]
    assert "минимальный обнаруживаемый эффект" in report["html"]


def test_ab_pipeline_stops_when_srm_fails():
    rows = 300
    df = pd.DataFrame(
        {
            "randomization_unit": [f"u{i}" for i in range(rows)],
            "experiment_group": [0] * 60 + [1] * 240,
            "conversion": [i % 2 for i in range(rows)],
            "expected_treatment_share": [0.5] * rows,
            "pre_activity": [i % 9 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")

    assert pipeline["metrics"]["srm"]["decision"] == "failed"
    assert pipeline["status"] == "stopped"
    assert pipeline["result_publication"]["status"] == "hidden"
    assert "sample_ratio_mismatch" in pipeline["blocking_reason_codes"]


def test_ab_pipeline_stops_for_differential_outcome_missingness():
    rows = 240
    group = [0, 1] * (rows // 2)
    outcome = [float(i % 2) for i in range(rows)]
    for index in range(1, 81, 2):
        outcome[index] = float("nan")
    df = pd.DataFrame(
        {
            "randomization_unit": [f"u{i}" for i in range(rows)],
            "experiment_group": group,
            "conversion": outcome,
            "expected_treatment_share": [0.5] * rows,
            "pre_activity": [i % 11 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")

    assert pipeline["metrics"]["outcome_missingness"]["decision"] == "failed"
    assert pipeline["metrics"]["srm"]["decision"] == "ok"
    assert pipeline["status"] == "stopped"
    assert "differential_attrition" in pipeline["blocking_reason_codes"]
    assert "sample_ratio_mismatch" not in pipeline["blocking_reason_codes"]


def test_ab_fallback_allocation_prevents_strict_candidate_certification():
    df = SCENARIOS["ideal_ab"]().drop(columns=["expected_treatment_share"])
    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ab-test")

    srm = pipeline["metrics"]["srm"]
    assert srm["decision"] == "unknown" and not srm["calculated"]
    assert srm["p_value"] is None
    assert pipeline["metrics"]["row_flow"]["Исходных строк"] == len(df)
    assert pipeline["metrics"]["certification"]["decision"] == "insufficient"
    assert pipeline["metrics"]["certification"]["support_level"] == "mvp_estimator"


def test_randomization_unit_is_not_used_as_an_ordinary_model_control():
    report = reveal_dataframe(SCENARIOS["ideal_ab"]())

    assert "randomization_unit" not in report["auto_roles"]["control_candidates"]
    logistic = next(
        item for item in report["research_pipelines"]
        if item["method"] == "Logistic Regression"
    )
    assert "randomization_unit" not in logistic["specification"]["predictors"]


def test_recognized_ab_is_prioritized_before_observational_propensity():
    report = reveal_dataframe(SCENARIOS["ideal_ab"]())
    featured = [
        item for item in report["research_pipelines"]
        if item.get("featured_in_html")
    ]

    assert featured[0]["method"] == "A/B Test"


def test_did_pipeline_reports_event_study_placebo_and_cluster_uncertainty():
    report = reveal_dataframe(SCENARIOS["ideal_did"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "did")

    assert pipeline["metrics"]["event_study"]["calculated"] is True
    assert pipeline["metrics"]["event_study"]["rows"]
    assert pipeline["metrics"]["placebo"]["calculated"] is True
    assert pipeline["metrics"]["cluster_uncertainty"]["calculated"] is True
    assert pipeline["metrics"]["cluster_uncertainty"]["clusters"] == 30
    assert pipeline["uncertainty"]["method"] == "Интервал по изменениям на уровне объектов"


def test_did_pipeline_audits_staggered_adoption_without_claiming_simple_did_is_final():
    report = reveal_dataframe(SCENARIOS["ideal_staggered_did"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "did")

    adoption = pipeline["metrics"]["adoption"]
    assert adoption["staggered"] is True
    assert adoption["cohorts"] >= 3
    assert adoption["reversals"] == 0
    assert pipeline["calculation_scope"] == "diagnostic_staggered_did"
    assert pipeline["status"] == "draft"
    assert any("когорт" in item.lower() for item in pipeline["cautions"])


def test_did_pipeline_stops_when_treatment_reverses_after_adoption():
    df = SCENARIOS["ideal_did"]().copy()
    mask = (df["unit_id"] == "u0") & (df["day"] == df["day"].max())
    df.loc[mask, "feature_flag"] = 0

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "did")

    assert pipeline["metrics"]["adoption"]["reversals"] > 0
    assert pipeline["calculation_status"] == "stopped"


def test_recognized_did_is_the_first_featured_pipeline():
    report = reveal_dataframe(SCENARIOS["ideal_did"]())
    featured = sorted(
        [item for item in report["research_pipelines"] if item.get("featured_in_html")],
        key=lambda item: item["featured_rank"],
    )

    assert featured[0]["method"] == "Difference in Differences"


def test_propensity_stage_builds_separate_psm_and_iptw_effect_pipelines():
    report = reveal_dataframe(SCENARIOS["ideal_propensity"]())
    pipelines = {item["id"]: item for item in report["research_pipelines"]}

    assert pipelines["propensity"]["effect_estimated"] is False
    assert pipelines["psm-estimate"]["effect_estimated"] is True
    assert pipelines["psm-estimate"]["estimand"] == "ATT"
    assert pipelines["psm-estimate"]["metrics"]["matching"]["matched_pairs"] >= 10
    assert pipelines["psm-estimate"]["metrics"]["propensity_model"]["converged"] is True
    assert pipelines["psm-estimate"]["metrics"]["balance_after"]["calculated"] is True
    assert pipelines["iptw-estimate"]["effect_estimated"] is True
    assert pipelines["iptw-estimate"]["estimand"] == "ATE"
    assert pipelines["iptw-estimate"]["metrics"]["weights"]["effective_sample_size"] > 0
    assert pipelines["iptw-estimate"]["metrics"]["propensity_model"]["converged"] is True
    assert pipelines["iptw-estimate"]["metrics"]["balance_after"]["calculated"] is True


def test_psm_and_iptw_stop_when_propensity_overlap_is_too_weak():
    rows = 240
    treatment = [0] * 120 + [1] * 120
    df = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(rows)],
            "feature_flag": treatment,
            "target_metric": [10 + value * 2 + i % 3 for i, value in enumerate(treatment)],
            "previous_activity": [i % 4 for i in range(120)] + [100 + i % 4 for i in range(120)],
            "baseline_score": [i % 5 for i in range(120)] + [50 + i % 5 for i in range(120)],
        }
    )

    report = reveal_dataframe(df)
    pipelines = {item["id"]: item for item in report["research_pipelines"]}

    assert pipelines["psm-estimate"]["calculation_status"] == "stopped"
    assert pipelines["iptw-estimate"]["calculation_status"] == "stopped"
    assert pipelines["iptw-estimate"]["metrics"]["overlap"]["decision"] == "failed"
    assert "effect" not in pipelines["psm-estimate"]["metrics"]
    assert "effect" not in pipelines["iptw-estimate"]["metrics"]


def test_psm_and_iptw_publish_uncertainty_and_post_adjustment_balance():
    report = reveal_dataframe(SCENARIOS["ideal_propensity"]())
    pipelines = {item["id"]: item for item in report["research_pipelines"]}

    for pipeline_id in ("psm-estimate", "iptw-estimate"):
        pipeline = pipelines[pipeline_id]
        assert pipeline["uncertainty"]["available"] is True
        assert pipeline["metrics"]["effect"]["ci_low"] <= pipeline["metrics"]["effect"]["estimate"] <= pipeline["metrics"]["effect"]["ci_high"]
        assert pipeline["metrics"]["balance_after"]["max_abs_smd"] <= pipeline["metrics"]["balance_before"]["max_abs_smd"] + 1e-9


def test_psm_balance_gate_keeps_valid_zero_smd():
    from black_box_revelations_propensity import _safe_propensity_balance_smd

    assert _safe_propensity_balance_smd({"max_abs_smd": 0.0}) == 0.0
    assert _safe_propensity_balance_smd({"max_abs_smd": None}) == 999.0


def test_observational_causal_estimate_is_featured_before_generic_regression():
    report = reveal_dataframe(SCENARIOS["ideal_propensity"]())
    featured = sorted(
        [item for item in report["research_pipelines"] if item.get("featured_in_html")],
        key=lambda item: item["featured_rank"],
    )

    assert featured[0]["id"] in {"psm-estimate", "iptw-estimate", "dr-aipw", "dml-partial-linear"}


def test_observational_propensity_estimates_do_not_compete_with_recognized_ab():
    report = reveal_dataframe(SCENARIOS["ideal_ab"]())
    pipeline_ids = {item["id"] for item in report["research_pipelines"]}

    assert "psm-estimate" not in pipeline_ids
    assert "iptw-estimate" not in pipeline_ids
    assert "propensity" not in pipeline_ids


def test_cox_pipeline_fits_hazard_ratios_and_checks_proportional_hazards():
    report = reveal_dataframe(SCENARIOS["ideal_survival"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "cox")

    assert pipeline["method"] == "Cox Proportional Hazards"
    assert pipeline["metrics"]["fit"]["converged"] is True
    assert pipeline["metrics"]["ties"]["calculated"] is True
    assert pipeline["metrics"]["ties"]["approximation"] == "Breslow"
    assert pipeline["metrics"]["events_per_parameter"]["decision"] == "ok"
    assert pipeline["metrics"]["proportional_hazards"]["calculated"] is True
    assert pipeline["result_table"]
    assert all(row["hazard_ratio"] > 0 for row in pipeline["result_table"])
    assert all(row["ci_low"] <= row["hazard_ratio"] <= row["ci_high"] for row in pipeline["result_table"])


def test_cox_pipeline_stops_when_events_per_parameter_are_too_low():
    rows = 90
    df = pd.DataFrame(
        {
            "duration_days": [5 + i % 40 for i in range(rows)],
            "churn_event": [1 if i < 8 else 0 for i in range(rows)],
            "baseline_a": [i % 11 for i in range(rows)],
            "baseline_b": [i % 13 for i in range(rows)],
            "baseline_c": [i % 17 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "cox")

    assert pipeline["metrics"]["events_per_parameter"]["decision"] == "failed"
    assert pipeline["calculation_status"] == "stopped"
    assert pipeline["result_table"][0]["decision"] == "остановить"


def test_cox_pipeline_stops_interpretation_when_ph_diagnostic_fails():
    report = reveal_dataframe(SCENARIOS["non_proportional_hazards"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "cox")

    assert pipeline["metrics"]["proportional_hazards"]["decision"] == "failed"
    assert pipeline["calculation_status"] == "stopped"
    assert pipeline["metrics"]["coefficients_interpretable"] is False
    assert all("hazard_ratio" not in row for row in pipeline["result_table"])


def test_cox_stops_when_event_has_zero_duration():
    frame = SCENARIOS["ideal_survival"]().copy()
    event_row = frame.index[frame["churn_event"] == 1][0]
    frame.loc[event_row, "duration_days"] = 0.0

    pipeline = next(
        item for item in reveal_dataframe(frame)["research_pipelines"] if item["id"] == "cox"
    )

    assert pipeline["status"] == "stopped"
    assert pipeline["result_publication"]["status"] == "hidden"
    assert any("положитель" in reason for reason in pipeline["blocking_reasons"])


def test_kaplan_meier_is_featured_before_cox():
    report = reveal_dataframe(SCENARIOS["ideal_survival"]())
    featured = sorted(
        [
            pipeline
            for pipeline in report["research_pipelines"]
            if pipeline.get("featured_rank") is not None
            and pipeline["method"] in {"Kaplan-Meier", "Cox Proportional Hazards"}
        ],
        key=lambda pipeline: pipeline["featured_rank"],
    )

    assert [pipeline["method"] for pipeline in featured[:2]] == [
        "Kaplan-Meier",
        "Cox Proportional Hazards",
    ]


def test_cox_stops_when_ph_diagnostic_has_too_few_events():
    rows = 80
    df = pd.DataFrame(
        {
            "duration_days": [5 + i % 35 for i in range(rows)],
            "churn_event": [1 if i < 15 else 0 for i in range(rows)],
            "baseline_score": [i % 9 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "cox")

    assert pipeline["metrics"]["events_per_parameter"]["decision"] == "ok"
    assert pipeline["metrics"]["proportional_hazards"]["decision"] == "insufficient"
    assert pipeline["calculation_status"] == "stopped"
    assert all("hazard_ratio" not in row for row in pipeline["result_table"])


def test_cox_stops_when_breslow_ties_are_extreme():
    rows = 160
    df = pd.DataFrame(
        {
            "duration_days": [10] * 80 + [20] * 80,
            "churn_event": [1] * 120 + [0] * 40,
            "baseline_score": [i % 13 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "cox")

    assert pipeline["metrics"]["ties"]["decision"] == "failed"
    assert pipeline["calculation_status"] == "stopped"
    assert pipeline["result_publication"]["status"] == "hidden"
    assert all("hazard_ratio" not in row for row in pipeline["result_table"])


def test_ols_builds_compact_specification_ladder_and_focuses_on_main_factor():
    rows = 180
    df = pd.DataFrame(
        {
            "employee_id": [f"e{i % 60}" for i in range(rows)],
            "work_format_flag": [i % 2 for i in range(rows)],
            "target_metric": [
                10 + 2 * (i % 2) + 0.4 * (i % 7) + (i % 5) * 0.1
                for i in range(rows)
            ],
            "baseline_score": [i % 7 for i in range(rows)],
            "tenure_months": [6 + i % 24 for i in range(rows)],
            "noise_feature": [(i * 11) % 17 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ols")

    assert len(pipeline["metrics"]["specification_ladder"]) == 2
    assert pipeline["metrics"]["main_predictor"] == "work_format_flag"
    assert len(pipeline["metrics"]["controls"]) <= 4
    assert {row["specification"] for row in pipeline["result_table"]} == {
        "Без корректировки",
        "С корректировкой",
    }
    assert all(row["is_primary"] for row in pipeline["result_table"])


def test_ols_uses_clustered_uncertainty_for_repeated_entities():
    rows = 180
    df = pd.DataFrame(
        {
            "employee_id": [f"e{i % 60}" for i in range(rows)],
            "work_format_flag": [i % 2 for i in range(rows)],
            "target_metric": [5 + 1.5 * (i % 2) + (i % 9) * 0.2 for i in range(rows)],
            "baseline_score": [i % 9 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ols")
    uncertainty = pipeline["metrics"]["uncertainty"]

    assert uncertainty["type"].startswith("кластерные ошибки")
    assert uncertainty["cluster_column"] == "employee_id"
    assert uncertainty["clusters"] == 60


def test_ols_marks_few_clusters_as_warning_instead_of_reliable_cluster_inference():
    rows = 120
    df = pd.DataFrame(
        {
            "employee_id": [f"e{i % 12}" for i in range(rows)],
            "work_format_flag": [i % 2 for i in range(rows)],
            "target_metric": [5 + 1.5 * (i % 2) + (i % 9) * 0.2 for i in range(rows)],
            "baseline_score": [i % 9 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ols")
    uncertainty = pipeline["metrics"]["uncertainty"]

    assert uncertainty["cluster_warning"]["decision"] == "warning"
    assert uncertainty["cluster_warning"]["clusters"] == 12
    assert "слишком мало" in uncertainty["cluster_warning"]["message"]


def test_ols_supports_small_categorical_main_factor_with_explicit_reference():
    rows = 180
    formats = ["Remote"] * 90 + ["Hybrid"] * 50 + ["Office"] * 40
    df = pd.DataFrame(
        {
            "employee_id": [f"e{i}" for i in range(rows)],
            "work_format": formats,
            "target_metric": [
                10 + {"Remote": 0, "Hybrid": 1, "Office": 2}[value] + (i % 7) * 0.1
                for i, value in enumerate(formats)
            ],
            "baseline_score": [i % 7 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ols")

    assert pipeline["metrics"]["reference_group"] == "Remote"
    assert any("Hybrid" in row["term"] for row in pipeline["result_table"])
    assert any("Office" in row["term"] for row in pipeline["result_table"])
    assert all("Remote" not in row["term"] for row in pipeline["result_table"])
    assert "Treatment(reference=" in pipeline["code"] and "Remote" in pipeline["code"]
    assert "coefficient_audit" not in report["html"]


def test_ideal_ols_pipeline_is_featured_before_generic_correlation():
    report = reveal_dataframe(SCENARIOS["ideal_ols"]())
    featured = sorted(
        [item for item in report["research_pipelines"] if item.get("featured_rank")],
        key=lambda item: item["featured_rank"],
    )

    assert any(item["method"] == "OLS" for item in featured)
    ols_rank = next(item["featured_rank"] for item in featured if item["method"] == "OLS")
    correlation_ranks = [
        item["featured_rank"] for item in featured if item["method"] == "Correlation Screening"
    ]
    assert not correlation_ranks or ols_rank < min(correlation_ranks)


def test_ols_blocks_categorical_field_derived_from_outcome():
    rows = 100
    target = [i % 20 + (i % 3) * 0.1 for i in range(rows)]
    df = pd.DataFrame(
        {
            "target_metric": target,
            "target_metric_band_flag": ["high" if value >= 10 else "low" for value in target],
            "baseline_score": [(i * 7) % 13 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ols-stopped")

    assert any(
        row["field"] == "target_metric_band_flag"
        for row in pipeline["result_table"]
    )


def test_logistic_builds_compact_ladder_and_holdout_probability_diagnostics():
    report = reveal_dataframe(SCENARIOS["ideal_logistic"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "logistic")
    validation = pipeline["metrics"]["holdout_validation"]

    assert len(pipeline["metrics"]["specification_ladder"]) == 2
    assert pipeline["metrics"]["main_predictor"] == "contact_channel"
    assert len(pipeline["metrics"]["controls"]) <= 4
    assert validation["calculated"] is True
    assert 0 <= validation["roc_auc"] <= 1
    assert 0 <= validation["pr_auc"] <= 1
    assert validation["rows"]
    assert all(row["is_primary"] for row in pipeline["result_table"])


def test_logistic_uses_entity_holdout_and_clustered_sandwich_intervals():
    report = reveal_dataframe(SCENARIOS["ideal_logistic"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "logistic")

    assert pipeline["metrics"]["holdout_validation"]["split"] == "по сущности 'customer_id'"
    assert pipeline["metrics"]["fit"]["uncertainty"].startswith("кластерные sandwich-интервалы")


def test_logistic_stops_when_events_per_parameter_are_too_low():
    rows = 120
    df = pd.DataFrame(
        {
            "conversion": [1] * 8 + [0] * (rows - 8),
            "contact_channel": ["Email", "Push", "SMS"] * 40,
            "baseline_activity": [i % 9 for i in range(rows)],
            "tenure_months": [i % 24 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "logistic")

    assert pipeline["status"] == "stopped"
    assert pipeline["metrics"]["events_per_parameter"] < 10
    assert all("odds_ratio" not in row for row in pipeline["result_table"])


def test_stopped_logistic_does_not_compete_with_recognized_ab_design():
    report = reveal_dataframe(SCENARIOS["ideal_ab"]())

    assert not any(
        item["method"] == "Logistic Regression" and item.get("featured_rank") is not None
        for item in report["research_pipelines"]
    )


def test_tenure_with_conversion_does_not_create_false_survival_pipeline():
    df = SCENARIOS["ideal_logistic"]().rename(columns={"customer_age": "tenure_months"})
    report = reveal_dataframe(df)

    assert not any(
        item["method"] in {"Kaplan-Meier", "Cox Proportional Hazards"}
        for item in report["research_pipelines"]
    )


def test_poisson_uses_exposure_compact_ladder_and_clustered_uncertainty():
    report = reveal_dataframe(SCENARIOS["ideal_poisson"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "poisson")

    assert pipeline["metrics"]["exposure"] == "days_observed"
    assert len(pipeline["metrics"]["specification_ladder"]) == 2
    assert pipeline["metrics"]["fit"]["uncertainty"].startswith("кластерные sandwich-интервалы")
    assert pipeline["metrics"]["holdout_validation"]["split"] == "по сущности 'account_id'"
    assert all(row["is_primary"] for row in pipeline["result_table"])
    assert all(row["incidence_rate_ratio"] > 0 for row in pipeline["result_table"])


def test_poisson_stops_and_hides_irr_under_extreme_overdispersion():
    rows = 160
    df = pd.DataFrame(
        {
            "events_count": [0] * 80 + [1] * 60 + [100] * 20,
            "feature_flag": [0, 1] * 80,
            "baseline_activity": [i % 7 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "poisson")

    assert pipeline["status"] == "stopped"
    assert pipeline["metrics"]["fit"]["dispersion_ratio"] > 5
    assert all("incidence_rate_ratio" not in row for row in pipeline["result_table"])


def test_poisson_stops_for_fractional_pseudo_count():
    rows = 120
    df = pd.DataFrame(
        {
            "events_count": [i % 7 + 0.25 for i in range(rows)],
            "feature_flag": [0, 1] * 60,
            "baseline_activity": [i % 9 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "poisson")

    assert pipeline["status"] == "stopped"
    assert all("incidence_rate_ratio" not in row for row in pipeline["result_table"])


def test_poisson_stops_when_exposure_is_not_positive():
    df = SCENARIOS["ideal_poisson"]()
    df.loc[df.index[:10], "days_observed"] = 0

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "poisson")

    assert pipeline["status"] == "stopped"
    assert all("incidence_rate_ratio" not in row for row in pipeline["result_table"])


def test_ideal_poisson_is_featured_and_html_hides_full_coefficient_audit():
    report = reveal_dataframe(SCENARIOS["ideal_poisson"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "poisson")

    assert pipeline["featured_rank"] == 1
    assert "coefficient_audit" not in report["html"]


def test_iv_pipeline_estimates_2sls_and_reports_first_stage_strength():
    report = reveal_dataframe(SCENARIOS["ideal_iv"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "iv-2sls")

    assert pipeline["calculation_status"] == "draft"
    assert pipeline["metrics"]["instrument_source"] == "name_heuristic"
    assert pipeline["metrics"]["first_stage"]["f_statistic"] >= 10
    assert pipeline["result_table"][0]["coef"] is not None
    assert pipeline["result_table"][0]["ci_low"] is None
    assert pipeline["result_table"][0]["p_value"] is None
    assert pipeline["uncertainty"]["available"] is False


def test_iv_pipeline_stops_and_hides_effect_for_weak_instrument():
    df = SCENARIOS["ideal_iv"]().copy()
    df["feature_flag"] = [index % 4 in {1, 2} for index in range(len(df))]
    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "iv-2sls")

    assert pipeline["status"] == "stopped"
    assert pipeline["metrics"]["first_stage"]["f_statistic"] < 10
    assert all("coef" not in row and "estimate" not in row for row in pipeline["result_table"])


def test_rd_pipeline_reports_bandwidth_sensitivity_and_local_effect():
    report = reveal_dataframe(SCENARIOS["ideal_rd"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "rd-local-linear")

    assert pipeline["calculation_status"] == "ready"
    assert pipeline["metrics"]["cutoff_source"] == "explicit_threshold_column"
    assert len(pipeline["metrics"]["bandwidth_sensitivity"]) >= 2
    assert pipeline["metrics"]["diagnostics"]["sign_stable"] is True


def test_rd_does_not_guess_zero_cutoff_from_a_scale_crossing_zero():
    rows = 240
    df = pd.DataFrame(
        {
            "applicant_id": [f"a{i}" for i in range(rows)],
            "eligibility_score": [i - rows // 2 for i in range(rows)],
            "target_metric": [50 + (i - rows // 2) * 0.1 for i in range(rows)],
            "baseline_score": [i % 17 for i in range(rows)],
        }
    )

    report = reveal_dataframe(df)
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "rd-local-linear")

    assert pipeline["calculation_status"] == "stopped"
    assert pipeline["metrics"]["cutoff"] is None
    assert pipeline["metrics"]["cutoff_source"] == "missing_explicit_assignment_rule"
    assert "missing_assignment_rule" in pipeline["blocking_reason_codes"]


def test_its_pipeline_reports_level_slope_and_autocorrelation():
    report = reveal_dataframe(SCENARIOS["ideal_time_series"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "its-segmented")

    assert pipeline["calculation_status"] == "ready"
    assert len(pipeline["result_table"]) == 2
    assert "lag1_residual_autocorrelation" in pipeline["metrics"]["diagnostics"]


def test_synthetic_control_requires_good_prefit_and_estimates_post_gap():
    report = reveal_dataframe(SCENARIOS["ideal_synthetic_control"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "synthetic-control")

    assert pipeline["calculation_status"] == "ready"
    assert pipeline["metrics"]["pre_fit"]["normalized_rmspe"] <= 1
    assert pipeline["metrics"]["weights"]


def test_did_event_study_and_placebo_decisions_are_scale_invariant():
    base = SCENARIOS["ideal_did"]().copy()
    first_treated_date = base.loc[base["feature_flag"] == 1, "day"].min()
    treated_entities = set(base.loc[base["feature_flag"] == 1, "unit_id"])
    date_rank = {date: index for index, date in enumerate(sorted(base["day"].unique()))}
    pretreated = base["unit_id"].isin(treated_entities) & (base["day"] < first_treated_date)
    base.loc[pretreated, "target_metric"] += base.loc[pretreated, "day"].map(date_rank) * 0.15

    decisions = []
    for scale in (0.001, 1.0, 1000.0):
        frame = base.copy()
        frame["target_metric"] *= scale
        pipeline = next(
            item for item in reveal_dataframe(frame)["research_pipelines"] if item["id"] == "did"
        )
        decisions.append(
            (
                pipeline["metrics"]["event_study"]["decision"],
                pipeline["metrics"]["placebo"]["decision"],
            )
        )

    assert len(set(decisions)) == 1


def test_did_supports_static_group_with_explicit_intervention_date():
    rows = []
    intervention_date = pd.Timestamp("2026-01-06")
    for unit in range(30):
        treated = int(unit < 15)
        for day in pd.date_range("2026-01-01", periods=10, freq="D"):
            rows.append(
                {
                    "unit_id": unit,
                    "day": day,
                    "treated_group": treated,
                    "intervention_date": intervention_date,
                    "outcome": 10 + unit * 0.01 + day.day * 0.1 + treated * int(day >= intervention_date) * 2,
                }
            )

    report = reveal_dataframe(
        pd.DataFrame(rows),
        research_context={
            "outcome": "outcome",
            "treatment": "treated_group",
            "time": "day",
            "entity": "unit_id",
            "intervention": "intervention_date",
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["method"] == "Difference in Differences")

    assert pipeline["calculation_status"] == "ready"
    assert pipeline["metrics"]["event_date"] == "2026-01-06"
    assert pipeline["metrics"]["treatment_encoding"] == "static_group_with_explicit_intervention"


def test_did_snippet_matches_entity_grouping_and_published_estimand():
    pipeline = next(
        item
        for item in reveal_dataframe(SCENARIOS["ideal_did"]())["research_pipelines"]
        if item["id"] == "did"
    )

    assert "treated_entities" in pipeline["code"]
    assert "groupby" in pipeline["code"]
    assert "unit_level_change_difference" in pipeline["code"]


def test_staggered_did_hides_simple_effect_and_uncertainty():
    pipeline = next(
        item
        for item in reveal_dataframe(SCENARIOS["ideal_staggered_did"]())["research_pipelines"]
        if item["id"] == "did"
    )

    assert pipeline["calculation_scope"] == "diagnostic_staggered_did"
    assert pipeline["effect_estimated"] is False
    assert pipeline["uncertainty"]["available"] is False
    assert all(row.get("ci_low") is None and row.get("p_value") is None for row in pipeline["result_table"])


def test_did_reports_entities_dropped_from_unit_level_estimand():
    frame = SCENARIOS["ideal_did"]().copy()
    first_day = frame["day"].min()
    frame = frame[~((frame["unit_id"] == "u0") & (frame["day"] == first_day))]
    pipeline = next(
        item for item in reveal_dataframe(frame)["research_pipelines"] if item["id"] == "did"
    )

    audit = pipeline["metrics"]["cluster_uncertainty"]
    assert "eligible_entities" in audit
    assert "dropped_incomplete_entities" in audit


def test_synthetic_control_accepts_binary_intervention_flag():
    frame = SCENARIOS["ideal_synthetic_control"]().copy()
    cutoff = pd.to_datetime(frame["rollout_date"], errors="coerce").dropna().min()
    treated_entity = frame.loc[frame["rollout_date"].notna(), "store_id"].iloc[0]
    frame["rollout_flag"] = (
        (frame["store_id"] == treated_entity) & (pd.to_datetime(frame["day"]) >= cutoff)
    ).astype(int)
    frame = frame.drop(columns="rollout_date")

    report = reveal_dataframe(
        frame,
        research_context={
            "outcome": "target_metric",
            "time": "day",
            "entity": "store_id",
            "intervention": "rollout_flag",
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["method"] == "Synthetic Control")

    assert pipeline["calculation_status"] == "ready"
    assert pipeline["metrics"]["treated_entity"] == treated_entity


def test_synthetic_control_uses_placebo_in_space_without_iid_interval():
    pipeline = next(
        item
        for item in reveal_dataframe(SCENARIOS["ideal_synthetic_control"]())["research_pipelines"]
        if item["id"] == "synthetic-control"
    )

    assert pipeline["metrics"]["placebo_in_space"]["calculated"] is True
    assert pipeline["result_table"][0]["ci_low"] is None
    assert pipeline["result_table"][0]["ci_high"] is None
    assert pipeline["result_table"][0]["p_value"] == pipeline["metrics"]["placebo_in_space"]["p_value"]
    assert pipeline["uncertainty"]["method"] == "placebo-in-space по отношению post/pre RMSPE"


def test_its_uses_stable_terms_real_time_and_hac_uncertainty():
    pipeline = next(
        item
        for item in reveal_dataframe(SCENARIOS["ideal_time_series"]())["research_pipelines"]
        if item["id"] == "its-segmented"
    )

    assert {row["term"] for row in pipeline["result_table"]} == {"level_change", "trend_change"}
    assert pipeline["metrics"]["time_axis"]["kind"] == "elapsed_time"
    assert pipeline["uncertainty"]["method"].startswith("Newey-West HAC")


def test_its_hides_inference_when_residual_autocorrelation_is_high():
    rows = []
    residual = 0.0
    cutoff = pd.Timestamp("2026-03-12")
    for day in range(120):
        current_date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=day)
        innovation = 1.0 if (day // 12) % 2 == 0 else -1.0
        residual = 0.92 * residual + innovation
        post = int(current_date >= cutoff)
        rows.append(
            {
                "day": current_date,
                "campaign_launch": cutoff if post else pd.NaT,
                "target_metric": 100 + 0.2 * day + 8 * post + residual,
            }
        )

    report = reveal_dataframe(
        pd.DataFrame(rows),
        research_context={
            "outcome": "target_metric",
            "time": "day",
            "intervention": "campaign_launch",
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "its-segmented")

    assert pipeline["metrics"]["diagnostics"]["decision"] == "warning"
    assert abs(pipeline["metrics"]["diagnostics"]["lag1_residual_autocorrelation"]) >= 0.5
    assert pipeline["uncertainty"]["available"] is False
    assert all(row.get("ci_low") is None and row.get("p_value") is None for row in pipeline["result_table"])


def test_iv_records_candidate_provenance_and_requires_explicit_context_for_ready_calculation():
    inferred = next(
        item
        for item in reveal_dataframe(SCENARIOS["ideal_iv"]())["research_pipelines"]
        if item["id"] == "iv-2sls"
    )
    explicit = next(
        item
        for item in reveal_dataframe(
            SCENARIOS["ideal_iv"](),
            research_context={
                "outcome": "target_metric",
                "treatment": "feature_flag",
                "instrument": "assignment_lottery",
            },
        )["research_pipelines"]
        if item["id"] == "iv-2sls"
    )

    assert inferred["metrics"]["instrument_source"] == "name_heuristic"
    assert inferred["calculation_status"] == "draft"
    assert inferred["result_table"][0]["ci_low"] is None
    assert explicit["metrics"]["instrument_source"] == "research_context"
    assert explicit["calculation_status"] == "ready"
    assert explicit["result_table"][0]["ci_low"] is not None
    assert explicit["result_table"][0]["p_value"] is not None
    assert explicit["uncertainty"]["method"].startswith("2SLS HC0 sandwich")


def test_rd_reports_density_balance_near_cutoff():
    pipeline = next(
        item
        for item in reveal_dataframe(SCENARIOS["ideal_rd"]())["research_pipelines"]
        if item["id"] == "rd-local-linear"
    )

    density = pipeline["metrics"]["diagnostics"]["density_balance"]
    assert 0 <= density["p_value"] <= 1
    assert density["decision"] in {"ok", "warning"}


def test_rd_accepts_numeric_cutoff_from_research_context():
    frame = SCENARIOS["ideal_rd"]().drop(columns=["threshold_cutoff"])
    report = reveal_dataframe(
        frame,
        research_context={
            "outcome": "target_metric",
            "running_variable": "eligibility_score",
            "rd_cutoff": 0.0,
        },
    )
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "rd-local-linear")

    assert pipeline["metrics"]["cutoff"] == 0.0
    assert pipeline["metrics"]["cutoff_source"] == "research_context"


def test_research_context_rechecks_derived_treatment_conflict():
    frame = pd.DataFrame(
        {
            "metric_a": np.arange(100, dtype=float),
            "metric_a_low_flag": (np.arange(100) < 50).astype(int),
            "baseline": np.linspace(0.0, 1.0, 100),
        }
    )
    report = reveal_dataframe(
        frame,
        research_context={"outcome": "metric_a", "treatment": "metric_a_low_flag"},
    )

    conflicts = report["auto_roles"]["role_conflicts"]
    assert any(item["column"] == "metric_a_low_flag" for item in conflicts)
    assert any("derived_from_outcome" in item["roles"] for item in conflicts)


def test_ab_confidence_interval_respects_research_context_alpha():
    frame = SCENARIOS["ideal_ab"]()
    default_report = reveal_dataframe(frame)
    strict_report = reveal_dataframe(frame, research_context={"alpha": 0.01})
    default_pipeline = next(item for item in default_report["research_pipelines"] if item["id"] == "ab-test")
    strict_pipeline = next(item for item in strict_report["research_pipelines"] if item["id"] == "ab-test")
    assert strict_pipeline["uncertainty"]["confidence_level"] == 0.99
    assert (
        strict_pipeline["metrics"]["ci_high"] - strict_pipeline["metrics"]["ci_low"]
        > default_pipeline["metrics"]["ci_high"] - default_pipeline["metrics"]["ci_low"]
    )


def test_ab_baseline_imbalance_lowers_verdict_and_score():
    frame = SCENARIOS["ideal_ab"]().copy()
    clean = next(
        item for item in reveal_dataframe(frame)["research_pipelines"] if item["id"] == "ab-test"
    )
    frame = ADVERSARIAL_SCENARIOS["ab_baseline_imbalance"]()
    imbalanced = next(
        item for item in reveal_dataframe(frame)["research_pipelines"] if item["id"] == "ab-test"
    )

    assert imbalanced["metrics"]["baseline_balance"]["decision"] in {"warning", "failed"}
    assert imbalanced["score"] < clean["score"]
    assert imbalanced["status"] in {"draft", "stopped"}
    assert imbalanced["result_publication"]["status"] != "published"
    assert "diagnostic_failure" in imbalanced["blocking_reason_codes"]


def test_experiment_like_column_name_does_not_confirm_randomization():
    frame = pd.DataFrame(
        {
            "user_id": [f"u{index}" for index in range(200)],
            "experiment_group": [0] * 100 + [1] * 100,
            "conversion": ([0, 1] * 50) + ([1, 0] * 50),
        }
    )

    pipeline = next(
        item for item in reveal_dataframe(frame)["research_pipelines"] if item["id"] == "ab-test"
    )

    evidence = pipeline["metrics"]["randomization_design"]
    assert evidence["source"] == "name_heuristic"
    assert evidence["confirmed"] is False
    assert pipeline["calculation_status"] == "draft"


def test_propensity_and_dml_exclude_outcome_derived_controls():
    frame = SCENARIOS["ideal_dml_dr"]().copy()
    frame["revenue"] = frame["target_metric"] * 100.0
    report = reveal_dataframe(
        frame,
        research_context={
            "outcome": "target_metric",
            "treatment": "feature_flag",
            "controls": ["revenue", "baseline_score", "previous_activity", "age"],
        },
    )
    pipelines = {
        item["id"]: item
        for item in report["research_pipelines"]
        if item["id"] in {"dml-partial-linear", "propensity", "iptw-estimate", "dr-aipw"}
    }

    assert pipelines
    for pipeline in pipelines.values():
        assert "revenue" not in pipeline["metrics"].get("controls", [])
        assert "revenue" in pipeline["metrics"].get("blocked_controls", {})


def test_small_wide_noise_does_not_emit_strong_associations():
    generator = np.random.default_rng(20261122)
    frame = pd.DataFrame(
        generator.normal(size=(40, 40)),
        columns=[f"metric_{index}" for index in range(40)],
    )

    report = reveal_dataframe(frame)

    assert report["associations"] == []


def test_panel_design_stops_cross_sectional_observational_estimators():
    report = reveal_dataframe(SCENARIOS["ideal_did"]())
    affected = [
        pipeline
        for pipeline in report["research_pipelines"]
        if pipeline["method"]
        in {
            "Propensity Score Matching",
            "IPTW",
            "Doubly Robust Estimator",
            "Double Machine Learning",
        }
    ]

    assert affected
    assert all(pipeline["status"] == "stopped" for pipeline in affected)
    assert all(
        any("панел" in reason.lower() for reason in pipeline["blocking_reasons"])
        for pipeline in affected
    )


def test_dr_and_dml_pipelines_calculate_effects_but_remain_causal_candidates():
    report = reveal_dataframe(SCENARIOS["ideal_dml_dr"]())
    pipelines = {item["id"]: item for item in report["research_pipelines"]}

    assert pipelines["dr-aipw"]["calculation_status"] == "ready"
    assert pipelines["dml-partial-linear"]["calculation_status"] == "ready"
    assert pipelines["dr-aipw"]["claim_type"] == "causal candidate"
    assert pipelines["dml-partial-linear"]["metrics"]["folds"] == 5
    assert pipelines["dml-partial-linear"]["metrics"]["nuisance_backend"] == "linear_ols"
    assert pipelines["dml-partial-linear"]["metrics"]["dml_variant"] == "linear_nuisance_orthogonalized_ols"
    assert pipelines["dml-partial-linear"]["metrics"]["future_backend_contract"]["status"] == "not_implemented"
    assert "linear" in pipelines["dml-partial-linear"]["calculation_scope"]
    assert any(
        "не полноценный ML-DML" in item
        for item in pipelines["dml-partial-linear"]["how_to_read"]
    )


def test_ideal_dr_dml_report_features_the_new_causal_pipelines():
    report = reveal_dataframe(SCENARIOS["ideal_dml_dr"]())
    featured = {item["method"] for item in report["research_pipelines"] if item["featured_in_html"]}

    assert "Doubly Robust Estimator" in featured
    assert "Double Machine Learning" in featured


def test_every_stopped_pipeline_hides_inferential_results_under_one_contract():
    inferential_fields = {
        "estimate",
        "effect",
        "coef",
        "coef_standardized",
        "odds_ratio",
        "incidence_rate_ratio",
        "hazard_ratio",
        "risk_ratio",
        "risk_difference",
        "att",
        "ate",
        "late",
        "ci_low",
        "ci_high",
        "p_value",
        "std_error",
    }
    reports = [reveal_dataframe(factory()) for factory in SCENARIOS.values()]
    stopped = [
        pipeline
        for report in reports
        for pipeline in report["research_pipelines"]
        if pipeline["status"] == "stopped"
    ]

    assert stopped
    assert all(pipeline["result_publication"]["status"] == "hidden" for pipeline in stopped)
    assert all(pipeline["result_interpretable"] is False for pipeline in stopped)
    assert all(
        not any(inferential_fields & set(row) for row in pipeline["result_table"])
        for pipeline in stopped
    )


def test_stopped_ab_and_did_remove_effect_metrics_but_keep_safety_diagnostics():
    ab_report = reveal_dataframe(ADVERSARIAL_SCENARIOS["ab_baseline_imbalance"]())
    did_report = reveal_dataframe(ADVERSARIAL_SCENARIOS["did_pretrend_violation"]())
    ab = next(item for item in ab_report["research_pipelines"] if item["id"] == "ab-test")
    did = next(item for item in did_report["research_pipelines"] if item["id"] == "did")

    assert ab["status"] == did["status"] == "stopped"
    assert not {
        "difference",
        "ci_low",
        "ci_high",
        "p_value",
        "pairwise_comparisons",
        "cuped",
    } & set(ab["metrics"])
    assert not {
        "did_estimate",
        "row_weighted_did_estimate",
        "cluster_uncertainty",
    } & set(did["metrics"])
    assert ab["metrics"]["baseline_balance"]["decision"] == "failed"
    assert "p_value" in ab["metrics"]["srm"]
    assert did["metrics"]["pretrend"]["decision"] == "warning"


def test_heuristic_iv_draft_publishes_estimate_only_with_restricted_interpretation():
    report = reveal_dataframe(SCENARIOS["ideal_iv"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "iv-2sls")

    assert pipeline["calculation_status"] == "draft"
    assert pipeline["safety_decision"] == "draft"
    assert pipeline["result_publication"]["status"] == "restricted"
    assert pipeline["result_interpretable"] is True
    assert pipeline["causal_interpretation_allowed"] is False
    assert pipeline["method_contract"]["result_publication"]["status"] == "restricted"


def test_noncausal_draft_is_shown_with_caveats_instead_of_published():
    report = reveal_dataframe(SCENARIOS["ideal_ols"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "ols")

    assert pipeline["calculation_status"] == "ready"
    assert pipeline["safety_decision"] == "draft"
    assert pipeline["claim_type"] != "causal candidate"
    assert pipeline["result_publication"]["status"] == "shown_with_caveats"
    assert pipeline["result_interpretable"] is True


def test_blocked_method_contract_never_marks_result_as_available():
    rows = 120
    df = pd.DataFrame(
        {
            "conversion": [1] * 8 + [0] * (rows - 8),
            "contact_channel": ["Email", "Push", "SMS"] * 40,
            "baseline_activity": [i % 9 for i in range(rows)],
            "tenure_months": [i % 24 for i in range(rows)],
        }
    )
    report = reveal_dataframe(df)
    contract = next(item for item in report["method_contracts"] if item["method"] == "Logistic Regression")

    assert contract["safety_decision"] == "blocked"
    assert contract["result"]["available"] is False
    assert contract["result_publication"]["status"] == "hidden"


def test_reliability_summary_reports_no_publication_contract_violations():
    for name, factory in SCENARIOS.items():
        report = reveal_dataframe(factory())
        summary = report["reliability_summary"]

        assert summary["decision"] == "ok", name
        assert summary["invariant_violations"] == [], name
        assert sum(summary["publication_counts"].values()) == summary["pipelines_checked"], name


def test_reliability_summary_validates_interpretation_contract_structure_not_list_truthiness():
    summary = bbr._build_reliability_summary(
        [
            {
                "id": "descriptive-example",
                "status": "ready",
                "claim_type": "descriptive",
                "safety_decision": "ready",
                "result_publication": {"status": "published"},
                "result_interpretable": True,
                "interpretation": {
                    "computed_result": "Рассчитано описание распределения.",
                    "allowed_conclusions": ["Можно описывать выборку."],
                    "forbidden_conclusions": [],
                    "next_decision_steps": [],
                },
            }
        ]
    )

    assert summary["decision"] == "ok"
    assert summary["invariant_violations"] == []


def test_reliability_summary_rejects_draft_marked_as_published():
    summary = bbr._build_reliability_summary(
        [
            {
                "id": "unsafe-draft",
                "status": "draft",
                "claim_type": "predictive",
                "safety_decision": "draft",
                "result_publication": {"status": "published"},
                "result_interpretable": True,
                "interpretation": {
                    "computed_result": "Рассчитан черновик.",
                    "allowed_conclusions": ["Можно планировать проверку."],
                    "forbidden_conclusions": [],
                    "next_decision_steps": [],
                },
            }
        ]
    )

    assert summary["decision"] == "failed"
    assert {"pipeline_id": "unsafe-draft", "code": "draft_result_marked_as_published"} in summary["invariant_violations"]


def test_causal_threshold_registry_is_disclosed_in_report():
    report = reveal_dataframe(SCENARIOS["ideal_iv"]())
    rules = {item.get("code"): item for item in report["heuristic_rules"] if item.get("code")}

    assert rules["iv_min_first_stage_f"]["value"] == 10.0
    assert rules["iv_warning_first_stage_f"]["value"] == 30.0
    assert rules["iv_strong_first_stage_f"]["value"] == 100.0
    assert rules["rd_min_rows_per_side"]["value"] == 20
    assert rules["its_min_points_per_period"]["value"] == 8
    assert rules["synthetic_min_donors"]["value"] == 3
    assert rules["dml_min_rows"]["value"] == 200


def test_iv_pipeline_reports_modern_strength_tier():
    report = reveal_dataframe(SCENARIOS["ideal_iv"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "iv-2sls")
    first_stage = pipeline["metrics"]["first_stage"]

    assert first_stage["f_statistic"] >= 100
    assert first_stage["strength_tier"] == "strong"
    assert any("F=10" in caution for caution in pipeline["cautions"])


def test_reveal_dataframe_report_is_json_serializable():
    report = reveal_dataframe(SCENARIOS["ideal_dml_dr"]())

    json.dumps(report, ensure_ascii=False)


def test_dml_removes_rank_deficient_duplicate_control_before_fit():
    rows = []
    for index in range(260):
        x = index % 13
        treatment = (index % 7) + (index % 2) * 0.3
        rows.append(
            {
                "feature_flag": treatment,
                "target_metric": 5 + 1.2 * treatment + x * 0.1,
                "baseline_score": x,
                "previous_activity": x * 2,
                "age": 20 + index % 30,
            }
        )
    report = reveal_dataframe(pd.DataFrame(rows))
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "dml-partial-linear")

    assert pipeline["status"] != "stopped"
    assert pipeline["calculation_status"] == "ready"
    assert pipeline["metrics"]["controls"] == ["baseline_score", "age"]
    blocked = pipeline["metrics"]["blocked_controls"]
    assert "дублирует" in blocked["previous_activity"]


def test_adversarial_causal_scenarios_stop_expected_pipelines_and_hide_results():
    expectations = {
        "weak_iv": ("iv-2sls", "weak_instrument"),
        "one_sided_rd": ("rd-local-linear", "insufficient_sample"),
        "short_post_its": ("its-segmented", "insufficient_sample"),
        "synthetic_without_donors": ("synthetic-control", "insufficient_donors"),
        "dml_without_residual_treatment_variance": ("dml-partial-linear", "insufficient_variation"),
        "poor_overlap_dr": ("dr-aipw", "poor_overlap"),
    }

    for scenario, (pipeline_id, expected_code) in expectations.items():
        report = reveal_dataframe(ADVERSARIAL_SCENARIOS[scenario]())
        pipeline = next(item for item in report["research_pipelines"] if item["id"] == pipeline_id)

        assert pipeline["status"] == "stopped", scenario
        assert pipeline["result_publication"]["status"] == "hidden", scenario
        assert pipeline["result_interpretable"] is False, scenario
        assert pipeline["blocking_reasons"], scenario
        assert expected_code in pipeline["blocking_reason_codes"], scenario
        assert all(
            {"code", "category", "message", "source", "resolution"} <= set(item)
            for item in pipeline["blocking_reason_details"]
        ), scenario
        assert report["reliability_summary"]["decision"] == "ok", scenario


def test_every_pipeline_has_complete_interpretation_contract():
    required = {
        "computed_result",
        "allowed_conclusions",
        "forbidden_conclusions",
        "next_decision_steps",
    }
    for name, factory in SCENARIOS.items():
        report = reveal_dataframe(factory())
        for pipeline in report["research_pipelines"]:
            interpretation = pipeline["interpretation"]
            assert required <= set(interpretation), (name, pipeline["id"])
            assert interpretation["computed_result"], (name, pipeline["id"])
            assert interpretation["allowed_conclusions"], (name, pipeline["id"])
            assert interpretation["forbidden_conclusions"], (name, pipeline["id"])


def test_causal_draft_interpretation_explicitly_forbids_proven_causal_claim():
    report = reveal_dataframe(SCENARIOS["ideal_iv"]())
    pipeline = next(item for item in report["research_pipelines"] if item["id"] == "iv-2sls")

    assert pipeline["result_publication"]["status"] == "restricted"
    assert any("доказанным причинным эффектом" in item for item in pipeline["interpretation"]["forbidden_conclusions"])
    assert "Что допустимо заключить" in report["html"]
    assert "Машиночитаемые причины остановки" in reveal_dataframe(ADVERSARIAL_SCENARIOS["weak_iv"]())["html"]


def test_current_synthetic_corpus_has_no_unclassified_blocking_reasons():
    for name, factory in {**SCENARIOS, **ADVERSARIAL_SCENARIOS}.items():
        report = reveal_dataframe(factory())
        codes = {
            code
            for pipeline in report["research_pipelines"]
            for code in pipeline.get("blocking_reason_codes") or []
        }

        assert "other_blocking_reason" not in codes, name
