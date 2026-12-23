import re

from ideal_research_scenarios import SCENARIOS

import black_box_revelations as bbr
import black_box_revelations_reporting as reporting
import black_box_revelations_reporting_components as reporting_components
import black_box_revelations_reporting_glossary as reporting_glossary
import black_box_revelations_reporting_styles as reporting_styles
from black_box_revelations import reveal_dataframe


def test_html_language(tmp_path):
    import pytest
    df = SCENARIOS["ideal_ab"]()
    ru = reveal_dataframe(df)
    path = tmp_path / "report.html"
    en = reveal_dataframe(df, language="EN", html_path=str(path))
    assert '<html lang="ru">' in ru["html"]
    assert '<html lang="en">' in en["html"] == path.read_text(encoding="utf-8")
    assert "Method safety matrix" in en["html"]
    assert en["reliability_summary"] == ru["reliability_summary"]
    original = reporting.format_html_report(ru, language="ru")
    translated = reporting.format_html_report(ru, language="en")
    tags = lambda html: re.findall(r"</?[a-zA-Z0-9-]+", html)
    assert tags(original) == tags(translated)
    for pattern in (r"<code.*?</code>", r"<script.*?</script>", r"<style.*?</style>"):
        assert re.findall(pattern, original, re.S) == re.findall(pattern, translated, re.S)
    prose = re.sub(r"<code.*?</code>", "", translated, flags=re.S)
    assert not re.search("[а-яА-Я]", prose)
    with pytest.raises(ValueError, match="language"):
        reveal_dataframe(df, language="fr")


def _ru(value: str) -> str:
    return value.encode("ascii").decode("unicode_escape")


def test_html_reporting_is_served_from_reporting_module():
    assert bbr._reporting_module is reporting
    assert callable(reporting.format_html_report)
    assert hasattr(reporting, "GLOSSARY")
    assert reporting.GLOSSARY is reporting_glossary.GLOSSARY
    assert reporting._html_styles is reporting_styles.html_styles
    assert reporting._result_table_html is reporting_components._result_table_html
    assert not hasattr(bbr, "GLOSSARY")
    assert not hasattr(bbr, "_format_html_report")


def test_html_passive_assets_are_split_from_reporting_renderer():
    styles = reporting_styles.html_styles()

    assert "table-layout: fixed" in styles
    assert "overflow-wrap: anywhere" in styles
    assert any(title == "Утечка информации (leakage)" for _, title, _ in reporting_glossary.GLOSSARY)


def test_html_report_uses_layout_safe_tables_and_interval_chart():
    report = reveal_dataframe(SCENARIOS["ideal_ols"]())
    html = report["html"]

    assert 'class="report-nav"' in html
    assert 'class="report-tab"' in html
    assert 'data-report-nav' in html
    assert 'data-report-tab="all"' in html
    assert 'data-report-tab="governance"' in html
    assert 'data-report-section="overview"' in html
    assert 'data-report-section="pipelines"' in html
    assert "hidden-by-report-tab" in html
    assert "data-active-report-tab" in html
    for anchor in ("overview", "data", "questions", "methods", "pipelines", "diagnostics", "glossary"):
        assert f'id="{anchor}"' in html
    assert 'class="table-wrap"' in html
    assert 'class="compact-details"' in html
    assert 'data-density="compact"' in html
    assert "Какой датафрейм нужен" in html
    assert "Уровень строки" in html
    assert "Следующий датафрейм" in html
    assert "Стоп-линия" in html
    assert "overflow-wrap: anywhere" in html
    assert "table-layout: fixed" in html
    assert 'class="interval-chart"' in html
    assert "<svg" in html
    assert _ru("\\u0422\\u0435\\u0445\\u043d\\u0438\\u0447\\u0435\\u0441\\u043a\\u0438\\u0439 \\u043f\\u0430\\u0441\\u043f\\u043e\\u0440\\u0442 \\u043e\\u0442\\u0447\\u0451\\u0442\\u0430") in html
    assert _ru("\\u0412\\u043d\\u0443\\u0442\\u0440\\u0435\\u043d\\u043d\\u0438\\u0435 \\u043f\\u0440\\u043e\\u0432\\u0435\\u0440\\u043a\\u0438 \\u043f\\u0443\\u0431\\u043b\\u0438\\u043a\\u0430\\u0446\\u0438\\u0438 \\u0440\\u0435\\u0437\\u0443\\u043b\\u044c\\u0442\\u0430\\u0442\\u043e\\u0432 \\u043f\\u0440\\u043e\\u0439\\u0434\\u0435\\u043d\\u044b") in html
    assert _ru("exploratory \\u043e\\u0437\\u043d\\u0430\\u0447\\u0430\\u0435\\u0442 \\u043f\\u043e\\u0438\\u0441\\u043a \\u0433\\u0438\\u043f\\u043e\\u0442\\u0435\\u0437") in html
    assert _ru("\\u041c\\u0435\\u0442\\u043e\\u0434 \\u043c\\u043e\\u0436\\u0435\\u0442 \\u0431\\u044b\\u0442\\u044c \\u043e\\u0441\\u0442\\u0430\\u043d\\u043e\\u0432\\u043b\\u0435\\u043d \\u043d\\u0435 \\u043f\\u043e\\u0442\\u043e\\u043c\\u0443, \\u0447\\u0442\\u043e \\u043e\\u043d \\u043f\\u043b\\u043e\\u0445\\u043e\\u0439") in html
    assert _ru("\\u0418\\u0442\\u043e\\u0433:") in html
    assert _ru("\\u0430\\u0443\\u0434\\u0438\\u0442 \\u043f\\u043e\\u0438\\u0441\\u043a\\u0430 \\u0433\\u0438\\u043f\\u043e\\u0442\\u0435\\u0437") in html
    assert _ru("\\u041f\\u043e\\u043a\\u0430\\u0437\\u0430\\u0442\\u044c \\u0442\\u0435\\u0445\\u043d\\u0438\\u0447\\u0435\\u0441\\u043a\\u0438\\u0435 p-value") in html
    assert _ru("\\u041c\\u0438\\u043d\\u0438\\u043c\\u0430\\u043b\\u044c\\u043d\\u044b\\u0439 p-value \\u043f\\u043e \\u0430\\u0432\\u0442\\u043e\\u043c\\u0430\\u0442\\u0438\\u0447\\u0435\\u0441\\u043a\\u043e\\u043c\\u0443 \\u043f\\u043e\\u0438\\u0441\\u043a\\u0443 \\u043d\\u0435 \\u044f\\u0432\\u043b\\u044f\\u0435\\u0442\\u0441\\u044f \\u0441\\u0430\\u043c\\u043e\\u0441\\u0442\\u043e\\u044f\\u0442\\u0435\\u043b\\u044c\\u043d\\u044b\\u043c \\u0434\\u043e\\u043a\\u0430\\u0437\\u0430\\u0442\\u0435\\u043b\\u044c\\u0441\\u0442\\u0432\\u043e\\u043c") in html


def test_no_llm_html_state_explains_deterministic_mode():
    report = reveal_dataframe(SCENARIOS["ideal_ols"]())
    html = report["html"]

    assert report["llm_markup"] is None
    assert "LLM: не настроена" in html
    assert report["llm_status"]["enabled"] is False
    assert "детерминированном режиме" in html
    assert "роли, матрица безопасности, пайплайны" in html


def test_html_navigation_is_present_in_report_validation_contract():
    from validation_harness import run_report_validation_harness

    report = run_report_validation_harness()

    assert report["decision"] == "passed"
    assert report["families"]["data_quality"]["decision"] == "passed"


def test_wide_result_tables_get_dynamic_min_width():
    rows = [
        {
            "term": "very_long_predictor_name",
            "coef": 1.2,
            "std_error": 0.1,
            "p_value": 0.03,
            "ci_low": 1.0,
            "ci_high": 1.4,
            "specification": "robustness",
            "is_primary": True,
            "p_value_adjusted_bh": 0.04,
            "multiple_testing_family": "exploratory_search",
        }
    ]

    html = reporting._result_table_html(rows)
    match = re.search(r"--table-min-width: (\d+)px", html)

    assert 'class="table-wrap"' in html
    assert 'data-density="compact"' in html
    assert 'data-row-count="1"' in html
    assert match is not None
    assert int(match.group(1)) >= 1800


def test_interval_chart_has_large_expandable_view_and_probability_scale():
    rows = [
        {"term": "saved_session", "estimate": 1.0, "ci_low": 0.999, "ci_high": 1.0},
        {"term": "mobileid", "estimate": 0.963, "ci_low": 0.963, "ci_high": 0.964},
    ]

    html = reporting_components._interval_chart_html(rows)

    assert 'class="chart-expanded"' in html
    assert "Открыть крупный график" in html
    assert "interval-chart-large" in html
    assert 'class="interval-zero"' not in html


def test_bar_chart_uses_ranked_values_when_bars_are_too_similar():
    html = reporting_components._bar_chart(
        "Визуальная подсказка",
        [
            {"label": "saved_session", "value": 1.0},
            {"label": "mobileid", "value": 0.963},
            {"label": "qr", "value": 0.945},
            {"label": "sms", "value": 0.918},
        ],
        suffix="",
    )

    assert 'class="chart-card ranked-chart"' in html
    assert "Значения очень близки" in html
    assert "0.963" in html
    assert "лидер" in html


def test_interval_chart_explains_how_to_read_uncertainty():
    html = reporting_components._interval_chart_html(
        [{"term": "mobileid", "estimate": 0.963, "ci_low": 0.963, "ci_high": 0.964}]
    )

    assert _ru("\\u0418\\u043d\\u0442\\u0435\\u0440\\u0432\\u0430\\u043b \\u043f\\u043e\\u043a\\u0430\\u0437\\u044b\\u0432\\u0430\\u0435\\u0442 \\u043d\\u0435\\u043e\\u043f\\u0440\\u0435\\u0434\\u0435\\u043b\\u0451\\u043d\\u043d\\u043e\\u0441\\u0442\\u044c \\u043e\\u0446\\u0435\\u043d\\u043a\\u0438") in html


def test_large_result_tables_are_collapsed_without_losing_table_wrap():
    rows = [{"term": f"x_{index}", "estimate": index, "ci_low": index - 1, "ci_high": index + 1} for index in range(20)]

    html = reporting._result_table_html(rows)

    assert '<details class="compact-details">' in html
    assert "Показать таблицу: 20 строк, 4 колонок" in html
    assert 'class="table-wrap"' in html


def test_safety_matrix_simplifies_method_terms_and_shows_dataframe_shape():
    report = reveal_dataframe(SCENARIOS["ideal_survival"]())
    html = report["html"]

    assert "Какой датафрейм нужен" in html
    assert "Что добавить или подтвердить" in html
    assert "Шаблон для старта" in html
    assert "make_example_dataframe" in html
    assert "survival_km_cox" in html
    assert "DATA_SHAPE_EXAMPLES.md" in html
    assert "стабильное соотношение рисков во времени" in html
    assert "duration" in html
    assert "event 0/1" in html


def test_multiple_testing_summary_formats_tiny_p_value_as_bound():
    html = reporting._multiple_testing_summary_html(
        {
            "exploratory_tests_count": 1,
            "confirmatory_tests_count": 0,
            "correction_method": "Benjamini-Hochberg",
            "raw_min_p_value": 0.0,
            "adjusted_min_p_value": 0.00001,
        }
    )

    assert html.count("&lt; 0.0001") == 2
    assert "p-value</strong>: 0.0" not in html


def test_result_table_formats_all_p_value_columns_consistently():
    html = reporting._result_table_html(
        [
            {
                "metric": "conversion",
                "p_value": 0.0,
                "p_value_adjusted_holm": 0.00001,
                "estimate": 0.12,
            }
        ]
    )

    assert html.count("&lt; 0.0001") == 2
    assert ">0.0<" not in html
