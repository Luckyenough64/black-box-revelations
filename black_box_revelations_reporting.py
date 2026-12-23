"""HTML-отчётность Black Box Revelations.

Модуль не запускает статистику и не принимает исследовательских решений. Его задача -
превратить уже проверенный словарь отчёта в автономный single-file HTML.
"""

from __future__ import annotations

from html import escape
from typing import Any

from black_box_revelations_reporting_glossary import GLOSSARY
from black_box_revelations_common import _llm_status_label
from black_box_revelations_reporting_styles import html_styles as _html_styles
from black_box_revelations_reporting_components import (
    _association_row,
    _bar_chart,
    _check_item_html,
    _compact_details_html,
    _column_row,
    _derived_metric_family_summary,
    _glossary_html,
    _format_p_value,
    _input_contract_html,
    _insight_html,
    _list_html,
    _method_card_html,
    _metric,
    _micro_study_html,
    _priority_block,
    _research_pipelines_tabs_html,
    _research_questions_html,
    _research_specifications_html,
    _research_track_html,
    _result_table_html,
    _role_block,
    _safety_matrix_html,
)


def _report_nav_html(prediction=False) -> str:
    """Возвращает верхнюю навигацию по основным зонам отчёта."""
    items = [
        *([("prediction", "Прогнозная неопределённость", "Покрытие на тесте")] if prediction else []),
        ("all", "Все разделы", "Весь отчет"),
        ("overview", "Обзор", "Главное"),
        ("governance", "Надёжность", "Публикация"),
        ("data", "Данные", "Роли и контекст"),
        ("questions", "Вопросы", "Карта идей"),
        ("methods", "Методы", "Выбор"),
        ("pipelines", "Пайплайны", "Расчёты"),
        ("diagnostics", "Диагностики", "Проверки"),
        ("glossary", "Словарь", "Термины"),
    ]
    return (
        '<nav class="report-nav" aria-label="Навигация по отчёту" data-report-nav>'
        + "".join(
            f'<button class="report-tab{" active" if tab == "all" else ""}" type="button" '
            f'data-report-tab="{escape(tab)}" aria-pressed="{"true" if tab == "all" else "false"}">'
            f'<span>{escape(label)}</span><small>{escape(caption)}</small></button>'
            for tab, label, caption in items
        )
        + "</nav>"
    )


def _prediction_html(value, summary=False):
    if not value:
        return ""
    gate = value["governance"]
    hidden = gate["publication"] == "hidden"
    label = "Расчёт недоступен" if hidden else "Только проверка прогноза"
    body = (f'<h2>Прогнозная неопределённость: {escape(value["outcome"])}</h2>'
            f'<p><strong>{label}.</strong> {escape(gate["reason"])}</p>')
    if not hidden and not summary:
        body += (f'<p>Признаки: {escape(", ".join(value.get("features", [])))}. '
                 f'Разбиение: {escape(value.get("split_strategy", ""))}.</p>')
        if value.get("automatic"):
            body += "<p>Автопоиск по обучающей части. Проверьте, что признаки известны до исхода.</p>"
        size = value["mean_set_size"]
        detail = (f'Среднее число классов: {size:.2f}. Пустые множества: {value["empty_set_rate"]:.1%}.'
                  if size is not None else
                  f'Ширина интервала: средняя {value["mean_interval_width"]:.4g}, медиана {value["median_interval_width"]:.4g}.')
        body += (f'<p>{escape(value["method"])} · Обучение: {value["train_size"]} · '
                 f'Калибровка: {value["calibration_size"]} · Тест: {value["test_size"]}</p>'
                 f'<p>Покрытие на тесте: <strong>{value["observed_coverage"]:.1%}</strong> '
                 f'при цели {value["target_coverage"]:.1%}. {detail}</p>'
                 f'<p>{escape(value["guarantee_scope"])}</p>')
        if value["segments"]:
            body += '<h3>Сегменты от 30 наблюдений</h3>' + _result_table_html(list(value["segments"]))
    return body if summary else '<section class="band report-section">' + body + "</section>"


def _tabbed_section(tab: str, html: str) -> str:
    """Помечает блок отчёта вкладкой верхнего уровня."""
    return f'<div class="report-tab-panel" data-report-section="{escape(tab)}">{html}</div>'


def _llm_status_html(llm_status: dict[str, Any] | None) -> str:
    """Показывает диагностический LLM-статус без токенов и gateway URL."""
    if not isinstance(llm_status, dict):
        return ""
    rows = [
        ("LLM-провайдер", llm_status.get("provider") or "не указан"),
        ("LLM-модель", llm_status.get("model") or "не указана"),
        ("Предварительная проверка LLM", llm_status.get("preflight_status") or "not_configured"),
        ("Структурированная разметка", llm_status.get("markup_status") or "not_requested"),
        ("Сообщение LLM-слоя", llm_status.get("message") or ""),
    ]
    return (
        '<div class="llm-status">'
        + "".join(
            f"<p><strong>{escape(label)}:</strong> {escape(str(value))}</p>"
            for label, value in rows
            if value not in (None, "")
        )
        + "</div>"
    )


def _report_tabs_script() -> str:
    """Добавляет безопасное переключение вкладок без внешних зависимостей."""
    return """
<script>
(function () {
  var nav = document.querySelector("[data-report-nav]");
  if (!nav) return;
  var buttons = Array.prototype.slice.call(nav.querySelectorAll("[data-report-tab]"));
  var panels = Array.prototype.slice.call(document.querySelectorAll("[data-report-section]"));
  function activate(tab) {
    buttons.forEach(function (button) {
      var active = button.getAttribute("data-report-tab") === tab;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", active ? "true" : "false");
    });
    panels.forEach(function (panel) {
      var visible = tab === "all" || panel.getAttribute("data-report-section") === tab;
      panel.classList.toggle("hidden-by-report-tab", !visible);
    });
    document.documentElement.setAttribute("data-active-report-tab", tab);
  }
  buttons.forEach(function (button) {
    button.addEventListener("click", function () {
      activate(button.getAttribute("data-report-tab"));
    });
  });
  activate("all");
}());
</script>
"""


def _multiple_testing_summary_html(multiplicity: dict[str, Any]) -> str:
    """Возвращает человекочитаемое резюме аудита множественного поиска."""
    exploratory_tests = int(multiplicity.get("exploratory_tests_count") or 0)
    confirmatory_tests = int(multiplicity.get("confirmatory_tests_count") or 0)
    correction = str(multiplicity.get("correction_method") or "not_applicable")
    confirmatory_correction = str(multiplicity.get("confirmatory_correction_method") or "not_applicable")
    raw_min = multiplicity.get("raw_min_p_value")
    adjusted_min = multiplicity.get("adjusted_min_p_value")
    if exploratory_tests:
        mode_text = (
            "Сейчас это аудит поиска гипотез: p-value помогают ранжировать находки, "
            "но не являются подтверждением заранее заданной гипотезы."
        )
        correction_text = (
            f"Для {exploratory_tests} исследовательских проверок применена поправка {correction}."
        )
    else:
        mode_text = "В отчёте нет исследовательских p-value, требующих поправки на автоматический поиск."
        correction_text = "Исследовательская поправка не применялась."
    if confirmatory_tests:
        confirmatory_text = (
            f"Для {confirmatory_tests} подтверждающих проверок применена поправка {confirmatory_correction}."
        )
    else:
        confirmatory_text = (
            "Подтверждающих проверок не было: пользователь не задавал заранее primary-гипотезу "
            "и подтверждающий протокол."
        )
    details = (
        '<details class="technical-details">'
        "<summary>Показать технические p-value</summary>"
        '<div class="mini-metrics">'
        f'<div class="mini-metric"><strong>Поправка для поиска</strong>: {escape(correction)}</div>'
        f'<div class="mini-metric"><strong>Подтверждающая поправка</strong>: {escape(confirmatory_correction)}</div>'
        f'<div class="mini-metric"><strong>Минимальный сырой p-value</strong>: {escape(_format_p_value(raw_min))}</div>'
        f'<div class="mini-metric"><strong>Минимальный скорректированный p-value</strong>: {escape(_format_p_value(adjusted_min))}</div>'
        "</div>"
        '<p class="muted">Минимальный p-value по автоматическому поиску не является самостоятельным доказательством. Он оставлен только как диагностическая деталь аудита.</p>'
        "</details>"
    )
    return (
        '<div class="audit-summary">'
        f"<p><strong>Итог:</strong> {escape(mode_text)}</p>"
        f"<p>{escape(correction_text)}</p>"
        f"<p>{escape(confirmatory_text)}</p>"
        f"{details}"
        "</div>"
    )


def normalize_language(language: str) -> str:
    """Проверяет язык до начала расчётов и сетевых вызовов."""
    if not isinstance(language, str) or language.strip().lower() not in ("ru", "en"):
        raise ValueError("language: выберите 'ru' или 'en'.")
    return language.strip().lower()


def format_html_report(
    report: dict[str, Any],
    glossary: list[tuple[tuple[str, ...], str, str]] | None = None,
    *, language: str = "ru",
) -> str:
    """Рендерит публичный single-file HTML-отчёт."""
    language = normalize_language(language)
    glossary = GLOSSARY if glossary is None else glossary
    summary = report["summary"]
    roles = report["column_understanding"]
    build_info = report.get("build_info") or {}
    feature_flags = build_info.get("feature_flags") or []
    micro_story_enabled = "micro_story_v1" in feature_flags
    warnings = summary.get("warnings") or []
    possible_methods = [
        method for method in report["methods"] if method["status"] == "possible"
    ]

    role_items = [
        ("Что можно объяснять", roles["outcome_candidates"]),
        ("Что похоже на воздействие / группу", roles["treatment_candidates"]),
        ("Время", roles["time_candidates"]),
        ("Единица наблюдения", roles["entity_candidates"]),
        ("Что стоит контролировать", roles["control_candidates"]),
    ]

    html = [
        "<!doctype html>",
        '<html lang="ru">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Black Box Revelations Report</title>",
        "<style>",
        _html_styles(),
        "</style>",
        "</head>",
        "<body>",
        '<main class="page">',
        '<section class="header">',
        "<div>",
        "<h1>Black Box Revelations</h1>",
        "<p>Короткий исследовательский отчет по датафрейму</p>",
        "</div>",
        '<div class="stamp-stack">',
        f'<div class="stamp">LLM: {escape(_llm_status_label(report.get("llm_status")))}</div>',
        '<details class="build-stamp">',
        '<summary>Технический паспорт отчёта</summary>',
        '<div class="build-stamp-body">',
        f'<p><strong>Библиотека:</strong> {escape(str(build_info.get("library_version", "не указана")))}</p>',
        f'<p><strong>Сюжетный слой:</strong> {"включён" if micro_story_enabled else "не найден"}</p>',
        f'<p><strong>Собрано:</strong> {escape(str(build_info.get("generated_at_utc", "не указано")))}</p>',
        f'<p><strong>Файл модуля:</strong> <code>{escape(str(build_info.get("module_path", "не указан")))}</code></p>',
        _llm_status_html(report.get("llm_status")),
        "</div>",
        "</details>",
        "</div>",
        "</section>",
        '<section class="metrics">',
        _metric("Строк", summary["rows"]),
        _metric("Колонок", summary["columns"]),
        _metric("Числовых", summary["numeric_columns"]),
        _metric("Временных", summary["time_columns"]),
        "</section>",
        _report_nav_html("predictive_uncertainty" in report),
        _tabbed_section("data", '<section class="band report-section"><details class="compact-details">'
                        '<summary>Профилирование: 15 самых медленных колонок</summary>'
                        + _result_table_html([{k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
                            for row in sorted(summary.get("column_timings", []),
                                              key=lambda r: -r["Всего, с"])[:15]])
                        + '</details></section>'),
        _tabbed_section("data", '<section class="band report-section"><details class="compact-details">'
                        '<summary>Память процесса и контейнера по этапам</summary>'
                        '<p>До сборки HTML, замеры примерно раз в 50 мс. RSS и cgroup не складываются.</p>'
                        + _result_table_html([{"Этап": row["stage"], "Секунды": row["seconds"],
                                               "RSS, МиБ": row["rss_mib"], "cgroup, МиБ": row["cgroup_mib"]}
                                              for row in report["resource_plan"]["runtime"]["stages"]])
                        + '</details></section>') if report.get("resource_plan", {}).get("runtime") else "",
        _tabbed_section("data", '<section class="band report-section"><details class="compact-details"><summary>Время и память методов</summary>'
                       "<p>RSS всего процесса с шагом около 50 мс. Короткие пики могут быть пропущены. "
                       "Без psutil доступно только время. Повторы относятся к разным постановкам.</p>"
                       + _result_table_html([
                           {"Метод": r["method"], "Секунды": r["seconds"],
                            "Пик RSS, МиБ": r["process_peak_mib"], "Прирост до пика, МиБ": r["rss_growth_mib"]}
                           for r in report["resource_plan"]["measurements"] if r["status"] != "not_applicable"
                       ]) + "</details></section>") if report.get("resource_plan", {}).get("measurements") else "",
        _tabbed_section("data", '<section class="band report-section"><h2>Ресурсы анализа</h2>'
                        f"<p>Оценка памяти: {report['resource_plan']['estimated_mib']} МиБ. "
                        "Полный профиль без проверки дублей. Альтернативные постановки не запускались. "
                        "Корреляции и разведочные регрессии: до 100 000 строк. "
                        "Остановки по ресурсам отмечены в матрице.</p></section>")
        if report.get("resource_plan", {}).get("mode") == "bounded" else "",
        _tabbed_section("prediction", _prediction_html(report["predictive_uncertainty"]))
        if "predictive_uncertainty" in report else "",
        _tabbed_section(
            "overview",
            '<section id="overview" class="band summary-band report-section">'
            "<h2>Главное</h2>"
            '<div class="summary-list">'
            + "".join(f"<p>{escape(str(item))}</p>" for item in report["executive_summary"])
            + "</div>"
            "</section>",
        ),
        _tabbed_section(
            "overview",
            '<section class="band report-section">'
            "<h2>Быстрые графики</h2>"
            '<div class="chart-grid">'
            + _bar_chart("Типы колонок", report["visual_overview"]["kinds"], suffix="")
            + _bar_chart("Методы по уровню готовности", report["visual_overview"]["methods"], suffix="")
            + _bar_chart("Пропуски, %", report["visual_overview"]["missing"], suffix="%")
            + _bar_chart("Сильные связи, %", report["visual_overview"]["associations"], suffix="%")
            + "</div>"
            "</section>",
        ),
    ]

    if warnings:
        html.append(
            _tabbed_section(
                "overview",
                '<section class="band warning report-section">'
                "<h2>Ограничения данных</h2>"
                "<ul>"
                + "".join(f"<li>{escape(str(item))}</li>" for item in warnings)
                + "</ul>"
                "</section>",
            )
        )

    reliability = report["reliability_summary"]
    publication_counts = reliability["publication_counts"]
    multiplicity = report["multiple_testing_audit"]
    support_registry = report["method_support_registry"]
    support_counts = {
        level: sum(item["support_level"] == level for item in support_registry)
        for level in ("navigation_only", "mvp_estimator", "strict_candidate", "strictly_supported")
    }
    html.extend(
        [
            _tabbed_section(
                "governance",
                '<section class="band report-section">'
                "<h2>Надёжность публикации результатов</h2>"
                '<div class="metrics">'
                + _metric("Опубликовано", publication_counts["published"])
                + _metric("Показано с оговорками", publication_counts["shown_with_caveats"])
                + _metric("С ограничениями", publication_counts["restricted"])
                + _metric("Скрыто", publication_counts["hidden"])
                + _metric("Нарушений инвариантов", len(reliability["invariant_violations"]))
                + "</div>"
                '<p class="muted">Остановленные расчёты обязаны скрывать численные оценки. Причинные черновики могут показывать оценку только с явным запретом причинной интерпретации.</p>'
                + (
                    '<p class="quality-note">Внутренние проверки публикации результатов пройдены: противоречий между расчётом, блокировками и выводом не найдено.</p>'
                    if not reliability["invariant_violations"]
                    else ""
                )
                + "</section>",
            ),
            _tabbed_section(
                "governance",
                '<section class="band report-section">'
                "<h2>Аудит множественного поиска</h2>"
                '<p class="muted"><strong>Как читать режим:</strong> exploratory означает поиск гипотез. Такие находки помогают выбрать направление, но не считаются заранее подтверждённым результатом.</p>'
                '<div class="metrics">'
                + _metric("Режим", multiplicity["analysis_mode"])
                + _metric("Постановок рассмотрено", multiplicity["specifications_considered"])
                + _metric("Проверок рассчитано", multiplicity["tests_count"])
                + _metric("Исследовательских проверок", multiplicity["exploratory_tests_count"])
                + _metric("Подтверждающих проверок", multiplicity["confirmatory_tests_count"])
                + _metric("Основных подтверждающих", multiplicity["primary_tests_count"])
                + _metric("Вторичных подтверждающих", multiplicity["secondary_tests_count"])
                + _metric("Защитных подтверждающих", multiplicity["guardrail_tests_count"])
                + _metric("Диагностических проверок", multiplicity["diagnostic_tests_count"])
                + "</div>"
                + f'<p>{escape(str(multiplicity["selection_warning"]))}</p>'
                + _multiple_testing_summary_html(multiplicity)
                + _list_html("Ограничения интерпретации", multiplicity.get("cautions") or [])
                + _list_html(
                    "Возможные семейства производных метрик",
                    [
                        _derived_metric_family_summary(item)
                        for item in multiplicity.get("derived_metric_families") or []
                    ],
                )
                + "</section>",
            ),
            _tabbed_section(
                "governance",
                '<section class="band report-section">'
                "<h2>Уровень поддержки методов</h2>"
                '<div class="metrics">'
                + _metric("Только навигация", support_counts["navigation_only"])
                + _metric("MVP-оценщик", support_counts["mvp_estimator"])
                + _metric("Кандидат на строгую поддержку", support_counts["strict_candidate"])
                + _metric("Строго поддержано", support_counts["strictly_supported"])
                + "</div>"
                '<p class="muted">Уровень поддержки описывает зрелость реализации, а не пригодность метода для конкретного датафрейма. Сейчас ни один метод не заявлен как строго сертифицированный.</p>'
                "</section>",
            ),
            _tabbed_section("data", _input_contract_html(report["input_contract"])),
            _tabbed_section(
                "data",
                '<section id="data" class="band report-section">'
                "<h2>Предполагаемые роли колонок</h2>"
                '<p class="muted">Роли объединяют пользовательский контекст и автоматические гипотезы. Даже явно заданные роли не отключают проверки безопасности.</p>'
                '<div class="role-grid">'
                + "".join(_role_block(title, values) for title, values in role_items)
                + "</div>"
                f'<p class="muted"><strong>Уровень строки:</strong> {escape(str(report["grain_hypothesis"]["label"]))}. '
                f'Источник: {escape(str(report["grain_hypothesis"].get("source", "automatic_inference")))}.</p>'
                + _research_specifications_html(report["research_specifications"])
                + "</section>",
            ),
            _tabbed_section(
                "questions",
                '<section id="questions" class="band report-section">'
                "<h2>Карта исследовательских вопросов</h2>"
                + _research_questions_html(report.get("research_questions") or [])
                + "</section>",
            ),
            _tabbed_section(
                "methods",
                '<section id="methods" class="band report-section">'
                "<h2>Приоритеты методов</h2>"
                '<p class="muted">Легенда статусов: “Рекомендую начать” — самый понятный первый шаг; “После диагностик” — метод похож на подходящий, но требует проверок; “Пока рано” — текущему датафрейму не хватает нужной структуры.</p>'
                '<div class="priority-grid">'
                + _priority_block("Рекомендую начать", report["method_priority"]["start_here"])
                + _priority_block("После диагностик", report["method_priority"]["after_checks"])
                + _priority_block("Пока рано", report["method_priority"]["too_early"])
                + "</div>"
                "</section>",
            ),
            _tabbed_section(
                "methods",
                '<section class="band report-section">'
                "<h2>Матрица безопасности методов</h2>"
                '<p class="muted">Метод может быть остановлен не потому, что он плохой, а потому что текущий датафрейм не содержит нужной структуры: времени, группы сравнения, события, единицы наблюдения или факторов до воздействия.</p>'
                + _safety_matrix_html(report["method_safety_matrix"])
                + _prediction_html(report.get("predictive_uncertainty"), summary=True)
                + (f'<p>Автопрогноз: {escape(report["prediction_search"])}</p>' if report.get("prediction_search") else "")
                + "</section>",
            ),
            _tabbed_section(
                "methods",
                '<section class="band report-section">'
                "<h2>Исследовательские направления</h2>"
                '<div class="check-grid">'
                + "".join(_research_track_html(track) for track in report["research_tracks"])
                + "</div>"
                "</section>",
            ),
            _tabbed_section(
                "pipelines",
                '<section class="band focus-band report-section">'
                "<h2>Исследовательская история: что проверить первым</h2>"
                f'<p class="muted"><strong>Автоматически выбранный старт:</strong> {escape(str(report["micro_study"]["title"]))}</p>'
                + _micro_study_html(report["micro_study"])
                + "</section>",
            ),
            _tabbed_section(
                "pipelines",
                '<section id="pipelines" class="band report-section">'
                "<h2>Готовые исследовательские пайплайны</h2>"
                + _research_pipelines_tabs_html(report["research_pipelines"])
                + "</section>",
            ),
            _tabbed_section(
                "methods",
                '<section class="band report-section">'
                "<h2>Как применить методы</h2>"
                '<div class="method-grid">'
                + "".join(_method_card_html(card) for card in report["method_cards"])
                + "</div>"
                "</section>",
            ),
            _tabbed_section(
                "overview",
                '<section class="band report-section">'
                "<h2>Инсайты</h2>"
                '<div class="insight-grid">'
                + "".join(_insight_html(insight) for insight in report["insights"])
                + "</div>"
                "</section>",
            ),
            _tabbed_section(
                "diagnostics",
                '<section id="diagnostics" class="band report-section">'
                "<h2>Что проверить перед моделированием</h2>"
                '<div class="check-grid">'
                + "".join(_check_item_html(item) for item in report["pre_modeling_checklist"])
                + "</div>"
                "</section>",
            ),
            _tabbed_section(
                "diagnostics",
                '<section class="band report-section">'
                "<h2>Рекомендованный план анализа</h2>"
                '<ol class="steps">'
                + "".join(f"<li>{escape(str(step))}</li>" for step in report["next_steps"])
                + "</ol>"
                "</section>",
            ),
        ]
    )

    if report["associations"]:
        associations_table = (
            '<div class="table-wrap" data-density="compact">'
            '<table class="data-table">'
            "<thead><tr><th>Поля</th><th>Pearson</th><th>Spearman</th><th>N</th><th>Комментарий</th></tr></thead>"
            "<tbody>"
            + "".join(_association_row(item) for item in report["associations"])
            + "</tbody>"
            "</table></div>"
        )
        html.append(
            _tabbed_section(
                "diagnostics",
                '<section class="band report-section">'
                "<h2>Сильные ассоциации</h2>"
                + _compact_details_html(
                    "Таблица ассоциаций",
                    f"Показать {len(report['associations'])} сильных связей",
                    associations_table,
                    open_by_default=len(report["associations"]) <= 8,
                )
                + "</section>",
            )
        )

    columns_table = (
        '<div class="table-wrap" data-density="compact">'
        '<table class="data-table">'
        "<thead><tr><th>Колонка</th><th>Тип</th><th>Роль</th><th>Пропуски</th><th>Уникальных</th><th>Краткая статистика</th></tr></thead>"
        "<tbody>"
        + "".join(_column_row(card) for card in report["columns"])
        + "</tbody>"
        "</table></div>"
    )
    html.extend(
        [
            _tabbed_section(
                "data",
                '<section class="band report-section">'
                "<h2>Колонки</h2>"
                + _compact_details_html(
                    "Профиль колонок",
                    f"Показать {len(report['columns'])} колонок",
                    columns_table,
                    open_by_default=len(report["columns"]) <= 12,
                )
                + "</section>",
            ),
            _tabbed_section("glossary", _glossary_html(report, glossary)),
            _report_tabs_script(),
            "</main>",
            "</body>",
            "</html>",
        ]
    )
    document = "\n".join(html)
    if language.strip().lower() == "en":
        from black_box_revelations_translations import english_html
        return english_html(document, report)
    return document


