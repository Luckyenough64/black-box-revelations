"""HTML-компоненты single-file отчёта Black Box Revelations."""

from __future__ import annotations

import json
import math
import re
from html import escape
from typing import Any

from black_box_revelations_methods import METHOD_LIBRARY_LINKS


def _format_p_value(value: Any) -> str:
    """Форматирует малые p-value без вводящего в заблуждение нуля."""
    if value is None:
        return "нет"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(numeric):
        return "нет"
    if numeric < 0.0001:
        return "< 0.0001"
    return f"{numeric:.4f}".rstrip("0").rstrip(".")


def _result_cell_text(column: Any, value: Any) -> str:
    """Применяет единый формат к p-value во всех таблицах результата."""
    if "p_value" in str(column).lower().replace("-", "_") or str(column) == "p":
        return _format_p_value(value)
    return "" if value is None else str(value)


def _glossary_html(report: dict[str, Any], glossary: list[tuple[tuple[str, ...], str, str]]) -> str:
    """Возвращает определения только для терминов, встречающихся в отчёте."""
    searchable = json.dumps(
        {
            "methods": [item for item in report["methods"] if item.get("status") == "possible"],
            "safety": [
                item for item in report["method_safety_matrix"] if item.get("decision") != "blocked"
            ],
            "method_cards": report["method_cards"],
            "insights": report["insights"],
            "research_pipelines": report["research_pipelines"],
            "micro_study": report["micro_study"],
        },
        ensure_ascii=False,
        default=str,
    ).lower()
    items = [
        (title, definition)
        for triggers, title, definition in glossary
        if any(trigger.lower() in searchable for trigger in triggers)
    ]
    if not items:
        return (
            '<section id="glossary" class="band report-section">'
            "<h2>Словарь терминов</h2>"
            '<p class="muted">В этом отчёте не найдено терминов, требующих отдельного словаря.</p>'
            "</section>"
        )
    cards = "".join(
        '<div class="glossary-item">'
        f'<div class="card-title">{escape(title)}</div>'
        f"<p>{escape(definition)}</p>"
        "</div>"
        for title, definition in items
    )
    return (
        '<section id="glossary" class="band report-section">'
        "<h2>Словарь терминов</h2>"
        '<p class="muted">Короткие определения терминов, которые встретились именно в этом отчёте.</p>'
        f'<div class="glossary-grid">{cards}</div>'
        "</section>"
    )


def _metric(label: str, value: Any) -> str:
    return (
        '<div class="metric">'
        f'<div class="label">{escape(str(label))}</div>'
        f'<div class="value">{escape(str(value))}</div>'
        "</div>"
    )


def _list_html(title: str, items: list[Any]) -> str:
    """Возвращает компактный HTML-список или пустую строку."""
    if not items:
        return ""
    rows = "".join(f"<li>{escape(str(item))}</li>" for item in items)
    return f'<div class="note"><strong>{escape(str(title))}</strong><ul>{rows}</ul></div>'


def _role_block(title: str, values: list[str]) -> str:
    body = ", ".join(values[:8]) if values else "не найдено"
    return (
        '<div class="role-block">'
        f'<div class="role-title">{escape(title)}</div>'
        f'<div class="muted">{escape(body)}</div>'
        "</div>"
    )


def _input_contract_html(input_contract: dict[str, Any]) -> str:
    """Показывает, какой пользовательский контекст реально применён."""
    descriptions = input_contract.get("column_descriptions") or {}
    context = input_contract.get("research_context") or {}
    applied_roles = context.get("applied_roles") or {}
    conflicts = context.get("conflicts") or []
    if not descriptions and context.get("status") == "not_provided":
        return ""
    role_rows = "".join(
        f"<li><strong>{escape(str(role))}:</strong> {escape(str(column))}</li>"
        for role, column in applied_roles.items()
    )
    conflict_rows = "".join(
        f"<li>{escape(str(item.get('reason', item)))}</li>"
        for item in conflicts
    )
    return "".join(
        [
            '<section class="band">',
            "<h2>Контекст пользователя</h2>",
            f'<p class="muted">Описаний колонок: {len(descriptions)}. Пользовательский контекст помогает поставить вопрос, но не отменяет диагностики.</p>',
            f"<ul>{role_rows}</ul>" if role_rows else "",
            f'<div class="warning"><strong>Конфликты контекста:</strong><ul>{conflict_rows}</ul></div>' if conflict_rows else "",
            "</section>",
        ]
    )


def _research_specifications_html(specifications: list[dict[str, Any]]) -> str:
    if not specifications:
        return ""
    items = []
    for specification in specifications:
        status = str(specification.get("status", "alternative_hypothesis"))
        label = (
            "основная автоматическая постановка"
            if status == "primary_for_automatic_calculations"
            else "выбранная альтернативная постановка"
            if status == "selected_alternative"
            else "альтернативная гипотеза"
        )
        reasons = "".join(
            f"<li>{escape(str(reason))}</li>"
            for reason in specification.get("score_reasons", [])[:3]
        )
        items.append(
            '<div class="check-item">'
            f'<div class="card-title">{escape(label)}</div>'
            f'<p><strong>Рейтинг постановки:</strong> {escape(str(specification.get("rank")))}; '
            f'<strong>оценка:</strong> {escape(str(specification.get("score")))}</p>'
            f'<p><strong>Целевая метрика:</strong> {escape(str(specification.get("outcome") or "не определена"))}</p>'
            f'<p><strong>Воздействие:</strong> {escape(str(specification.get("treatment") or "не определено"))}</p>'
            f'<p><strong>Выбрана для расчёта:</strong> {"да" if specification.get("selected_for_calculation") else "нет"}</p>'
            f'<ul>{reasons}</ul>'
            f'<p class="muted">{escape(str(specification.get("caution", "")))}</p>'
            "</div>"
        )
    return (
        '<h3>Возможные постановки исследования</h3>'
        '<div class="check-grid">'
        + "".join(items)
        + "</div>"
    )


def _research_questions_html(questions: list[dict[str, Any]]) -> str:
    if not questions:
        return (
            '<p class="muted">LLM-вопросы не сформированы, но отчёт продолжает работать '
            "в детерминированном режиме: роли, матрица безопасности, пайплайны и "
            "ограничения интерпретации построены без внешней модели. LLM можно "
            "подключить отдельно, если нужен слой свободной генерации идей.</p>"
        )
    labels = {
        "ready": "можно пробовать считать",
        "draft": "сначала диагностики",
        "needs_data": "нужны данные",
        "blocked": "остановлено",
    }
    deterministic_only = all(str(item.get("source", "")).startswith("deterministic") for item in questions)
    mode_note = (
        "Вопросы сформированы в детерминированном режиме: роли, матрица безопасности, пайплайны и ограничения интерпретации построены без внешней модели."
        if deterministic_only
        else "Это слой идей: LLM формулирует вопросы, а расчёты и интерпретации всё равно проходят через матрицу безопасности."
    )
    groups = []
    for status in ("ready", "draft", "needs_data", "blocked"):
        items = [item for item in questions if item.get("status") == status]
        if not items:
            continue
        cards = []
        for item in items[:6]:
            columns = [
                value
                for value in (
                    item.get("outcome"),
                    item.get("treatment"),
                    item.get("time"),
                    item.get("entity"),
                )
                if value
            ]
            missing = item.get("missing_data_needed") or []
            missing_html = "".join(f"<li>{escape(str(value))}</li>" for value in missing[:3])
            llm_trace = item.get("llm_trace") or {}
            safety_trace = item.get("safety_trace") or {}
            question_trace = item.get("question_trace") or {}
            next_data = question_trace.get("what_data_is_needed_next") or missing
            next_data_html = "".join(f"<li>{escape(str(value))}</li>" for value in next_data[:4])
            can_check_now = question_trace.get("what_can_be_checked_now") or item.get("method_gate") or item.get("safety_note") or ""
            candidate_methods = question_trace.get("candidate_methods") or [item.get("method")]
            candidate_methods_text = ", ".join(str(value) for value in candidate_methods if value) or "нужно сопоставить с методом"
            shape_hint = question_trace.get("data_shape_hint") or {}
            minimum_structure = shape_hint.get("minimum_structure") or []
            minimum_structure_html = "".join(f"<li>{escape(_plain_method_text(str(value)))}</li>" for value in minimum_structure[:3])
            trace_payload = {
                "question_trace": question_trace,
                "llm_trace": llm_trace,
                "safety_trace": safety_trace,
            }
            trace_json = escape(json.dumps(trace_payload, ensure_ascii=False, indent=2, default=str))
            cards.append(
                '<div class="check-item">'
                f'<div class="card-title">{escape(str(item.get("question", "")))}</div>'
                f'<p><strong>Методы-кандидаты:</strong> {escape(candidate_methods_text)}</p>'
                f'<p><strong>Колонки:</strong> {escape(", ".join(columns) if columns else "нужно уточнить")}</p>'
                f'<p>{escape(str(item.get("business_value") or ""))}</p>'
                '<div class="question-story">'
                '<div class="card-title">Почему появился этот вопрос</div>'
                f'<p>{escape(str(question_trace.get("what_was_seen") or llm_trace.get("what_llm_saw") or "Навигатор увидел профиль колонок и возможную исследовательскую постановку."))}</p>'
                "</div>"
                '<div class="trace-grid">'
                '<div class="trace-cell">'
                '<strong>Что можно проверить сейчас</strong>'
                f'<p>{escape(_plain_method_text(str(can_check_now)))}</p>'
                "</div>"
                '<div class="trace-cell">'
                '<strong>Что разрешила матрица</strong>'
                f'<p>{escape(str(safety_trace.get("allowed_to_say") or (question_trace.get("safety_decision") or {}).get("allowed_to_say") or item.get("method_gate") or ""))}</p>'
                "</div>"
                '<div class="trace-cell">'
                '<strong>Какой датафрейм нужен дальше</strong>'
                + (f'<ul>{next_data_html}</ul>' if next_data_html else '<p>Подтвердить уровень строки и момент измерения колонок.</p>')
                + "</div>"
                + "</div>"
                + (
                    '<div class="note"><strong>Минимальная структура</strong>'
                    f'<ul>{minimum_structure_html}</ul></div>'
                    if minimum_structure_html
                    else ""
                )
                + f'<p class="muted">{escape(str(item.get("method_gate") or item.get("safety_note") or ""))}</p>'
                + (
                    '<details class="trace-details">'
                    "<summary>Показать технический слой</summary>"
                    f'<pre>{trace_json}</pre>'
                    "</details>"
                )
                + "</div>"
            )
        groups.append(
            '<div class="safety-group">'
            f'<div class="priority-title">{escape(labels[status])} <span class="badge">{len(items)}</span></div>'
            '<div class="check-grid">'
            + "".join(cards)
            + "</div></div>"
        )
    return (
        f'<p class="muted">{escape(mode_note)}</p>'
        + "".join(groups)
    )


def _derived_metric_family_summary(item: dict[str, Any]) -> str:
    metrics = [str(value) for value in item.get("metrics") or []]
    shown = metrics[:8]
    suffix = f" (+ещё {len(metrics) - len(shown)})" if len(metrics) > len(shown) else ""
    return f"{item.get('family_key')}: {', '.join(shown)}{suffix}"


def _priority_block(title: str, items: list[dict[str, str]]) -> str:
    css_class = "start" if title.startswith("Рекомендую") else "early" if title.startswith("Пока") else "checks"
    if not items:
        body = '<p class="muted">нет подходящих методов</p>'
    else:
        body = "<ul>" + "".join(
            f"<li><strong>{escape(item['method'])}</strong><br><span class=\"muted\">{escape(_plain_method_text(item['reason']))}</span></li>"
            for item in items[:5]
        ) + "</ul>"
    return (
        f'<div class="priority-block {css_class}">'
        f'<div class="priority-title">{escape(title)}</div>'
        f"{body}"
        "</div>"
    )


def _safety_matrix_html(items: list[dict[str, Any]]) -> str:
    if not items:
        return '<p class="muted">Матрица безопасности пока не собрана.</p>'
    groups = [
        ("ready", "Можно начинать"),
        ("draft", "Сначала провести проверки"),
        ("blocked", "Пока остановлено"),
    ]
    sections = []
    for decision, title in groups:
        group = sorted(
            [item for item in items if item.get("decision") == decision],
            key=lambda item: str(item.get("method")),
        )
        if not group:
            continue
        sections.append(
            '<div class="safety-group">'
            f'<div class="priority-title">{escape(title)} <span class="badge">{len(group)}</span></div>'
            '<div class="safety-grid">'
            + "".join(_safety_card_html(item) for item in group)
            + "</div></div>"
        )
    return "".join(sections)


def _safety_card_html(item: dict[str, Any]) -> str:
    assumptions = "".join(f"<li>{escape(_plain_method_text(str(value)))}</li>" for value in item.get("assumptions", [])[:3])
    diagnostics = "".join(f"<li>{escape(_plain_method_text(str(value)))}</li>" for value in item.get("diagnostics", [])[:3])
    not_as = "".join(f"<li>{escape(_plain_method_text(str(value)))}</li>" for value in item.get("do_not_interpret_as", [])[:3])
    changes = "".join(f"<li>{escape(_plain_method_text(str(value)))}</li>" for value in item.get("what_would_change_decision", [])[:2])
    columns = item.get("required_columns") or []
    columns_html = ", ".join(escape(str(name)) for name in columns) if columns else "не требуется"
    shape = item.get("data_shape_hint") or {}
    shape_columns = "".join(f"<li>{escape(str(value))}</li>" for value in shape.get("columns", []))
    data_needed = item.get("data_needed") or {}
    next_steps = "".join(
        f"<li>{escape(_plain_method_text(str(value)))}</li>"
        for value in data_needed.get("next_dataframe_steps", [])[:4]
    )
    found_columns = data_needed.get("current_columns_found") or []
    found_columns_html = ", ".join(escape(str(name)) for name in found_columns) if found_columns else "пока не найдено"
    example_callout = _data_shape_example_callout(str(item.get("method", "")))
    shape_html = (
        '<div class="data-shape-hint">'
        '<div class="card-title">Какой датафрейм нужен</div>'
        f'<p><strong>Уровень строки:</strong> {escape(str(shape.get("grain", "нужно уточнить единицу анализа")))}</p>'
        f'<ul>{shape_columns}</ul>'
        f'<p class="muted"><strong>Пример колонок:</strong> {escape(str(shape.get("example", "entity_id, period, exposure_flag, target_metric")))}</p>'
        f'<p class="muted"><strong>Что уже похоже на нужные поля:</strong> {found_columns_html}</p>'
        '<div class="note">'
        '<strong>Что добавить или подтвердить</strong>'
        f'<ul>{next_steps}</ul>'
        "</div>"
        f"{example_callout}"
        "</div>"
    )
    support = str(item.get("calculation_support", "recognized_only"))
    support_label = {
        "full": "расчёт поддержан",
        "partial": "частичная расчётная поддержка",
        "recognized_only": "только распознавание дизайна",
    }.get(support, support)
    gates_html = _decision_gates_html((item.get("method_contract") or {}).get("decision_gates") or [])
    return (
        '<details class="safety-card">'
        "<summary>"
        '<div class="method-meta">'
        f'<span class="card-title">{escape(str(item.get("method", "Метод")))}</span>'
        f'{_decision_badge(str(item.get("decision", "draft")))}'
        "</div>"
        f'<p>{escape(_plain_method_text(str(item.get("why", ""))))}</p>'
        "</summary>"
        f'<p class="muted"><strong>Нужные поля:</strong> {columns_html}</p>'
        f'<p class="muted"><strong>Расчётная поддержка:</strong> {escape(support_label)}</p>'
        f"{shape_html}"
        '<div class="safety-columns">'
        '<div><strong>Предпосылки</strong><ul>' + assumptions + "</ul></div>"
        '<div><strong>Диагностика</strong><ul>' + diagnostics + "</ul></div>"
        '<div><strong>Не читать как</strong><ul>' + not_as + "</ul></div>"
        '<div><strong>Что изменит решение</strong><ul>' + changes + "</ul></div>"
        "</div>"
        f"{gates_html}"
        "</details>"
    )


def _data_shape_example_callout(method: str) -> str:
    """Связывает метод в HTML с публичным шаблоном датафрейма."""
    example_by_method = {
        "A/B Test": "ab_test",
        "Difference in Differences": "difference_in_differences",
        "TWFE": "difference_in_differences",
        "Kaplan-Meier": "survival_km_cox",
        "Cox Proportional Hazards": "survival_km_cox",
        "Propensity Score Matching": "propensity_matching",
        "IPTW": "propensity_matching",
        "Doubly Robust Estimator": "propensity_matching",
        "Instrumental Variables": "instrumental_variables",
        "Regression Discontinuity": "regression_discontinuity",
        "Synthetic Control": "synthetic_control",
    }
    example_name = example_by_method.get(method)
    if not example_name:
        return ""
    command = f'make_example_dataframe("{example_name}")'
    return (
        '<div class="shape-example-callout">'
        '<strong>Шаблон для старта</strong>'
        f'<p>Откройте <code>DATA_SHAPE_EXAMPLES.md</code> или создайте пример: <code>{escape(command)}</code>.</p>'
        "</div>"
    )


def _decision_badge(decision: str) -> str:
    labels = {
        "ready": "можно начинать",
        "draft": "дизайн распознан, нужны диагностики",
        "blocked": "пока нельзя",
    }
    css_class = decision if decision in {"ready", "draft", "blocked"} else "draft"
    return f'<span class="badge {css_class}">{escape(labels.get(decision, decision))}</span>'


def _plain_method_text(text: str) -> str:
    """Смягчает англицизмы в карточках safety matrix, не меняя имена методов."""
    replacements = {
        "pre-trends": "динамика до события",
        "pre-trend": "тренд до события",
        "event-study": "график эффекта вокруг события",
        "first stage": "проверка, что инструмент действительно связан с фактором сравнения",
        "exclusion restriction": "допущение: инструмент влияет на результат только через изучаемый фактор",
        "assignment rule": "правило назначения",
        "eligibility": "право попасть в изучаемую группу",
        "distance": "расстояние до правила/порога",
        "proportional hazards": "стабильное соотношение рисков во времени",
        "time-varying effects": "эффекты, меняющиеся со временем",
        "density test": "проверка, нет ли подозрительного скопления около порога",
        "bandwidth sensitivity": "проверка чувствительности к ширине окна около порога",
        "donor pool": "пул похожих незатронутых объектов",
        "pre-period": "период до события",
        "pre-treatment": "до изучаемого фактора",
        "post-treatment": "измеренные после изучаемого фактора",
        "overlap": "пересечение похожих объектов в группах",
        "overdispersion": "избыток дисперсии",
        "matching": "подбор похожих объектов",
        "propensity score": "вероятность попасть в изучаемую группу",
        "hazard": "риск наступления события",
        "cutoff": "порог",
    }
    result = text
    for source, target in replacements.items():
        result = result.replace(source, target)
    word_replacements = {
        "outcome": "целевая метрика",
        "treatment": "фактор сравнения",
        "treated": "изучаемая группа",
        "control": "группа сравнения",
        "controls": "факторы сравнения",
        "entity": "единица наблюдения",
        "grain": "уровень строки",
        "baseline": "базовый уровень",
        "preflight": "предварительная проверка",
        "draft": "черновик",
        "blocked": "остановлено",
        "ready": "готово к расчёту",
    }
    for source, target in word_replacements.items():
        result = re.sub(rf"\b{re.escape(source)}\b", target, result, flags=re.IGNORECASE)
    return result


def _bar_chart(title: str, items: list[dict[str, Any]], *, suffix: str) -> str:
    if not items:
        return (
            '<div class="chart-card">'
            f'<div class="card-title">{escape(title)}</div>'
            '<p class="muted">нет данных для графика</p>'
            "</div>"
        )
    numeric_items = []
    for item in items[:8]:
        try:
            value = float(item["value"])
        except (TypeError, ValueError):
            continue
        numeric_items.append({"label": str(item["label"]), "value": value})
    if not numeric_items:
        return (
            '<div class="chart-card">'
            f'<div class="card-title">{escape(title)}</div>'
            '<p class="muted">нет числовых значений для графика</p>'
            "</div>"
        )
    values = [item["value"] for item in numeric_items]
    max_value = max(values) or 1.0
    min_value = min(values)
    relative_spread = 0.0 if max_value == 0 else abs(max_value - min_value) / abs(max_value)
    if len(numeric_items) >= 3 and relative_spread < 0.18:
        return _ranked_value_chart(title, numeric_items, suffix=suffix)
    rows = []
    for item in numeric_items:
        value = float(item["value"])
        width = max(2.0, min(100.0, value / max_value * 100))
        rows.append(
            '<div class="bar-row">'
            f'<div>{escape(str(item["label"]))}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width: {width:.1f}%"></div></div>'
            f'<div>{escape(_format_chart_value(value, suffix))}</div>'
            "</div>"
        )
    return (
        '<div class="chart-card">'
        f'<div class="card-title">{escape(title)}</div>'
        + "".join(rows)
        + "</div>"
    )


def _ranked_value_chart(title: str, items: list[dict[str, Any]], *, suffix: str) -> str:
    """Показывает близкие значения как рейтинг, когда полосы визуально почти одинаковы."""
    ordered = sorted(items, key=lambda item: float(item["value"]), reverse=True)
    best = float(ordered[0]["value"]) if ordered else 0.0
    rows = []
    for rank, item in enumerate(ordered, start=1):
        value = float(item["value"])
        delta = value - best
        delta_text = "лидер" if rank == 1 else f"{delta:+.3g}{suffix} к лидеру"
        rows.append(
            '<div class="rank-row">'
            f'<div class="rank-index">{rank}</div>'
            f'<div class="rank-label">{escape(str(item["label"]))}</div>'
            f'<div class="rank-value">{escape(_format_chart_value(value, suffix))}</div>'
            f'<div class="rank-delta">{escape(delta_text)}</div>'
            "</div>"
        )
    return (
        '<div class="chart-card ranked-chart">'
        f'<div class="card-title">{escape(title)}</div>'
        '<p class="muted">Значения очень близки: рейтинг читается лучше, чем почти одинаковые полосы.</p>'
        '<div class="rank-table">'
        + "".join(rows)
        + "</div></div>"
    )


def _format_chart_value(value: float, suffix: str) -> str:
    if value.is_integer():
        return f"{int(value)}{suffix}"
    absolute = abs(value)
    if absolute < 1:
        formatted = f"{value:.3f}".rstrip("0").rstrip(".")
    elif absolute < 10:
        formatted = f"{value:.3g}"
    else:
        formatted = f"{value:.1f}"
    return f"{formatted}{suffix}"


def _interval_chart_html(rows: list[dict[str, Any]]) -> str:
    """Рисует компактный interval plot для строк с estimate/coef и доверительным интервалом."""
    prepared: list[dict[str, Any]] = []
    for row in rows:
        estimate = row.get("estimate", row.get("coef", row.get("mean")))
        low = row.get("ci_low")
        high = row.get("ci_high")
        if estimate is None or low is None or high is None:
            continue
        try:
            estimate_float = float(estimate)
            low_float = float(low)
            high_float = float(high)
        except (TypeError, ValueError):
            continue
        if low_float > high_float:
            continue
        label = row.get("term") or row.get("metric") or row.get("group") or row.get("segment") or "оценка"
        prepared.append(
            {
                "label": str(label),
                "estimate": estimate_float,
                "low": low_float,
                "high": high_float,
            }
        )
    if not prepared:
        return ""
    prepared = prepared[:8]
    compact_svg = _interval_svg(prepared, width=720, left=190, right=34, top=30, row_height=38, font_size=13)
    expanded_svg = _interval_svg(prepared, width=1180, left=260, right=180, top=42, row_height=54, font_size=18)
    return (
        '<div class="chart-card interval-card">'
        '<div class="card-title">Оценка и интервал</div>'
        '<p class="muted">Интервал показывает неопределённость оценки. На очень больших выборках интервалы могут выглядеть почти точечными, поэтому ниже есть крупная версия графика.</p>'
        '<div class="interval-chart">'
        f'{compact_svg}'
        "</div>"
        '<details class="chart-expanded">'
        '<summary>Открыть крупный график</summary>'
        '<div class="interval-chart interval-chart-large">'
        f'{expanded_svg}'
        "</div>"
        "</details>"
        "</div>"
    )


def _interval_svg(
    prepared: list[dict[str, Any]],
    *,
    width: int,
    left: int,
    right: int,
    top: int,
    row_height: int,
    font_size: int,
) -> str:
    """Возвращает SVG interval plot с параметрами размера."""
    values = []
    for item in prepared:
        values.extend([float(item["low"]), float(item["high"]), float(item["estimate"])])
    minimum = min(values)
    maximum = max(values)
    if minimum == maximum:
        minimum -= 1.0
        maximum += 1.0
    include_zero = minimum <= 0.0 <= maximum
    height = top + row_height * len(prepared) + 42

    def x_coord(value: float) -> float:
        span = maximum - minimum
        return left + (value - minimum) / span * (width - left - right)

    elements = [
        f'<line class="interval-axis" x1="{left}" y1="{height - 24}" x2="{width - right}" y2="{height - 24}"/>',
    ]
    if include_zero:
        zero_x = x_coord(0.0)
        elements.append(f'<line class="interval-zero" x1="{zero_x:.1f}" y1="16" x2="{zero_x:.1f}" y2="{height - 24}"/>')
    for index, item in enumerate(prepared):
        y = top + index * row_height
        low_x = x_coord(float(item["low"]))
        high_x = x_coord(float(item["high"]))
        estimate_x = x_coord(float(item["estimate"]))
        label = escape(item["label"])
        estimate_label = escape(f"{item['estimate']:.3g} [{item['low']:.3g}; {item['high']:.3g}]")
        elements.extend(
            [
                f'<text x="8" y="{y + 5}" font-size="{font_size}" fill="#17202a">{label}</text>',
                f'<line class="interval-line" x1="{low_x:.1f}" y1="{y}" x2="{high_x:.1f}" y2="{y}"/>',
                f'<circle class="interval-dot" cx="{estimate_x:.1f}" cy="{y}" r="{max(4, font_size // 3)}"/>',
                f'<text x="{width - right}" y="{y + 5}" text-anchor="end" font-size="{max(12, font_size - 2)}" fill="#637083">{estimate_label}</text>',
            ]
        )
    return f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Оценки и доверительные интервалы">{"".join(elements)}</svg>'


def _micro_study_html(study: dict[str, Any]) -> str:
    read_items = "".join(f"<li>{escape(str(item))}</li>" for item in study.get("read_result", []))
    stop_items = "".join(f"<li>{escape(str(item))}</li>" for item in study.get("stop_if", []))
    story_html = ""
    if study.get("story_title"):
        story_html = (
            '<div class="section-kicker">Исследовательская история</div>'
            '<div class="story-grid">'
            '<div class="story-card story-wide">'
            f'<div class="card-title">{escape(str(study.get("story_title")))}</div>'
            f'<p><strong>Наблюдение:</strong> {escape(str(study.get("observation", "")))}</p>'
            f'<p><strong>Гипотеза:</strong> {escape(str(study.get("hypothesis", "")))}</p>'
            "</div>"
            '<div class="story-card">'
            '<div class="card-title">Зачем это важно</div>'
            f'<p>{escape(str(study.get("why_it_matters", "")))}</p>'
            "</div>"
            '<div class="story-card">'
            '<div class="card-title">Что проверить сейчас</div>'
            f'<p>{escape(str(study.get("run_now", "")))}</p>'
            "</div>"
            '<div class="story-card">'
            '<div class="card-title">Как читать</div>'
            f'<p>{escape(str(study.get("interpretation", "")))}</p>'
            "</div>"
            '<div class="story-card stop-line">'
            '<div class="card-title">Стоп-линия</div>'
            f'<p>{escape(str(study.get("stop_line", "")))}</p>'
            "</div>"
            '<div class="story-card story-wide next-dataframe">'
            '<div class="card-title">Следующий датафрейм</div>'
            f'<p>{escape(str(study.get("next_dataframe", "")))}</p>'
            "</div>"
            "</div>"
        )
    code_html = _compact_details_html(
        "Код для ноутбука",
        "Показать код микро-исследования",
        f'<pre class="code-block"><code>{escape(str(study.get("code", "")))}</code></pre>',
        open_by_default=False,
    )
    return (
        f"{story_html}"
        f'<p><strong>Вопрос:</strong> {escape(str(study.get("question", "")))}</p>'
        f'<p>{escape(str(study.get("why", "")))}</p>'
        f"{code_html}"
        '<div class="role-grid">'
        '<div class="check-item">'
        '<div class="card-title">Как читать результат</div>'
        f"<ul>{read_items}</ul>"
        "</div>"
        '<div class="check-item">'
        '<div class="card-title">Когда остановиться</div>'
        f"<ul>{stop_items}</ul>"
        "</div>"
        "</div>"
        f'{_method_links_html(str(study.get("method", "")))}'
    )


def _research_pipelines_tabs_html(pipelines: list[dict[str, Any]]) -> str:
    if not pipelines:
        return '<p class="muted">Пока не удалось собрать готовый пайплайн: не хватает числовой целевой метрики или группы сравнения.</p>'
    inputs = []
    labels = []
    panels = []
    featured = sorted(
        [pipeline for pipeline in pipelines if pipeline.get("featured_in_html")],
        key=lambda pipeline: int(pipeline.get("featured_rank") or 999),
    )[:3]
    if not featured:
        featured = sorted(
            pipelines,
            key=lambda pipeline: (
                {"ready": 0, "draft": 1, "stopped": 2}.get(str(pipeline.get("status")), 3),
                -float(pipeline.get("score") or 0),
            ),
        )[:3]
    for index, pipeline in enumerate(featured, start=1):
        checked = " checked" if index == 1 else ""
        tab_id = f"pipeline-tab-{index}"
        inputs.append(f'<input type="radio" name="pipeline-tabs" id="{tab_id}"{checked}>')
        labels.append(f'<label for="{tab_id}">{escape(str(pipeline["title"]))}</label>')
        panels.append(f'<div class="tab-panel">{_pipeline_html(pipeline)}</div>')
    return (
        '<div class="tabs">'
        + "".join(inputs)
        + '<div class="tab-labels">'
        + "".join(labels)
        + "</div>"
        + '<div class="tab-panels">'
        + "".join(panels)
        + "</div></div>"
    )


def _pipeline_html(pipeline: dict[str, Any]) -> str:
    metrics = pipeline.get("metrics") or {}
    metric_html = _pipeline_metrics_html(metrics)
    read_html = "".join(f"<li>{escape(str(item))}</li>" for item in pipeline.get("how_to_read", []))
    caution_html = "".join(f"<li>{escape(str(item))}</li>" for item in pipeline.get("cautions", []))
    reasons_html = "".join(f"<li>{escape(str(item))}</li>" for item in pipeline.get("score_reasons", []))
    do_not_claim_html = "".join(f"<li>{escape(str(item))}</li>" for item in pipeline.get("do_not_claim", []))
    uncertainty = pipeline.get("uncertainty") or {}
    uncertainty_text = str(uncertainty.get("method", "не рассчитана"))
    next_uncertainty_step = str(pipeline.get("next_uncertainty_step", ""))
    publication = pipeline.get("result_publication") or {}
    publication_label = {
        "published": "результат опубликован",
        "shown_with_caveats": "черновой результат показан с оговорками",
        "restricted": "результат требует осторожной интерпретации",
        "hidden": "численный результат скрыт",
    }.get(str(publication.get("status", "")), "статус публикации не определён")
    interpretation_scope = str(publication.get("interpretation_scope", ""))
    interpretation_scope_html = (
        f'<p class="muted"><strong>Граница интерпретации:</strong> {escape(interpretation_scope)}</p>'
        if interpretation_scope
        else ""
    )
    interpretation = pipeline.get("interpretation") or {}
    allowed_html = "".join(
        f"<li>{escape(str(item))}</li>"
        for item in interpretation.get("allowed_conclusions", [])
    )
    forbidden_html = "".join(
        f"<li>{escape(str(item))}</li>"
        for item in interpretation.get("forbidden_conclusions", [])
    )
    next_decision_html = "".join(
        f"<li>{escape(str(item))}</li>"
        for item in interpretation.get("next_decision_steps", [])
    )
    blocking_details_html = _blocking_reason_details_html(pipeline.get("blocking_reason_details") or [])
    calculation_status = str(pipeline.get("calculation_status", pipeline.get("status", "draft")))
    calculation_label = {
        "ready": "расчёт выполнен",
        "draft": "черновой расчёт выполнен",
        "stopped": "расчёт остановлен",
    }.get(calculation_status, calculation_status)
    specification = pipeline.get("specification") or {}
    research_specification = pipeline.get("research_specification") or {}
    specification_text = (
        f"Целевая метрика: {specification.get('outcome') or 'не определена'}; "
        f"Воздействие: {specification.get('exposure') or 'не требуется'}; "
        f"Предварительная проверка: {'пройдена' if specification.get('preflight_passed') else 'остановлена'}."
    )
    chart = _bar_chart("Быстрое сравнение", pipeline.get("chart") or [], suffix="")
    interval_chart = _interval_chart_html(pipeline.get("result_table") or [])
    gates_html = _decision_gates_html((pipeline.get("method_contract") or {}).get("decision_gates") or [])
    code_html = _compact_details_html(
        "Код пайплайна",
        "Показать код для воспроизведения",
        f'<pre class="code-block"><code>{escape(str(pipeline.get("code", "")))}</code></pre>',
        open_by_default=False,
    )
    return (
        '<div class="method-meta">'
        f'{_pipeline_status_badge(str(pipeline.get("status", "draft")))}'
        f'{_claim_badge(str(pipeline.get("claim_type", "descriptive")))}'
        f'<span class="badge">{escape(calculation_label)}</span>'
        f'<span class="badge">оценка готовности: {escape(str(pipeline.get("score", "нет")))}</span>'
        "</div>"
        f'<p><strong>Вопрос:</strong> {escape(str(pipeline.get("question", "")))}</p>'
        f'<p class="muted"><strong>Постановка:</strong> #{escape(str(research_specification.get("rank", "?")))}; '
        f'целевая метрика {escape(str(research_specification.get("outcome") or specification.get("outcome") or "не определена"))}; '
        f'воздействие {escape(str(research_specification.get("treatment") or specification.get("exposure") or "не определено"))}.</p>'
        f'<p class="muted"><strong>Спецификация:</strong> {escape(specification_text)}</p>'
        '<div class="check-item">'
        '<div class="card-title">Что можно заключить</div>'
        f'<p><strong>Публикация результата:</strong> {escape(publication_label)}</p>'
        f'{interpretation_scope_html}'
        f'<p><strong>Неопределённость:</strong> {escape(uncertainty_text)}</p>'
        f'<p><strong>Практическая значимость:</strong> {escape(str(pipeline.get("practical_significance", "")))}</p>'
        f'<ul>{do_not_claim_html}</ul>'
        + (f'<p class="muted"><strong>Следующий шаг для прогноза:</strong> {escape(next_uncertainty_step)}</p>' if next_uncertainty_step else "")
        + "</div>"
        '<div class="check-grid">'
        '<div class="check-item">'
        '<div class="card-title">Что вычислено</div>'
        f'<p>{escape(str(interpretation.get("computed_result", "")))}</p>'
        "</div>"
        '<div class="check-item">'
        '<div class="card-title">Что допустимо заключить</div>'
        f'<ul>{allowed_html}</ul>'
        "</div>"
        '<div class="check-item">'
        '<div class="card-title">Что запрещено заключать</div>'
        f'<ul>{forbidden_html}</ul>'
        "</div>"
        '<div class="check-item">'
        '<div class="card-title">Что изменит решение</div>'
        f'<ul>{next_decision_html}</ul>'
        "</div>"
        "</div>"
        f"{blocking_details_html}"
        f"{gates_html}"
        f"{metric_html}"
        '<div class="pipeline-layout">'
        '<div>'
        f'{_result_table_html(pipeline.get("result_table") or [])}'
        f"{code_html}"
        "</div>"
        '<div>'
        f"{interval_chart}"
        f"{chart}"
        '<div class="check-item" style="margin-top: 12px;">'
        '<div class="card-title">Почему такой рейтинг</div>'
        f"<ul>{reasons_html}</ul>"
        "</div>"
        '<div class="check-item">'
        '<div class="card-title">Как читать</div>'
        f"<ul>{read_html}</ul>"
        "</div>"
        '<div class="check-item" style="margin-top: 12px;">'
        '<div class="card-title">Осторожно</div>'
        f"<ul>{caution_html}</ul>"
        "</div>"
        f'{_method_links_html(str(pipeline.get("method", "")))}'
        "</div>"
        "</div>"
    )


def _blocking_reason_details_html(details: list[dict[str, Any]]) -> str:
    if not details:
        return ""
    rows = [
        {
            "код": item.get("code", ""),
            "категория": item.get("category", ""),
            "причина": item.get("message", ""),
            "как исправить": item.get("resolution", ""),
        }
        for item in details
    ]
    return (
        '<div class="check-item">'
        '<div class="card-title">Машиночитаемые причины остановки</div>'
        f'{_result_table_html(rows)}'
        "</div>"
    )


def _pipeline_metrics_html(metrics: dict[str, Any]) -> str:
    """Показывает скалярные метрики компактно, а диагностики — отдельными блоками."""
    scalar_items = []
    diagnostic_items = []
    for key, value in metrics.items():
        if key == "coefficient_audit":
            continue
        label = "Отбор строк и агрегация" if key == "row_flow" else escape(_metric_label(str(key)))
        if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            diagnostic_items.append(
                '<div class="check-item">'
                f'<div class="card-title">Диагностика: {label}</div>'
                f'{_result_table_html(value)}'
                "</div>"
            )
            continue
        if not isinstance(value, dict):
            scalar_items.append(
                f'<div class="mini-metric"><strong>{label}</strong>: {escape(_result_cell_text(key, value))}</div>'
            )
            continue
        diagnostic_scalars = []
        diagnostic_tables = []
        for nested_key, nested_value in value.items():
            nested_label = escape(_metric_label(str(nested_key)))
            if isinstance(nested_value, list) and nested_value and all(isinstance(item, dict) for item in nested_value):
                diagnostic_tables.append(_result_table_html(nested_value))
            elif isinstance(nested_value, list) and nested_value and all(isinstance(item, str) for item in nested_value):
                diagnostic_tables.append(
                    "<ul>" + "".join(f"<li>{escape(item)}</li>" for item in nested_value) + "</ul>"
                )
            elif not isinstance(nested_value, (dict, list)):
                diagnostic_scalars.append(
                    f'<div class="mini-metric"><strong>{nested_label}</strong>: {escape(_result_cell_text(nested_key, nested_value))}</div>'
                )
        diagnostic_items.append(
            '<div class="check-item">'
            f'<div class="card-title">Диагностика: {label}</div>'
            f'<div class="mini-metrics">{"".join(diagnostic_scalars)}</div>'
            f'{"".join(diagnostic_tables)}'
            "</div>"
        )
    scalar_html = f'<div class="mini-metrics">{"".join(scalar_items)}</div>' if scalar_items else ""
    diagnostics_html = f'<div class="check-grid">{"".join(diagnostic_items)}</div>' if diagnostic_items else ""
    return scalar_html + diagnostics_html


def _decision_gates_html(gates: list[dict[str, Any]]) -> str:
    if not gates:
        return ""
    labels = {
        "passed": "пройдено",
        "warning": "нужна проверка",
        "failed": "остановлено",
        "not_applicable": "не применяется",
    }
    items = []
    for gate in gates:
        status = str(gate.get("status", "warning"))
        resolution = str(gate.get("resolution", ""))
        items.append(
            '<li>'
            f'<strong>{escape(str(gate.get("title", gate.get("code", "Проверка"))))}</strong>: '
            f'{escape(labels.get(status, status))}'
            + (f'<br><span class="muted">{escape(resolution)}</span>' if resolution else "")
            + "</li>"
        )
    return (
        '<div class="check-item">'
        '<div class="card-title">Ворота принятия решения</div>'
        f'<ol class="steps">{"".join(items)}</ol>'
        "</div>"
    )


def _result_table_html(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return '<p class="muted">Нет табличного результата.</p>'
    columns = list(dict.fromkeys(key for row in rows for key in row))
    min_width = _result_table_min_width(columns)
    table_html = (
        f'<div class="table-wrap" data-density="compact" data-row-count="{len(rows)}" data-column-count="{len(columns)}">'
        f'<table class="result-table" style="--table-min-width: {min_width}px;">'
        "<thead><tr>"
        + "".join(f"<th>{escape(_metric_label(str(column)))}</th>" for column in columns)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join(
                f"<td>{escape(_result_cell_text(column, row.get(column)))}</td>"
                for column in columns
            )
            + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )
    if len(rows) <= 10 and len(columns) <= 8:
        return table_html
    return _compact_details_html(
        "Таблица результата",
        f"Показать таблицу: {len(rows)} строк, {len(columns)} колонок",
        table_html,
        open_by_default=False,
    )


def _compact_details_html(
    title: str,
    summary: str,
    body_html: str,
    *,
    open_by_default: bool,
) -> str:
    """Сворачивает тяжёлый блок, не удаляя его из отчёта."""
    opened = " open" if open_by_default else ""
    return (
        f'<details class="compact-details"{opened}>'
        f'<summary><span>{escape(title)}</span><strong>{escape(summary)}</strong></summary>'
        f'<div class="compact-details-body">{body_html}</div>'
        "</details>"
    )


def _result_table_min_width(columns: list[Any]) -> int:
    """Подбирает минимальную ширину таблицы, чтобы много колонок не сжимались в кашу."""
    labelled = [_metric_label(str(column)) for column in columns]
    base = 180 * len(labelled)
    long_header_bonus = sum(max(0, min(len(label), 42) - 18) * 4 for label in labelled)
    return max(720, min(2400, base + long_header_bonus))


def _method_links_html(method: str) -> str:
    links = METHOD_LIBRARY_LINKS.get(method, [])
    if not links:
        return ""
    return (
        '<div class="links">'
        + "".join(
            f'<a href="{escape(url)}" target="_blank" rel="noreferrer">{escape(label)}</a>'
            for label, url in links
        )
        + "</div>"
    )


def _method_card_html(card: dict[str, Any]) -> str:
    checks = card.get("pre_checks") or []
    diagnostics = card.get("diagnostics") or []
    checks_html = "".join(f"<li>{escape(_plain_method_text(str(item)))}</li>" for item in checks[:5])
    diagnostics_html = "".join(f"<li>{escape(_plain_method_text(str(item)))}</li>" for item in diagnostics[:5])
    claim_type = str(card.get("claim_type", "descriptive"))
    links_html = _method_links_html(str(card.get("method", "")))
    return (
        '<article class="method-card">'
        f'<div class="card-title">{escape(str(card.get("method", "Метод")))}</div>'
        '<div class="method-meta">'
        f'{_claim_badge(claim_type)}'
        f'<span class="badge">{escape(str(card.get("priority", "после диагностик")))}</span>'
        "</div>"
        f'<p><strong>Вопрос:</strong> {escape(_plain_method_text(str(card.get("research_question", ""))))}</p>'
        f'<p>{escape(_plain_method_text(str(card.get("example", ""))))}</p>'
        f'<p><strong>Зачем:</strong> {escape(_plain_method_text(str(card.get("why", ""))))}</p>'
        f'<p><strong>Что даст:</strong> {escape(_plain_method_text(str(card.get("what_it_gives", ""))))}</p>'
        f'<p><strong>Ограничения:</strong> {escape(_plain_method_text(str(card.get("limitations", ""))))}</p>'
        f'<p><strong>Диагностика:</strong></p><ul>{diagnostics_html}</ul>'
        f"<ul>{checks_html}</ul>"
        f"{links_html}"
        "</article>"
    )


def _research_track_html(track: dict[str, Any]) -> str:
    return (
        '<div class="check-item">'
        f'<div class="card-title">{escape(str(track.get("outcome", "Целевая метрика")))}</div>'
        f'<p>{escape(str(track.get("question", "")))}</p>'
        f'<p class="muted"><strong>Тип:</strong> {escape(str(track.get("family", "unknown")))}</p>'
        f'<p class="muted"><strong>Первая подходящая модель:</strong> {escape(str(track.get("recommended_model", "не определена")))}</p>'
        "</div>"
    )


def _insight_html(insight: dict[str, Any]) -> str:
    claim_type = str(insight.get("claim_type", "descriptive"))
    evidence_status = str(insight.get("evidence_status", "hypothesis_without_direct_evidence"))
    evidence_label = (
        "связано с вычисленным свидетельством"
        if evidence_status == "linked_to_computed_evidence"
        else "гипотеза без прямой вычисленной привязки"
    )
    return (
        '<article class="insight-card">'
        f'<div class="method-meta">{_claim_badge(claim_type)}<span class="badge">{escape(evidence_label)}</span></div>'
        f'<div class="card-title">{escape(str(insight.get("title", "Инсайт")))}</div>'
        f'<p>{escape(str(insight.get("body", "")))}</p>'
        f'<p class="muted"><strong>Осторожно:</strong> {escape(str(insight.get("caution", "")))}</p>'
        "</article>"
    )


def _check_item_html(item: dict[str, str]) -> str:
    return (
        '<div class="check-item">'
        f'<div class="card-title">{escape(str(item["title"]))}</div>'
        f'<p>{escape(str(item["body"]))}</p>'
        "</div>"
    )


def _claim_badge(claim_type: str) -> str:
    css_class = {
        "causal candidate": "causal",
        "descriptive": "descriptive",
        "predictive": "predictive",
        "unsupported": "unsupported",
    }.get(claim_type, "descriptive")
    label = {
        "causal candidate": "кандидат на причинный вывод",
        "descriptive": "описательный",
        "predictive": "предиктивный",
        "unsupported": "неподтверждено",
    }.get(claim_type, claim_type)
    return f'<span class="badge {css_class}">{escape(label)}</span>'


def _metric_label(key: str) -> str:
    labels = {
        "outcome": "целевая метрика",
        "treatment": "воздействие",
        "entity": "единица наблюдения",
        "time": "время",
        "predictors": "объясняющие признаки",
        "fit_backend": "движок расчёта",
        "coefficient_scale": "масштаб коэффициента",
        "converged": "сходимость",
        "baseline_accuracy": "точность простой модели",
        "baseline_mae": "MAE простой модели",
        "weak_overlap": "факторы со слабым пересечением групп",
        "max_smd": "максимальный SMD",
        "events": "события",
        "censored": "цензурированные наблюдения",
        "duration": "время до события",
        "term": "параметр",
        "coef": "коэффициент",
        "coef_standardized": "стандартизированный коэффициент",
        "std_error": "стандартная ошибка",
        "p_value": "p-value",
        "ci_low": "нижняя граница интервала",
        "ci_high": "верхняя граница интервала",
        "interpretation": "интерпретация",
        "control": "фактор сравнения",
        "treated_mean": "среднее группы воздействия",
        "control_mean": "среднее группы сравнения",
        "overlap": "пересечение групп",
        "treated": "группа воздействия",
        "left_group": "первая группа",
        "right_group": "вторая группа",
        "difference": "разница",
        "standardized_effect": "стандартизированный размер различия",
        "relative_difference": "относительная разница",
        "inference_method": "метод статистического вывода",
        "outcome_missingness": "пропуски результата по группам",
        "mde": "минимальный обнаруживаемый эффект",
        "certification": "сертификационный паспорт A/B",
        "support_level": "уровень поддержки",
        "external_assumptions": "внешние предпосылки",
        "failed_gates": "проваленные ворота",
        "warning_gates": "ворота с предупреждением",
        "absolute_effect": "абсолютный MDE",
        "relative_effect": "относительный MDE",
        "target_power": "целевая мощность",
        "group": "группа",
        "mean": "среднее",
        "survival": "вероятность не встретить событие",
        "at_risk": "под риском",
    }
    return labels.get(key, key.replace("_", " "))


def _pipeline_status_badge(status: str) -> str:
    labels = {
        "ready": "можно интерпретировать в заявленных границах",
        "draft": "дизайн распознан: нужны обязательные диагностики",
        "stopped": "остановлено навигатором",
        "manual": "нужен ручной выбор",
    }
    css_class = status if status in {"ready", "draft", "stopped"} else "draft"
    return f'<span class="badge {css_class}">{escape(labels.get(status, status))}</span>'


def _association_row(item: dict[str, Any]) -> str:
    return (
        "<tr>"
        f"<td>{escape(', '.join(item['columns']))}</td>"
        f"<td>{escape(str(item['pearson']))}</td>"
        f"<td>{escape(str(item['spearman']))}</td>"
        f"<td>{escape(str(item['n']))}</td>"
        f"<td>{escape(str(item['risk_note']))}</td>"
        "</tr>"
    )


def _column_row(card: dict[str, Any]) -> str:
    stats = card.get("stats") or {}
    stats_text = ", ".join(f"{key}: {value}" for key, value in stats.items() if value is not None)
    return (
        "<tr>"
        f"<td>{escape(str(card['name']))}</td>"
        f"<td>{escape(str(card['dtype']))}</td>"
        f"<td>{escape(str(card['kind']))}</td>"
        f"<td>{escape(str(card['missing_rate']))}</td>"
        f"<td>{escape(str(card['unique']))}</td>"
        f"<td>{escape(stats_text or '—')}</td>"
        "</tr>"
    )
