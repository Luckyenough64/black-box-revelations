"""Планирование исследовательского маршрута для Black Box Revelations.

Модуль превращает safety matrix и роли колонок в понятный порядок действий:
с чего начать, что запускать после диагностик, что пока рано, и какие проверки
сделать перед моделированием. Здесь нет расчёта моделей и нет HTML-разметки.
"""

from __future__ import annotations

from typing import Any

from black_box_revelations_common import _first


def prioritize_methods(
    methods: list[dict[str, Any]],
    roles: dict[str, list[str]],
    profile: dict[str, Any],
    method_safety_matrix: list[dict[str, Any]] | None = None,
    available_pipeline_methods: set[str] | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Группирует методы в порядок действий для пользователя."""
    safety_by_method = {
        item["method"]: item for item in (method_safety_matrix or [])
    }
    methods_by_name = {item["method"]: item for item in methods}
    possible = {
        method: methods_by_name.get(method, {"method": method})
        for method, safety in safety_by_method.items()
        if safety.get("decision") != "blocked"
    }
    if available_pipeline_methods is not None:
        for method in {"OLS", "Logistic Regression", "Poisson Regression"}:
            if method not in available_pipeline_methods:
                possible.pop(method, None)
    blocked = [
        methods_by_name.get(method, {"method": method, "reason": safety.get("why", "")})
        for method, safety in safety_by_method.items()
        if safety.get("decision") == "blocked"
    ]

    start_order = [
        "Descriptive EDA",
        "Correlation Screening",
        "Confidence Intervals",
        "Logistic Regression",
        "Poisson Regression",
        "OLS",
    ]
    after_checks_order = [
        "Difference in Differences",
        "TWFE",
        "Propensity Score Matching",
        "IPTW",
        "Doubly Robust Estimator",
        "Double Machine Learning",
        "Causal Impact",
        "Interrupted Time Series",
        "Synthetic Control",
        "A/B Test",
        "Kaplan-Meier",
        "Cox Proportional Hazards",
        "Instrumental Variables",
        "Regression Discontinuity",
    ]

    start_here = [
        priority_item(method, "начать здесь", priority_reason(method, roles, profile))
        for method in start_order
        if method in possible
    ][:4]
    after_checks = [
        priority_item(method, "после диагностик", priority_reason(method, roles, profile))
        for method in after_checks_order
        if method in possible
    ]
    too_early = []
    for item in blocked:
        method = item.get("method")
        if not method:
            continue
        safety = safety_by_method.get(method, {})
        reason = safety.get("why") or item.get("reason") or ""
        too_early.append(priority_item(str(method), "пока рано", str(reason)))

    return {
        "start_here": start_here,
        "after_checks": after_checks,
        "too_early": too_early,
    }


def priority_item(method: str, tier: str, reason: str) -> dict[str, str]:
    """Создаёт одну строку блока приоритетов."""
    return {"method": method, "tier": tier, "reason": reason}


def priority_reason(
    method: str,
    roles: dict[str, list[str]],
    profile: dict[str, Any],
) -> str:
    """Объясняет, почему метод попал в конкретный маршрут."""
    outcome = _first(roles["outcome_candidates"]) or "целевая метрика"
    treatment = _first(roles["treatment_candidates"]) or "воздействие"
    if method == "Descriptive EDA":
        return "Сначала нужно понять распределения, пропуски, выбросы и единицу наблюдения."
    if method == "Correlation Screening":
        return "Полезно как быстрый поиск связей, но только для генерации гипотез."
    if method == "Confidence Intervals":
        return f"Можно оценить неопределённость вокруг {outcome!r} и базовых сравнений."
    if method == "OLS":
        return f"Хорошая первая модель для связи {outcome!r} с другими полями, без причинного вывода."
    if method == "Logistic Regression":
        return f"Целевая метрика {outcome!r} бинарная; модель оценивает вероятность события."
    if method == "Poisson Regression":
        return f"Целевая метрика {outcome!r} похожа на счётчик; модель оценивает ожидаемое число событий."
    if method in {"Difference in Differences", "TWFE"}:
        return "Есть признаки панели, времени и группы сравнения, но нужна проверка динамики до события."
    if method in {"Propensity Score Matching", "IPTW", "Doubly Robust Estimator"}:
        return f"Подходит для {treatment!r}, если факторы сравнения измерены заранее и группы похожи."
    if method == "Double Machine Learning":
        return "Имеет смысл после проверки утечки информации и устойчивости простых моделей."
    if method in {"Causal Impact", "Interrupted Time Series"}:
        return "Нужна явная дата события и стабильный период до события."
    if method == "Synthetic Control":
        return "Нужны похожие объекты для сравнения и достаточно длинная временная история."
    if method == "A/B Test":
        return "Применимо только если группа действительно была назначена как в эксперименте."
    if method == "Kaplan-Meier":
        return "Найдены длительность наблюдения и бинарное событие; нужно проверить цензуру и общий старт."
    if method == "Cox Proportional Hazards":
        return "Найдены duration, event и факторы сравнения; нужна проверка proportional hazards."
    if method == "Instrumental Variables":
        return "Найден кандидат на инструмент; нужно предметно защитить relevance, independence и exclusion restriction."
    if method == "Regression Discontinuity":
        return "Найден running variable или порог; нужно проверить отсутствие манипуляций и устойчивость к ширине окна."
    return f"Найдено {profile['rows']} строк; метод требует ручной проверки предпосылок."


def build_pre_modeling_checklist(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    associations: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Собирает короткий чеклист до запуска моделей."""
    checklist = [
        {
            "title": "Единица наблюдения",
            "body": "Зафиксировать уровень строки: строка это пользователь, сотрудник-месяц, сессия или другая единица.",
        },
        {
            "title": "Пропуски и качество данных",
            "body": "Проверить колонки с высокой долей пропусков и понять, пропуск случаен или систематичен.",
        },
        {
            "title": "Производные метрики",
            "body": "Разделить исходные метрики и производные показатели, чтобы не моделировать одно и то же дважды.",
        },
        {
            "title": "Утечка информации",
            "body": "Убрать признаки, которые могли быть посчитаны после целевой метрики или напрямую из неё.",
        },
    ]
    if roles["treatment_candidates"]:
        checklist.append(
            {
                "title": "Баланс групп сравнения",
                "body": "Сравнить группы до моделирования: размеры, факторы сравнения, overlap и экстремальные propensity score.",
            }
        )
    if roles["time_candidates"]:
        checklist.append(
            {
                "title": "Временная структура",
                "body": "Проверить сезонность, gaps, pre-period и точную дату события или запуска.",
            }
        )
    if associations:
        checklist.append(
            {
                "title": "Сильные ассоциации",
                "body": "Проверить, не являются ли сильные корреляции следствием общего знаменателя или формулы.",
            }
        )
    if profile["rows"] < 100:
        checklist.append(
            {
                "title": "Размер выборки",
                "body": "Для причинных методов выборка мала; лучше начать с описательной статистики и сбора данных.",
            }
        )
    return checklist[:8]


def build_next_steps(
    method_priority: dict[str, list[dict[str, str]]],
    pre_modeling_checklist: list[dict[str, str]],
) -> list[str]:
    """Формирует короткий список следующих действий."""
    steps = [
        "Зафиксировать уровень строки и выбрать одну главную целевую метрику для первой итерации.",
        "Пройти чеклист качества данных: пропуски, выбросы, утечка информации, производные метрики.",
    ]
    start_methods = [item["method"] for item in method_priority["start_here"][:2]]
    if start_methods:
        steps.append(f"Запустить baseline: {', '.join(start_methods)}.")
    after_checks = [item["method"] for item in method_priority["after_checks"][:2]]
    if after_checks:
        steps.append(f"После диагностик проверить методы-кандидаты: {', '.join(after_checks)}.")
    if pre_modeling_checklist:
        steps.append("Сохранить спорные предпосылки отдельным списком, чтобы не смешивать гипотезы и доказательства.")
    return steps[:5]
