"""Safety matrix и preflight-решения методов Black Box Revelations.

Модуль отвечает за консервативную применимость методов и переносит
решения stopped-пайплайнов обратно в safety matrix. Здесь нет HTML-рендера
и нет расчета статистических моделей.
"""

from __future__ import annotations

from typing import Any

from black_box_revelations_ab import _has_randomization_design
from black_box_revelations_causal_designs import (
    _find_instrument_candidate,
    _find_intervention_candidate,
    _find_running_variable_candidate,
)
from black_box_revelations_common import (
    _build_outcome_model,
    _column_unique_count,
    _dedupe,
    _first,
)
from black_box_revelations_methods import (
    CALCULATION_SUPPORT,
    method_support_contract as _method_support_contract,
)
from black_box_revelations_survival import _find_duration_column, _find_event_column


def _column_kind_by_name(profile: dict[str, Any], name: str | None) -> str | None:
    """Возвращает kind колонки из готового профиля."""
    if not name:
        return None
    for card in profile["column_cards"]:
        if card["name"] == name:
            return str(card.get("kind"))
    return None


def _build_method_safety_matrix(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> list[dict[str, Any]]:
    outcome = _first(roles["outcome_candidates"])
    treatment = _first(roles["treatment_candidates"])
    time_col = _first(roles["time_candidates"])
    entity = _first(roles["panel_entity_candidates"])
    controls = roles["control_candidates"][:6]
    duration = _find_duration_column(profile)
    event = _find_event_column(profile)
    instrument = _find_instrument_candidate(profile, roles)
    running_variable = _find_running_variable_candidate(profile, roles)
    intervention = _find_intervention_candidate(profile)
    has_randomization = _has_randomization_design(profile)
    entity_count = _column_unique_count(profile, entity)
    outcome_kind = _column_kind_by_name(profile, outcome)
    outcome_family = _build_outcome_model(profile, roles)["family"]

    has_outcome = bool(outcome)
    has_treatment = bool(treatment)
    has_time = bool(time_col)
    has_entity = bool(entity)
    has_controls = bool(controls)
    has_role_conflict = bool(roles["role_conflicts"])
    rows = int(profile["rows"])

    matrix = [
        _safety_item(
            method="Descriptive EDA",
            decision="ready",
            why="Описательный разбор почти всегда полезен: он не обещает причинность и помогает увидеть пропуски, выбросы и grain.",
            required_columns=[],
            assumptions=["Строка данных означает одну понятную единицу наблюдения."],
            diagnostics=["профиль пропусков", "распределения", "дубли", "константные поля"],
            do_not_interpret_as=["доказательство эффекта", "прогноз", "причинный вывод"],
            what_would_change_decision=["Если непонятно, что означает одна строка, сначала нужен data contract."],
        ),
        _safety_item(
            method="Correlation Screening",
            decision="ready" if len(profile["numeric_columns"]) >= 2 else "blocked",
            why="Можно искать пары метрик, которые движутся вместе, но это только генератор гипотез.",
            required_columns=profile["numeric_columns"][:2],
            assumptions=["Числовые поля измерены на одном разумном grain."],
            diagnostics=["Spearman/Pearson", "производные метрики", "общие знаменатели"],
            do_not_interpret_as=["причину", "эффект воздействия", "важность признака"],
            what_would_change_decision=["Метод блокируется, если меньше двух числовых полей."],
        ),
        _safety_item(
            method="OLS",
            decision="draft" if has_outcome and has_controls and outcome_family == "continuous" else "blocked",
            why="Регрессия полезна как черновая карта ассоциаций, но сама по себе не доказывает причинный эффект.",
            required_columns=[name for name in [outcome, *controls[:2]] if name],
            assumptions=["Нет утечки из будущего.", "Факторы не являются формульными компонентами целевой метрики."],
            diagnostics=["остатки", "мультиколлинеарность", "устойчивость коэффициентов", "опасные производные поля"],
            do_not_interpret_as=["причинный эффект", "рекомендацию к действию без дизайна исследования"],
            what_would_change_decision=["Если целевая метрика почти считается из факторов, OLS нужно останавливать."],
        ),
        _safety_item(
            method="Logistic Regression",
            decision="draft" if has_outcome and has_controls and outcome_family == "binary" else "blocked",
            why="Логистическая регрессия подходит для моделирования вероятности бинарного события, но не доказывает причинное влияние факторов.",
            required_columns=[name for name in [outcome, *controls[:3]] if name],
            assumptions=["Целевая метрика бинарная.", "Нет утечки из будущего.", "Наблюдения разбиты на train/validation корректно."],
            diagnostics=["баланс классов", "ROC-AUC и PR-AUC", "калибровка", "устойчивость коэффициентов"],
            do_not_interpret_as=["причинный эффект", "гарантию наступления события"],
            what_would_change_decision=["При сильном дисбалансе классов важнее PR-AUC, recall и калибровка, а не accuracy."],
        ),
        _safety_item(
            method="Poisson Regression",
            decision="draft" if has_outcome and has_controls and outcome_family == "count" else "blocked",
            why="Poisson-регрессия подходит для неотрицательных счетчиков, но требует проверки overdispersion.",
            required_columns=[name for name in [outcome, *controls[:3]] if name],
            assumptions=["Целевая метрика является счетчиком.", "Среднее и дисперсия не расходятся слишком сильно.", "Нет утечки из будущего."],
            diagnostics=["overdispersion", "нулевая инфляция", "остатки", "Negative Binomial как альтернатива"],
            do_not_interpret_as=["причинный эффект", "подходящую модель при сильной overdispersion без проверки"],
            what_would_change_decision=["Если дисперсия сильно выше среднего, предпочтительнее Negative Binomial."],
        ),
        _safety_item(
            method="Confidence Intervals",
            decision="ready" if has_outcome and rows >= 30 else "draft" if has_outcome else "blocked",
            why="Интервалы помогают говорить не только о среднем, но и о неопределенности оценки.",
            required_columns=[outcome] if outcome else [],
            assumptions=["Наблюдения не являются грубо задублированными.", "Единица анализа выбрана заранее."],
            diagnostics=["размер выборки", "скошенность", "выбросы", "кластеризация наблюдений"],
            do_not_interpret_as=["гарантию истины", "каузальный эффект"],
            what_would_change_decision=["Если строк мало или есть зависимость внутри пользователей/команд, нужны bootstrap или кластерные ошибки."],
        ),
        _safety_item(
            method="A/B Test",
            decision="draft" if has_outcome and has_treatment and has_randomization and not has_role_conflict else "blocked",
            why="A/B-тест можно читать причинно только если группа назначалась случайно, а не возникла из поведения пользователя.",
            required_columns=[name for name in [outcome, treatment] if name],
            assumptions=["Случайное назначение групп.", "Один юнит не попадает в несколько групп.", "Плановое распределение групп известно.", "Юниты независимы."],
            diagnostics=["единица рандомизации", "SRM против планового распределения", "баланс до эксперимента", "CUPED", "правильный grain метрики"],
            do_not_interpret_as=["эксперимент, если группа не была рандомизирована"],
            what_would_change_decision=["Явные единица рандомизации, плановая доля и подтверждённые baseline-поля усиливают рекомендацию."],
        ),
        _safety_item(
            method="Difference in Differences",
            decision="draft" if has_outcome and has_treatment and has_time and has_entity and not has_role_conflict else "blocked",
            why="DiD требует treated/control и pre/post структуру; без проверки динамики до события вывод опасен.",
            required_columns=[name for name in [entity, time_col, treatment, outcome] if name],
            assumptions=["До события группы двигались примерно параллельно.", "Состав групп не менялся из-за события.", "Воздействие после подключения не выключается без отдельного дизайна."],
            diagnostics=["аудит когорт подключения", "pre-trends", "event-study", "placebo date", "объектный интервал"],
            do_not_interpret_as=["эффект запуска без проверки pre-trends"],
            what_would_change_decision=["Явная дата запуска и график динамики до события могут поднять метод из draft в ready."],
        ),
        _safety_item(
            method="TWFE",
            decision="draft" if has_outcome and has_treatment and has_time and has_entity and not has_role_conflict else "blocked",
            why="TWFE нужен для панелей, но особенно рискован при поэтапном подключении и разных эффектах по группам.",
            required_columns=[name for name in [entity, time_col, treatment, outcome] if name],
            assumptions=["Фиксированные эффекты корректно описывают стабильные различия.", "Нет плохого staggered adoption смещения."],
            diagnostics=["баланс панели", "кластерные ошибки", "event-study", "проверка по когортам подключения"],
            do_not_interpret_as=["универсальный DiD без диагностики"],
            what_would_change_decision=["При поэтапном подключении лучше добавить cohort/event-study дизайн."],
        ),
        _safety_item(
            method="Propensity Score Matching",
            decision="draft" if has_outcome and has_treatment and has_controls and rows >= 50 and not has_role_conflict else "blocked",
            why="PSM полезен только если группы можно сравнить по факторам, измеренным до воздействия.",
            required_columns=[name for name in [outcome, treatment, *controls[:2]] if name],
            assumptions=["Нет важного ненаблюдаемого смешения.", "Есть пересечение распределений групп.", "Факторы сравнения измерены до воздействия."],
            diagnostics=["SMD до и после", "пересечение вероятностей попадания в группы", "потеря наблюдений после подбора похожих объектов"],
            do_not_interpret_as=["полное решение проблемы selection bias"],
            what_would_change_decision=["Плохой overlap или большие SMD после matching должны остановить интерпретацию."],
        ),
        _safety_item(
            method="IPTW",
            decision="draft" if has_outcome and has_treatment and has_controls and rows >= 50 and not has_role_conflict else "blocked",
            why="IPTW строит псевдопопуляцию весами, поэтому особенно чувствителен к экстремальным propensity score.",
            required_columns=[name for name in [outcome, treatment, *controls[:2]] if name],
            assumptions=["Положительная вероятность попасть в любую группу для похожих наблюдений.", "Нет ненаблюдаемого смешения."],
            diagnostics=["экстремальные веса", "стабилизированные веса", "баланс после взвешивания", "обрезка экстремальных весов"],
            do_not_interpret_as=["надежный эффект без проверки весов"],
            what_would_change_decision=["Экстремальные веса или слабый overlap переводят метод в blocked."],
        ),
        _safety_item(
            method="Doubly Robust Estimator",
            decision="draft" if has_outcome and has_treatment and has_controls and rows >= 100 and not has_role_conflict else "blocked",
            why="Doubly Robust полезен после propensity/outcome моделей, но не отменяет требования к данным до воздействия.",
            required_columns=[name for name in [outcome, treatment, *controls[:3]] if name],
            assumptions=["Хотя бы одна из двух моделей хорошо задана.", "Факторы сравнения не являются post-treatment."],
            diagnostics=["качество propensity-модели", "качество outcome-модели", "баланс", "чувствительность к набору факторов"],
            do_not_interpret_as=["автоматически надежную каузальную оценку"],
            what_would_change_decision=["Если propensity/overlap плохие, сначала чинить дизайн, а не estimator."],
        ),
        _safety_item(
            method="Double Machine Learning",
            decision="draft" if has_outcome and has_treatment and len(controls) >= 2 and rows >= 200 and not has_role_conflict else "blocked",
            why="DML имеет смысл, когда есть много факторов и достаточно строк для перекрёстного обучения; на маленьких данных он часто создаёт иллюзию строгости.",
            required_columns=[name for name in [outcome, treatment, *controls[:3]] if name],
            assumptions=["Нет утечки информации.", "Факторы измерены до воздействия.", "Вспомогательные модели стабильны на разбиениях."],
            diagnostics=["перекрёстное обучение", "чувствительность к моделям", "проверка на более позднем периоде", "пост-фактум признаки"],
            do_not_interpret_as=["черный ящик, который сам доказал причинность"],
            what_would_change_decision=["Меньше 200 строк или мало факторов лучше оставить для простых моделей и EDA."],
        ),
        _safety_item(
            method="Causal Impact",
            decision="draft" if has_outcome and has_time and intervention and rows >= 30 else "blocked",
            why="Causal Impact требует понятной даты события и временного ряда, который можно прогнозировать по периоду до события.",
            required_columns=[name for name in [time_col, outcome] if name],
            assumptions=["Есть стабильный pre-period.", "Нет одновременных внешних шоков.", "Контрольные ряды не затронуты событием."],
            diagnostics=["регулярность временной сетки", "длина pre-period", "сезонность", "контрольные ряды"],
            do_not_interpret_as=["эффект события без явной даты события"],
            what_would_change_decision=["Явная колонка даты запуска или параметр события нужны для настоящего запуска."],
        ),
        _safety_item(
            method="Interrupted Time Series",
            decision="draft" if has_outcome and has_time and intervention and rows >= 30 else "blocked",
            why="ITS смотрит перелом тренда после события, но легко путает событие с сезонностью или внешним шоком.",
            required_columns=[name for name in [time_col, outcome] if name],
            assumptions=["Одна понятная точка вмешательства.", "До события тренд достаточно стабилен."],
            diagnostics=["pre-trend", "autocorrelation", "сезонность", "placebo cutoff"],
            do_not_interpret_as=["доказательство без контрольного ряда"],
            what_would_change_decision=["Контрольный ряд или несколько placebo cutoff сильно повышают доверие."],
        ),
        _safety_item(
            method="Synthetic Control",
            decision="draft" if has_outcome and has_time and has_entity and intervention and entity_count >= 3 else "blocked",
            why="Synthetic Control нужен, когда есть один/несколько затронутых объектов и пул похожих доноров.",
            required_columns=[name for name in [entity, time_col, outcome] if name],
            assumptions=["Доноры не затронуты событием.", "До события можно хорошо восстановить траекторию treated объекта."],
            diagnostics=["качество pre-period fit", "donor weights", "placebo по донорам", "длина истории до события"],
            do_not_interpret_as=["метод без donor pool"],
            what_would_change_decision=["Если объектов-доноров меньше трех или pre-period короткий, метод блокируется."],
        ),
        _safety_item(
            method="Instrumental Variables",
            decision="draft" if instrument and has_outcome and has_treatment else "blocked",
            why="IV нельзя выбирать автоматически без предметной защиты exclusion restriction.",
            required_columns=[name for name in [outcome, treatment, instrument] if name],
            assumptions=["Инструмент влияет на outcome только через воздействие.", "Инструмент связан с воздействием.", "Инструмент не связан с скрытыми причинами outcome."],
            diagnostics=["first stage", "слабый инструмент", "exclusion restriction как бизнес-допущение", "overidentification при нескольких инструментах"],
            do_not_interpret_as=["валидный IV только потому, что поле похоже на инструмент"],
            what_would_change_decision=["Нужен явный дизайн: лотерея, eligibility, distance, assignment rule или внешнее правило назначения."],
        ),
        _safety_item(
            method="Regression Discontinuity",
            decision="draft" if running_variable and has_outcome else "blocked",
            why="RD работает около порога; без явного running variable и cutoff его нельзя честно запускать.",
            required_columns=[name for name in [outcome, running_variable] if name],
            assumptions=["Наблюдения не манипулируют попаданием выше/ниже порога.", "Вокруг cutoff группы похожи."],
            diagnostics=["density test", "баланс ковариат около cutoff", "bandwidth sensitivity", "визуальный скачок"],
            do_not_interpret_as=["обычную регрессию по числовому скору"],
            what_would_change_decision=["Явная колонка cutoff/threshold или бизнес-правило порога нужны для draft."],
        ),
        _safety_item(
            method="Kaplan-Meier",
            decision="draft" if duration and event else "blocked",
            why="KM подходит для time-to-event, если есть длительность наблюдения и бинарный факт события.",
            required_columns=[name for name in [duration, event] if name],
            assumptions=["Duration считается от одного понятного старта.", "Censoring трактуется одинаково во всех строках."],
            diagnostics=["доля событий", "цензура", "нулевые/отрицательные duration", "разные стартовые точки"],
            do_not_interpret_as=["причинный эффект факторов на событие"],
            what_would_change_decision=["Без event или duration survival-анализ блокируется."],
        ),
        _safety_item(
            method="Cox Proportional Hazards",
            decision="draft" if duration and event and has_controls else "blocked",
            why="Cox сравнивает hazard с учетом факторов, но требует отдельной проверки proportional hazards.",
            required_columns=[name for name in [duration, event, *controls[:2]] if name],
            assumptions=["Отношение hazard примерно стабильно во времени.", "Факторы измерены до события."],
            diagnostics=["proportional hazards", "цензура", "time-varying effects", "малое число событий"],
            do_not_interpret_as=["простое изменение вероятности события в процентах"],
            what_would_change_decision=["Нарушение proportional hazards переводит задачу к stratified/time-varying моделям."],
        ),
    ]
    deferred = profile.get("resource_plan", {}).get("deferred", {})
    log_keys = [c["name"] for c in profile.get("column_cards", [])
                if c.get("is_repeated_entity") or c["name"].lower() == "sku"]
    dates = profile.get("time_columns", [])
    for row in matrix:
        if (row["method"] in ("Kaplan-Meier", "Cox Proportional Hazards")
                and not duration and log_keys and dates):
            hint = (f"Возможен журнал событий ({log_keys[0]}, {dates[0]}). "
                    "Подготовьте одну строку на эпизод: ключ объекта, начало, длительность до события "
                    "или конца наблюдения и event (1 — событие, 0 — правое цензурирование). "
                    "Задайте правило повторных эпизодов и проверьте зависимость внутри объекта.")
            row["why"] = hint
            row["data_needed"]["next_dataframe_steps"] = [hint]
        if row["method"] in deferred:
            reason = deferred[row["method"]]
            row.update(decision="blocked", resource_blocked=True, why=reason + " " + row["why"])
            row["what_would_change_decision"] = ["Проверьте ресурсы и исходные предпосылки метода.",
                                                 *row["what_would_change_decision"]]
    return matrix


def _safety_item(
    *,
    method: str,
    decision: str,
    why: str,
    required_columns: list[str],
    assumptions: list[str],
    diagnostics: list[str],
    do_not_interpret_as: list[str],
    what_would_change_decision: list[str],
) -> dict[str, Any]:
    support = _method_support_contract(method)
    clean_required_columns = [name for name in required_columns if name]
    return {
        "method": method,
        "decision": decision,
        "calculation_support": CALCULATION_SUPPORT.get(method, "recognized_only"),
        "support_level": support["support_level"],
        "sampling_policy": support["sampling_policy"],
        "why": why,
        "required_columns": clean_required_columns,
        "assumptions": assumptions,
        "diagnostics": diagnostics,
        "do_not_interpret_as": do_not_interpret_as,
        "what_would_change_decision": what_would_change_decision,
        "data_shape_hint": _method_data_shape_hint(method),
        "data_needed": _method_data_needed(method, decision, clean_required_columns),
    }


def _method_data_shape_hint(method: str) -> dict[str, Any]:
    """Описывает пользователю, какой датафрейм нужен методу."""
    templates: dict[str, dict[str, Any]] = {
        "Descriptive EDA": {
            "grain": "Одна строка = одна понятная единица наблюдения: пользователь, сессия, заказ, сотрудник-день или товар-день.",
            "columns": ["любые измеримые поля", "дата/период по возможности", "идентификатор объекта по возможности"],
            "example": "user_id, date, sessions, revenue, region",
        },
        "Correlation Screening": {
            "grain": "Одна строка = одна и та же единица наблюдения для всех сравниваемых метрик.",
            "columns": ["минимум две числовые метрики", "при необходимости дата или сегмент"],
            "example": "user_id, month, sessions_count, purchase_count",
        },
        "OLS": {
            "grain": "Одна строка = объект или объект-период, где целевая метрика уже измерена.",
            "columns": ["числовая целевая метрика", "факторы/контроли, измеренные до неё", "сегменты или период как дополнительные контроли"],
            "example": "employee_id, month, productivity_score, tenure_months, role, grade",
        },
        "Logistic Regression": {
            "grain": "Одна строка = объект, для которого известно, произошло событие или нет.",
            "columns": ["бинарная целевая метрика 0/1", "факторы до события", "идентификатор объекта для разбиения/валидации"],
            "example": "user_id, converted_0_1, visits_before, region, device_type",
        },
        "Poisson Regression": {
            "grain": "Одна строка = объект или период, где считаем количество событий.",
            "columns": ["неотрицательный счётчик", "период наблюдения или exposure при разной длительности", "факторы до события"],
            "example": "seller_id, week, orders_count, active_days, category",
        },
        "Confidence Intervals": {
            "grain": "Одна строка = независимое или заранее выбранное наблюдение.",
            "columns": ["метрика, для которой нужен интервал", "группа сравнения при сравнении групп"],
            "example": "user_id, group, conversion",
        },
        "A/B Test": {
            "grain": "Одна строка = единица рандомизации или её итоговая метрика.",
            "columns": ["id юнита", "случайно назначенная группа", "целевая метрика", "baseline-поля до эксперимента по возможности"],
            "example": "user_id, experiment_group, conversion, pre_period_sessions",
        },
        "Difference in Differences": {
            "grain": "Панель: одна строка = объект в конкретный период до или после события.",
            "columns": ["id объекта", "дата/период", "флаг группы воздействия", "флаг периода после события", "целевая метрика"],
            "example": "store_id, week, treated_0_1, post_0_1, revenue",
        },
        "TWFE": {
            "grain": "Панель: один и тот же объект наблюдается в нескольких периодах.",
            "columns": ["id объекта", "период", "воздействие по периодам", "целевая метрика", "когорта подключения при поэтапном запуске"],
            "example": "city_id, month, policy_active, revenue, rollout_cohort",
        },
        "Propensity Score Matching": {
            "grain": "Одна строка = объект до или после воздействия, но факторы сравнения должны быть измерены до воздействия.",
            "columns": ["бинарное воздействие", "целевая метрика", "несколько факторов до воздействия", "id объекта"],
            "example": "user_id, treated_0_1, retention_30d, age, prior_activity",
        },
        "IPTW": {
            "grain": "Одна строка = объект; группы должны иметь похожие объекты для сравнения.",
            "columns": ["бинарное воздействие", "целевая метрика", "факторы до воздействия для весов"],
            "example": "client_id, promo_flag, retention_30d, prior_orders, segment",
        },
        "Doubly Robust Estimator": {
            "grain": "Одна строка = объект; нужны и факторы назначения воздействия, и факторы целевой метрики.",
            "columns": ["бинарное воздействие", "целевая метрика", "достаточный набор факторов до воздействия"],
            "example": "user_id, treated, spend_after, spend_before, region, tenure",
        },
        "Double Machine Learning": {
            "grain": "Одна строка = объект; строк и факторов должно хватать для cross-fitting.",
            "columns": ["целевая метрика", "воздействие", "много факторов до воздействия", "id/время для честного разбиения"],
            "example": "user_id, revenue, promo_flag, prior_orders, region, tenure_months",
        },
        "Causal Impact": {
            "grain": "Временной ряд: одна строка = период времени.",
            "columns": ["дата/период", "целевая метрика", "дата события", "контрольные ряды по возможности"],
            "example": "date, revenue, intervention_date, control_revenue",
        },
        "Interrupted Time Series": {
            "grain": "Временной ряд с регулярными периодами до и после события.",
            "columns": ["дата/период", "целевая метрика", "явная дата события или флаг после события"],
            "example": "week, incidents_count, post_release_0_1",
        },
        "Synthetic Control": {
            "grain": "Панель объектов во времени: один затронутый объект и несколько незатронутых доноров.",
            "columns": ["id объекта", "период", "целевая метрика", "флаг затронутого объекта", "дата события"],
            "example": "region_id, month, metric, treated_region_0_1, intervention_month",
        },
        "Instrumental Variables": {
            "grain": "Одна строка = объект, где есть воздействие, результат и внешнее правило, влияющее на воздействие.",
            "columns": ["целевая метрика", "воздействие", "инструмент: лотерея, право попасть в воздействие, расстояние до правила или правило назначения", "контроли"],
            "example": "user_id, conversion, received_offer, eligibility_rule, age, region",
        },
        "Regression Discontinuity": {
            "grain": "Одна строка = объект рядом с бизнес-порогом.",
            "columns": ["целевая метрика", "running variable: скор/балл около порога", "значение порога", "факторы для проверки баланса"],
            "example": "applicant_id, score, cutoff_value, accepted_0_1, approval_result",
        },
        "Kaplan-Meier": {
            "grain": "Одна строка = объект, за которым наблюдали до события или до конца окна.",
            "columns": ["duration: время наблюдения", "event: произошло событие 0/1", "группа сравнения по желанию"],
            "example": "user_id, days_until_churn_or_censoring, churn_event_0_1, tariff",
        },
        "Cox Proportional Hazards": {
            "grain": "Одна строка = объект survival-анализа с длительностью наблюдения.",
            "columns": ["duration", "event 0/1", "факторы, измеренные до события", "группа сравнения по желанию"],
            "example": "sku_id, days_available, stockout_event_0_1, category, price_bucket",
        },
    }
    return templates.get(
        method,
        {
            "grain": "Одна строка должна соответствовать единице анализа метода.",
            "columns": ["целевая метрика", "поля дизайна исследования", "контроли до события"],
            "example": "entity_id, period, exposure_flag, target_metric",
        },
    )


def _method_data_needed(
    method: str,
    decision: str,
    current_columns: list[str],
) -> dict[str, Any]:
    """Формирует практическую подсказку: что собрать, чтобы метод стал применимым."""
    shape = _method_data_shape_hint(method)
    method_steps: dict[str, list[str]] = {
        "Descriptive EDA": [
            "Подтвердить, что одна строка означает одну и ту же единицу наблюдения.",
            "Добавить дату/период и идентификатор объекта, если хотите анализировать динамику или повторные наблюдения.",
        ],
        "Correlation Screening": [
            "Добавить минимум две числовые метрики на одном уровне строки.",
            "Убрать или пометить производные метрики, которые считаются друг из друга.",
        ],
        "OLS": [
            "Задать числовую целевую метрику.",
            "Добавить факторы и контроли, измеренные до целевой метрики.",
            "Пометить поля, которые являются формулами или компонентами целевой метрики.",
        ],
        "Logistic Regression": [
            "Задать бинарную целевую метрику 0/1.",
            "Добавить факторы до события и идентификатор объекта для честной валидации.",
        ],
        "Poisson Regression": [
            "Задать неотрицательный счётчик событий.",
            "Добавить длительность окна наблюдения или exposure, если строки наблюдались разное время.",
        ],
        "Confidence Intervals": [
            "Задать метрику, для которой нужен интервал неопределённости.",
            "Добавить группу сравнения, если нужен интервал разницы между группами.",
        ],
        "A/B Test": [
            "Добавить случайно назначенную группу эксперимента, а не поведенческий сегмент.",
            "Добавить единицу рандомизации, плановую долю групп и целевую метрику.",
            "Передать baseline-поля только если они измерены до эксперимента.",
        ],
        "Difference in Differences": [
            "Собрать панель: один и тот же объект в периодах до и после события.",
            "Добавить группу воздействия, группу сравнения и явную дату или период запуска.",
            "Сохранить несколько периодов до события для проверки динамики до запуска.",
        ],
        "TWFE": [
            "Собрать панель объектов во времени.",
            "Добавить период, id объекта, воздействие по периодам и когорту подключения при поэтапном запуске.",
            "Проверить баланс панели и динамику до события по когортам.",
        ],
        "Propensity Score Matching": [
            "Добавить бинарное воздействие и целевую метрику.",
            "Добавить несколько факторов, измеренных до воздействия.",
            "Проверить, что в обеих группах есть похожие объекты для сравнения.",
        ],
        "IPTW": [
            "Добавить бинарное воздействие, целевую метрику и факторы до воздействия.",
            "Проверить пересечение похожих объектов в группах и отсутствие экстремальных весов.",
        ],
        "Doubly Robust Estimator": [
            "Добавить воздействие, целевую метрику и достаточно факторов до воздействия.",
            "Подготовить данные так, чтобы можно было отдельно моделировать назначение воздействия и целевую метрику.",
        ],
        "Double Machine Learning": [
            "Добавить воздействие, целевую метрику и много факторов до воздействия.",
            "Обеспечить достаточно строк для перекрёстного обучения и проверки устойчивости.",
        ],
        "Causal Impact": [
            "Собрать регулярный временной ряд с периодом до и после события.",
            "Добавить явную дату события и, по возможности, контрольные ряды, не затронутые событием.",
        ],
        "Interrupted Time Series": [
            "Собрать регулярный временной ряд до и после события.",
            "Добавить явную точку вмешательства или флаг периода после события.",
            "Сохранить достаточно периодов до события для проверки тренда и сезонности.",
        ],
        "Synthetic Control": [
            "Собрать панель объектов во времени.",
            "Добавить один затронутый объект, дату события и несколько похожих незатронутых доноров.",
            "Обеспечить достаточно длинную историю до события для подбора синтетического контроля.",
        ],
        "Instrumental Variables": [
            "Добавить целевую метрику, воздействие и instrument-кандидат.",
            "Подтвердить внешнее правило назначения: лотерея, право попасть в воздействие, расстояние до правила или другое внешнее правило.",
            "Объяснить, почему instrument влияет на результат только через воздействие.",
        ],
        "Regression Discontinuity": [
            "Добавить running variable: скор, балл или расстояние до бизнес-порога.",
            "Добавить явное значение порога и целевую метрику.",
            "Собрать наблюдения достаточно близко по обе стороны порога.",
        ],
        "Kaplan-Meier": [
            "Добавить duration: время от понятного старта до события или конца наблюдения.",
            "Добавить event 0/1: произошло событие или объект был цензурирован.",
            "Добавить группу сравнения, если нужно сравнить кривые выживаемости.",
        ],
        "Cox Proportional Hazards": [
            "Добавить duration, event 0/1 и факторы, измеренные до события.",
            "Добавить группу сравнения или ковариаты, если нужно объяснять различия риска.",
            "Проверить, что соотношение рисков не меняется резко во времени.",
        ],
    }
    if decision == "blocked":
        readiness = "Текущий датафрейм не показывает всю обязательную структуру метода."
    elif decision == "draft":
        readiness = "Структура похожа на подходящую, но нужны диагностики и подтверждение предпосылок."
    else:
        readiness = "Минимальная структура выглядит достаточной для стартового анализа."
    return {
        "readiness": readiness,
        "minimum_structure": list(shape.get("columns") or []),
        "current_columns_found": list(current_columns),
        "next_dataframe_steps": method_steps.get(
            method,
            ["Добавить целевую метрику, поля дизайна исследования и факторы до воздействия."],
        ),
        "example_columns": str(shape.get("example", "entity_id, period, exposure_flag, target_metric")),
    }


def _apply_pipeline_decisions_to_safety(
    matrix: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    stopped_by_method = {
        str(pipeline.get("method")): pipeline
        for pipeline in pipelines
        if pipeline.get("status") == "stopped"
    }
    if "Difference in Differences" in stopped_by_method:
        stopped_by_method["TWFE"] = stopped_by_method["Difference in Differences"]
    result: list[dict[str, Any]] = []
    for item in matrix:
        updated = dict(item)
        pipeline = stopped_by_method.get(str(item["method"]))
        if pipeline:
            reasons = _pipeline_blocking_messages(pipeline)
            updated["decision"] = "blocked"
            updated["why"] = str(
                (reasons or [pipeline.get("question") or "Метод остановлен предварительной проверкой."])[0]
            )
            updated["blocking_reasons"] = reasons
        result.append(updated)
    return result


def _pipeline_blocking_messages(pipeline: dict[str, Any]) -> list[str]:
    """Извлекает именно причины остановки, не смешивая их с положительными score-фразами."""
    rows = pipeline.get("result_table") or []
    row_reasons = []
    for row in rows:
        decision = str(row.get("decision") or row.get("решение") or "").lower()
        reason = row.get("reason") or row.get("причина")
        if reason and any(token in decision for token in ("останов", "скрыт", "исключ", "не интерпрет")):
            row_reasons.append(str(reason))
    explicit = [str(reason) for reason in pipeline.get("blocking_reasons") or [] if str(reason).strip()]
    if row_reasons:
        return _dedupe(row_reasons)
    if explicit:
        return _dedupe(explicit)
    score_reasons = [str(reason) for reason in pipeline.get("score_reasons") or [] if str(reason).strip()]
    return score_reasons[:1]


def _apply_safety_to_methods(
    methods: list[dict[str, Any]],
    matrix: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    safety_by_method = {str(item["method"]): item for item in matrix}
    result: list[dict[str, Any]] = []
    for method in methods:
        updated = dict(method)
        safety = safety_by_method.get(str(method["method"]))
        if safety:
            updated["safety_decision"] = safety["decision"]
            updated["status"] = "blocked" if safety["decision"] == "blocked" else "possible"
            updated["reason"] = safety["why"]
        result.append(updated)
    return result



