# Research Context

`research_context` - это строгий словарь с предметными вводными для
`reveal_dataframe()`. Он нужен, когда одних названий колонок мало: например,
`x1` на самом деле является метрикой, `group` - группой эксперимента, а одна
строка означает не событие, а пользователь-день.

Контекст помогает навигатору лучше поставить исследовательский вопрос, но не
отключает проверки безопасности. Если структура данных не подходит методу,
метод останется `draft` или `blocked` даже при идеально заполненном контексте.

## Базовый пример

```python
from black_box_revelations import reveal_dataframe

report = reveal_dataframe(
    df,
    column_descriptions={
        "user_id": "уникальный идентификатор пользователя",
        "auth_channel": "канал авторизации",
        "success": "успешность авторизации",
    },
    research_context={
        "study_brief": "Данные про надежность и экономику авторизации.",
        "research_goal": "Найти гипотезы про успешность, стоимость и UX каналов.",
        "grain": "одна строка = попытка авторизации",
        "outcome": "success",
        "treatment": "auth_channel",
        "entity": "user_id",
    },
)
```

`column_descriptions` описывает конкретные колонки. `research_context` описывает
исследовательскую постановку: цель, уровень строки, главную метрику, фактор
сравнения и специальные поля для отдельных методов.

## Общие поля

Общий нулевой ID анонимных посетителей не обозначает одного пользователя.
Прогнозная конфигурация передаётся отдельно через [conformal](README.md), не внутри research_context.

| Поле | Тип | Зачем нужно |
| --- | --- | --- |
| `study_brief` | `str` | Свободное описание датасета и предметной области. |
| `research_goal` | `str` | Что пользователь хочет понять или проверить. |
| `grain` | `str` | Что означает одна строка: пользователь, сессия, SKU-день, заказ, сотрудник-месяц. |
| `outcome` | `str` | Главная метрика, результат или событие. Должна быть колонкой датафрейма. |
| `treatment` | `str` | Воздействие, группа, канал, флаг или фактор сравнения. Должен быть колонкой датафрейма. |
| `entity` | `str` | Единица наблюдения: пользователь, клиент, SKU, сотрудник, организация. |
| `time` | `str` | Временная колонка для панельных и временных методов. |
| `controls` | `list[str]` | Заранее известные корректные факторы до воздействия. |
| `analysis_mode` | `"exploratory"` или `"confirmatory"` | Поиск гипотез или заранее заданная проверка. |
| `alpha` | `float` | Уровень значимости, по умолчанию `0.05`. |
| `rd_cutoff` | `float` | Заранее заданный числовой порог для Regression Discontinuity. |
| `target_power` | `float` | Целевая мощность, по умолчанию `0.8`. |
| `debug_llm_raw_response` | `bool` | Локальная отладка LLM-парсинга. По умолчанию сырой LLM-ответ скрыт. |

Важное правило: все поля, которые ссылаются на колонки, должны указывать на
реальные колонки датафрейма. Неизвестные ключи и неизвестные колонки отклоняются
с ошибкой, чтобы опечатки не меняли результат молча.

## A/B Test

Минимально полезные поля:

```python
research_context={
    "analysis_mode": "confirmatory",
    "primary_method": "A/B Test",
    "primary_estimator": "unadjusted_difference",
    "outcome": "conversion",
    "treatment": "experiment_group",
    "randomization_unit": "user_id",
    "planned_treatment_share": 0.5,
    "alpha": 0.05,
}
```

Дополнительные поля:

| Поле | Зачем нужно |
| --- | --- |
| `randomization_unit` | Проверить повторные строки и смешение единиц рандомизации. |
| `planned_treatment_share` | SRM-аудит: совпадает ли фактическая доля групп с планом. |
| `control_group` | Явно задать контрольную группу. |
| `secondary_metrics` | Вторичные метрики для exploratory-блока. |
| `guardrail_metrics` | Защитные метрики, которые не должны ухудшиться. |
| `analysis_looks` | Сколько раз эксперимент планировали смотреть по ходу накопления данных. |
| `sequential_method` | `fixed_horizon`, `obrien_fleming` или `pocock`. |
| `observed_information_fractions` | Фактические доли накопленной информации при промежуточных просмотрах. |
| `observed_p_values` | p-value на промежуточных просмотрах. |
| `exposure_column` | Колонка, показывающая, что пользователь реально увидел воздействие. |
| `exclusion_rule` | Заранее заданное правило исключения наблюдений. |
| `interference_assumption` | `unknown`, `no_interference` или `clustered`. |
| `cuped_baseline` | Заранее заданная baseline-метрика до эксперимента. |
| `cuped_mode` | `auto`, `predeclared` или `crossfit`. |

`cuped_mode="auto"` может найти полезную baseline-метрику, но такой результат
остается exploratory diagnostic. Для publishable CUPED-интервала baseline должен
быть задан заранее через `cuped_baseline` и `cuped_mode="predeclared"`.

## Регрессии: OLS, Logistic, Poisson

Обычно достаточно:

```python
research_context={
    "grain": "одна строка = пользователь за день",
    "outcome": "orders_count",
    "treatment": "is_new_flow",
    "entity": "user_id",
    "time": "event_date",
    "controls": ["platform", "region", "baseline_activity"],
}
```

Что это дает:

- навигатор выбирает главную постановку вместо случайного перебора похожих
  колонок;
- контроли явно отделяются от метрик после воздействия;
- safety-слой всё равно проверяет leakage, мультиколлинеарность, редкие события,
  дисперсию, offset/exposure и устойчивость спецификаций.

## Difference in Differences и TWFE

Полезный контекст:

```python
research_context={
    "primary_method": "Difference in Differences",
    "outcome": "target_metric",
    "treatment": "treated_unit",
    "entity": "unit_id",
    "time": "period",
    "intervention": "post_period",
    "grain": "одна строка = объект в период",
}
```

Для DiD датафрейм должен содержать панель: одни и те же или сопоставимые объекты
до и после события. Контекст не доказывает parallel trends; он только помогает
навигатору найти правильные поля и запустить диагностики pre-trends, reversal,
cohort balance и event-study.

## Kaplan-Meier и Cox

Полезный контекст:

```python
research_context={
    "primary_method": "Cox Proportional Hazards",
    "duration": "duration_days",
    "event": "churn_event",
    "treatment": "tariff_group",
    "entity": "user_id",
    "controls": ["baseline_score", "region"],
}
```

Важно подтвердить вне датафрейма:

- `duration` считается от единого стартового момента;
- `event=1` означает событие, а `event=0` - цензурирование;
- факторы сравнения измерены до события;
- правое цензурирование не связано напрямую с будущим событием.

## PSM, IPTW и Doubly Robust

Полезный контекст:

```python
research_context={
    "outcome": "outcome_30d",
    "treatment": "received_offer",
    "entity": "user_id",
    "controls": ["age", "prior_activity", "region"],
}
```

Эти методы требуют похожих объектов в группах до воздействия. Навигатор проверяет
overlap, баланс и экстремальные веса, но не может доказать отсутствие
ненаблюдаемого смешения.

## IV

Полезный контекст:

```python
research_context={
    "primary_method": "Instrumental Variables",
    "outcome": "target_metric",
    "treatment": "received_treatment",
    "instrument": "assignment_lottery",
    "entity": "user_id",
    "controls": ["baseline_score"],
}
```

Инструмент должен быть задан внешним правилом: лотерея, eligibility, rollout,
очередь, distance или другое правило назначения. Датафрейм может показать сильную
первую стадию, но exclusion restriction остается бизнес-допущением, а не фактом,
который можно доказать из таблицы. Если `instrument` не передан явно, найденная по
названию колонка остаётся только разведочным кандидатом: расчёт маркируется `draft`,
а интервал скрывается. Для явно заданного сильного инструмента навигатор строит HC0
sandwich-интервал 2SLS, который всё равно не заменяет weak-IV robust inference.

## Regression Discontinuity

Полезный контекст:

```python
research_context={
    "primary_method": "Regression Discontinuity",
    "outcome": "target_metric",
    "treatment": "above_cutoff",
    "running_variable": "eligibility_score",
    "rd_cutoff": 70.0,
    "entity": "applicant_id",
}
```

Порог должен быть задан заранее внешним правилом через `rd_cutoff` либо отдельной
константной threshold-колонкой. Навигатор не должен считать
любую шкалу, пересекающую ноль, валидным RD-дизайном без предметного подтверждения.
Компактная диагностика проверяет чувствительность к окну и баланс количества строк,
но не заменяет McCrary density test, баланс ковариат и проверку скачка фактического
назначения воздействия.

## ITS и Synthetic Control

Полезный контекст:

```python
research_context={
    "primary_method": "Interrupted Time Series",
    "outcome": "target_metric",
    "time": "date",
    "intervention": "release_date",
    "entity": "product_id",
}
```

Для Synthetic Control дополнительно нужны доноры: незатронутые объекты с
траекторией до события. Для ITS нужна достаточно длинная временная история до и
после события и проверка автокорреляции. ITS использует календарное время и HAC;
при сильной остаточной автокорреляции интервалы скрываются. Synthetic Control
исключает доноров с пропусками на шкале treated-сущности и использует
placebo-in-space, а не iid-интервал временных разрывов.

## DML

Текущий DML в BBR честно трактуется как linear-nuisance / orthogonalized
cross-fitting, а не как полноценный ML-DML с произвольными моделями. Контекст
помогает задать `outcome`, `treatment` и `controls`, но уровень поддержки не
повышается автоматически.

```python
research_context={
    "primary_method": "Double Machine Learning",
    "outcome": "target_metric",
    "treatment": "received_treatment",
    "controls": ["baseline_score", "region", "prior_activity"],
}
```

## Что писать свободным текстом

Да, можно и нужно передавать человеческие вводные:

```python
research_context={
    "study_brief": "Это датасет про логистику SKU и восстановление доступности.",
    "research_goal": "Понять, какие причины чаще связаны с долгим восстановлением.",
    "grain": "одна строка = изменение доступности SKU у seller source",
}
```

Но свободный текст не должен заменять явные поля, если вы уже знаете постановку.
Лучший режим такой:

1. `study_brief`, `research_goal`, `grain` - словами;
2. `outcome`, `treatment`, `entity`, `time` - точными именами колонок;
3. метод-специфичные поля - только если они действительно известны заранее.

## Как думать о статусах

- `exploratory` - навигатор помогает искать гипотезы и маршруты.
- `guided_exploratory` - пользователь дал часть постановки, но не объявил строгий
  подтверждающий анализ.
- `confirmatory` - пользователь заранее задал метод, метрику, фактор сравнения и
  основной оцениватель; множественные проверки и публикация результатов становятся
  строже.

Даже в `confirmatory` режиме результат может быть остановлен, если нарушены
диагностики или не хватает структуры данных.
