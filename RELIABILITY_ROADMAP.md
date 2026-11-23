# Reliability-first roadmap Black Box Revelations

## Цель этапа

Текущий охват методов заморожен. До завершения аудита существующих оценивателей
новые статистические и причинные методы не добавляются.

Главный критерий развития:

> Численный результат публикуется только тогда, когда точно определены estimand,
> поддерживаемый дизайн, обязательные диагностики и границы интерпретации.

## Две ответственности продукта

### Навигатор

Навигатор ищет исследовательские постановки, проверяет структуру данных и объясняет:

- какой вопрос потенциально можно поставить;
- какие роли колонок предполагаются;
- какой метод может быть применим;
- каких данных, предпосылок или диагностик не хватает;
- почему метод остановлен.

### Оцениватель

Оцениватель отвечает за конкретный расчёт:

- точный estimand;
- алгоритм оценки;
- допустимый способ сэмплирования;
- неопределённость;
- обязательные диагностики;
- условия остановки;
- разрешённую интерпретацию результата.

Навигатор может рекомендовать метод раньше, чем его оцениватель получит строгую
сертификацию. В таком случае отчёт обязан явно сообщать уровень поддержки.

## Уровни поддержки метода

| Уровень | Значение |
|---|---|
| `navigation_only` | Метод распознаётся и объясняется, но численная оценка не считается доверенной реализацией |
| `mvp_estimator` | Есть компактный расчёт и защитные диагностики, но не завершена эталонная валидация |
| `strict_candidate` | Пройдены синтетические, adversarial и parity-тесты; остаётся аудит реальных схем |
| `strictly_supported` | Зафиксированы поддерживаемые дизайны, эталонная реализация, диагностики и границы публикации |

На старте нового этапа ни один метод не объявляется `strictly_supported`
автоматически только потому, что он уже вычисляется.

## Строгий контракт метода

Каждый исполняемый метод должен иметь отдельный контракт:

```text
method_id
support_level
supported_designs
unsupported_designs
estimand
required_grain
required_roles
variable_selection_policy
sampling_policy
estimator_backend
uncertainty_method
mandatory_diagnostics
multiple_testing_family
stop_conditions
allowed_conclusions
forbidden_conclusions
reference_implementation
```

Метод не повышает уровень поддержки, пока каждое поле не обеспечено тестом,
наблюдаемым свидетельством или явно названной внешней предпосылкой.

## Порядок сертификации

1. A/B, сравнение групп и доверительные интервалы.
2. OLS, Logistic Regression и Poisson Regression.
3. Kaplan-Meier и Cox Proportional Hazards.
4. Difference in Differences и TWFE.
5. Propensity Score, PSM, IPTW, Doubly Robust и DML.
6. IV, Regression Discontinuity, ITS и Synthetic Control.

## Обязательные тесты каждого метода

- идеальный синтетический дизайн с известным истинным эффектом;
- нулевой и малый эффект;
- нарушение каждой ключевой предпосылки;
- малый размер выборки;
- пропуски и выбросы;
- дисбаланс групп;
- повторяющиеся наблюдения и кластеризация;
- неудачная сходимость;
- сравнение с эталонной библиотекой;
- проверка, что остановленный метод не публикует оценку;
- проверка стабильности при допустимых преобразованиях данных.

## Множественный поиск гипотез

Отчёт должен различать:

- `exploratory` — автоматический поиск кандидатов;
- `confirmatory` — заранее зафиксированная постановка из `research_context`.

Для каждого опубликованного результата необходимо раскрывать:

- число рассмотренных постановок;
- число рассчитанных оценок;
- семейство статистических проверок;
- нескорректированный и скорректированный уровень значимости, если применимо;
- предупреждение о выборе результата после просмотра данных;
- необходимость независимой репликации или holdout-проверки.

## Пользовательский контекст

Публичный API поддерживает два необязательных источника:

```python
reveal_dataframe(
    df,
    column_descriptions={"gmv": "выручка пользователя после эксперимента"},
    research_context={
        "outcome": "gmv",
        "treatment": "experiment_group",
        "entity": "user_id",
        "time": "month",
        "grain": "одна строка на пользователя в месяц",
    },
)
```

Приоритет источников:

```text
research_context пользователя
> column_descriptions пользователя
> структура и тип данных
> эвристика имени
```

Пользовательский контекст не отключает safety-проверки. Неизвестные колонки
отклоняются, конфликтующие роли фиксируются, а post-treatment поля не становятся
контролями только из-за нейтрального имени.

## Архитектурная последовательность

1. Типизированные входные и выходные контракты.
2. Эталонный eval-harness и snapshot публичной структуры.
3. Извлечение `governance`.
4. Извлечение `semantics` и `profiling`.
5. Извлечение оценивателей по методологическим семействам.
6. Извлечение LLM provider и structured-output parser.
7. Последним извлекается HTML reporting.

Физический перенос функций не должен одновременно менять математику метода.

## Завершённый этап: типизированная граница публикации

- Каждый расчётный пайплайн публикует проверяемый `governance_contract`.
- `GovernanceContract` валидирует согласованность статуса расчёта, решения безопасности,
  публикации и допустимой интерпретации.
- `method_support_registry` отделяет наличие реализации от строгой сертификации.
- Уровни поддержки: `navigation_only`, `mvp_estimator`, `strict_candidate`,
  `strictly_supported`. На текущем этапе ни один метод не заявлен как
  `strictly_supported`.
- Logistic Regression и Poisson Regression больше не используют скрытую случайную
  подвыборку. При превышении лимита применяется явная воспроизводимая
  `deterministic_capped_sample_for_large_inference`, а отчёт раскрывает
  `metrics.sampling`.
- Для больших Logistic/Poisson расчётов добавлен `multi_seed_subsample_stability_for_large_inference`:
  главный коэффициент переоценивается на пяти независимых подвыборках, а нестабильный
  результат останавливает публикацию коэффициента.
- Единый validation harness проверяет классификацию stability-контракта: стабильный
  результат, практически нулевой результат и нестабильный результат.

## Ближайшие работы

1. Продолжить строгую сертификацию доверительных интервалов.
2. Сверить sequential testing и базовые A/B-оцениватели с независимой библиотекой.
3. Вынести governance-контракты и реестр поддержки из монолита без изменения поведения.

## Завершённый этап: подтверждающий A/B-контракт

- Подтверждающий A/B требует заранее объявить `primary_estimator`.
- Контекст принимает основную, вторичные и защитные метрики, единицу рандомизации,
  плановую долю, alpha, целевую мощность и число просмотров.
- Повторные просмотры без sequential-коррекции останавливают публикацию эффекта с кодом
  `unadjusted_repeated_looks`.
- Для O'Brien-Fleming и Pocock реализованы консервативные incremental-alpha границы и
  обязательная история фактических просмотров для подтверждающего анализа.
- Последний результат истории сверяется с текущим расчётом; несогласованная история
  останавливает публикацию.
- Подтверждающие семейства метрик отделены от автоматического исследовательского поиска.
- Добавлены многовариантные сравнения с Holm-поправкой, аудит защитных метрик и
  `protocol_audit` для exposure, исключений и интерференции.

## Завершённый этап: эталонная численная валидация A/B

- Исправлен бинарный интервал: используется Newcombe для разницы независимых долей,
  а не вычитание крайних границ Wilson.
- Исправлена непрерывная ветка: используется t-тест и t-интервал Уэлча с числом
  степеней свободы Уэлча-Саттертуэйта.
- Добавлена сверка с опубликованными контрольными численными значениями.
- Добавлен воспроизводимый Monte Carlo-аудит ошибки первого рода, мощности и покрытия.
- Добавлен Monte Carlo-аудит семейной ошибки sequential-границ.
- Результат аудита сохраняется в `outputs/validation/ab_validation.json`.

## Завершённый этап: A/B strict candidate

- A/B первым получил уровень `strict_candidate`.
- Провалы SRM, загрязнение единиц и сильная дифференциальная потеря результата
  останавливают публикацию эффекта.
- Бинарный результат использует Newcombe/Wilson-интервал разницы долей.
- MDE раскрывается как чувствительность дизайна, а не post-hoc power.
- Диагностические `p-value` отделены от семейства тестов эффекта.
- Добавлены adversarial-сценарии SRM и differential attrition.

## Завершённый этап: аудит множественного поиска

- Отчёт различает `exploratory`, `guided_exploratory` и `confirmatory`.
- Один только пользовательский маппинг колонок не превращает поиск в подтверждающее
  исследование.
- `confirmatory` требует заранее заданных `outcome`, `treatment` и `primary_method`.
- Все исследовательские `p-value` входят в общую семью и получают поправку
  Benjamini-Hochberg.
- Подтверждающая семья заранее заданного основного метода получает Holm-поправку.
- Исследовательский результат с `p-value` не может публиковаться без оговорки о
  множественном поиске и необходимости независимой репликации.
- `reliability_summary` обнаруживает `p-value`, миновавшие multiplicity-аудит.

## Завершённый этап: первая волна общего validation harness

- Добавлен единый машиночитаемый контракт численной валидации методов.
- A/B, OLS, Difference in Differences и Cox PH подключены через отдельные адаптеры.
- Для каждого метода измеряются смещение, покрытие интервала, ошибка первого рода и
  мощность при ненулевом эффекте.
- Численные свойства оценивателя отделены от проверок защитных остановок навигатора.
- Для OLS проверяется исключение точной копии outcome из основной спецификации.
- Для DiD проверяется остановка при обратном переключении воздействия.
- Для Cox PH проверяется остановка при сильном нарушении пропорциональности рисков.
- Общий артефакт сохраняется в `outputs/validation/validation_harness.json`.

## Завершённый этап: вторая волна общего validation harness

- Подключены Logistic Regression и Poisson Regression с проверками separation и
  экстремальной избыточной дисперсии.
- Подключены PSM, IPTW и DR с проверкой слабого пересечения групп.
- Подключены IV, RD, ITS, Synthetic Control и DML с существующими adversarial-сценариями.
- Для каждого метода явно зафиксирован собственный estimand, а не абстрактный «эффект».
- Стенд обнаружил, что прежний iid-интервал Synthetic Control по временным разрывам не
  калиброван для причинного вывода. Этот интервал удалён из публичного результата.

Placebo-in-space теперь реализован и проверяется отдельным internal-reference gate.
Следующий этап надёжности: расширить генераторы загрязнёнными донорами и сверять
расчёты с независимыми библиотеками там, где они доступны.

## Завершённый этап: эталонный стенд v2

- Каждый метод в `validation_harness.py` теперь содержит `reference_checks`.
- A/B имеет сверку с опубликованными численными фикстурами.
- OLS, DiD, IV и RD имеют контрольные closed-form/internal-reference проверки.
- Методы без внешней библиотеки в текущем runtime явно помечаются как
  `not_yet_external`, а не как полностью сертифицированные.
- Каждый метод содержит `assumption_stress_tests`: обнаруженные нарушения и `known_gap`
  для предпосылок, которые датафрейм не доказывает сам.
- Добавлен `certification_level`: `external_reference_checked`,
  `internal_reference_checked` или `adversarial_checked`.

Следующий шаг: превратить `known_gap` в исполнимые стресс-генераторы там, где это
возможно, и добавить опциональные внешние библиотеки для независимой сверки.

## Завершённый этап: методологические предохранители перед распилом монолита

- CUPED больше не публикует строгий интервал после in-sample выбора baseline. Заранее
  заданный `research_context.cuped_baseline` даёт publishable CUPED-интервал; auto-CUPED
  остаётся exploratory diagnostic с `interval_coverage_reliable = false`; `crossfit`
  режим пока явно помечается как не реализованный.
- MDE в A/B раскрывается как наблюдаемая чувствительность текущего размера выборки, а не как post-hoc power. Для малых выборок используется t-квантиль, в отчёте явно указаны степени свободы и источник дисперсии.
- IV получил уровни силы первого этапа: ниже 10 — провал, 10-30 — слабый инструмент, 30-100 — умеренный, 100+ — сильный ориентир для простой постановки. F=10 больше не подаётся как достаточная современная гарантия.
- Кластерные стандартные ошибки получили два порога: меньше 10 кластеров — недостаточно, 10-29 — предупреждение и рекомендация bootstrap по кластерам, 30+ — нормальная рабочая зона для MVP.
- Линейные решатели теперь проверяют конечность и полный ранг design matrix перед `lstsq`. Вырожденные матрицы останавливают DML, DR, propensity и регрессионные ветки с машинным кодом `rank_deficient_design`.
- Возвращаемый `report` проходит JSON-safe нормализацию: numpy/pandas scalar-значения, массивы, timestamp и NaN приводятся к сериализуемым Python-типам.
- В тесты добавлены регрессии на безопасность CUPED baseline, кластерные предупреждения,
  IV strength tier, JSON-сериализацию и остановку DML при вырожденных факторах.

## Текущее положение на роадмапе

1. **Доводим A/B до эталонной ветки** — почти закрыто: независимая сверка, Monte Carlo, sequential history, exposure/exclusion/interference и многовариантность уже есть; последняя правка закрыла CUPED и MDE.
2. **Обобщаем тестовый стенд** — MVP/v2 уже работает: методы подключены к единому validation harness, есть bias/coverage/power/type-I checks и adversarial-блокировки. Следующее усиление — расширять stress generators и внешние reference-сверки.
3. **Распиливаем монолит** — следующий крупный этап. Переносить нужно только поведение, уже закреплённое тестами: сначала contracts/governance/A-B/reporting, затем семейства оценивателей.
4. **Усиливаем универсальность** — начато через `ResearchContext`, `column_descriptions` и пользовательские подсказки, но основной фокус после текущего этапа — надёжность и архитектурное разделение.

## Завершённый этап: первый физический распил монолита

- Создан `black_box_revelations_governance.py`.
- Из `black_box_revelations.py` вынесены правила публикации результата, список inferential-полей,
  нормализация причин остановки и interpretation contract.
- Старый legacy-блок governance удалён из монолита, чтобы не осталось двух источников правды.
- Публичный API `reveal_dataframe()` и структура отчёта не менялись.
- Проверки после распила: полный локальный набор тестов, py_compile и общий validation harness.

Следующий архитектурный шаг — вынести A/B-оцениватель и его strict-candidate паспорт,
оставив общую publication-блокировку SRM/attrition в governance-слое.

## Завершённый этап: извлечение A/B evaluator

- Создан `black_box_revelations_ab.py`.
- Верхнеуровневый `_build_group_comparison_pipeline` удалён из монолита и подключён обратно
  как alias на `black_box_revelations_ab.build_group_comparison_pipeline`.
- Поведение A/B сохранено: SRM, differential attrition, CUPED, MDE, sequential audit,
  multivariant comparisons, guardrails и strict-candidate certification проходят прежние
  тесты.
- Общий publication governance остаётся в `black_box_revelations_governance.py`, поэтому
  остановленные A/B-результаты по-прежнему скрываются единым правилом.
- На момент извлечения A/B evaluator shared statistical helpers ещё оставались в монолите.

Следующий шаг распила выполнен: общий статистический toolkit (`_two_group_difference`,
Wilson/Newcombe, t-распределение, Holm adjustment) вынесен так, чтобы `ab_validation.py`
больше не импортировал эти функции из монолита.

## Завершённый этап: статистический toolkit

- Создан `black_box_revelations_stats.py` как единый источник низкоуровневой статистики.
- Вынесены Holm adjustment, сравнение двух групп, Wilson/Newcombe-интервалы и распределение Стьюдента.
- A/B evaluator использует toolkit напрямую для эффекта и поправки Holm.
- `ab_validation.py` сверяет опубликованные reference values через toolkit, а не через монолит.
- Добавлены regression-тесты на численные reference values и обратную совместимость приватных alias-имён
  в `black_box_revelations.py`.

## Завершённый этап: A/B-specific helpers

- A/B-specific helpers перенесены в `black_box_revelations_ab.py`.
- В монолите остались только совместимые alias-имена и вызов `_build_group_comparison_pipeline`.
- Runtime-конфигурация A/B-модуля удалена: модуль сам содержит SRM, attrition, CUPED, MDE,
  sequential audit, protocol audit, guardrails, certification и A/B scoring.
- Добавлены boundary-тесты, которые проверяют прямую работоспособность A/B helpers без runtime setup
  и обратную совместимость alias-имён в `black_box_revelations.py`.

## Завершённый этап: method registry

- Создан `black_box_revelations_methods.py`.
- Вынесены `CALCULATION_SUPPORT`, `METHOD_LIBRARY_LINKS`, `method_support_contract`,
  `build_method_support_registry` и `canonical_method_name`.
- Вынесены чистые helpers прикрепления `method_contract` к pipelines и safety matrix.
- Монолит сохраняет совместимые alias-имена, поэтому публичный отчет и старые тесты не меняют API.
- Добавлены boundary-тесты на registry, canonical aliases и contract attachment.

Следующий reliability-шаг: начать распил методов по семействам. Первый кандидат - регрессионное
семейство OLS / Logistic Regression / Poisson Regression, потому что оно уже имеет много общих
предохранителей: design matrix, rank checks, convergence, p-value/CI publication contract и
интерпретационные ограничения.
## Завершённый этап: распил регрессионного семейства

- Создан `black_box_revelations_regression.py`.
- Вынесены верхнеуровневые и вспомогательные функции OLS / Logistic Regression /
  Poisson Regression.
- Монолит сохраняет совместимые underscore alias-имена, поэтому существующие тесты и
  ноутбуки продолжают обращаться к прежним приватным именам.
- Добавлен boundary-тест `tests/test_regression_module_boundaries.py`.
- Временный `configure_regression_runtime` удалён: общие helpers вынесены в
  `black_box_revelations_common.py` и импортируются напрямую.

Reliability-смысл шага: после A/B, stats toolkit и method registry появился первый
выделенный методологический family module. Это уменьшает размер активного монолита, но не
изменяет ни пороги, ни estimand, ни правила публикации результатов.

Следующий шаг reliability-распила — выносить следующее семейство методов под тем же
контрактом: сначала boundary-тесты и полная проверка поведения, затем постепенная очистка
shared dependencies.

## Завершённый этап: общий common-слой для распила

- Создан `black_box_revelations_common.py`.
- Вынесены общие пороги, `_safe_lstsq`, `_cluster_warning`, `_round_float`, `_first`,
  `_dedupe`, outcome-family routing и leakage/formula guards.
- `black_box_revelations.py` сохраняет старые alias-имена через импорт из common layer.
- `black_box_revelations_regression.py` импортирует common helpers напрямую и больше не
  нуждается в runtime setup.
- Boundary-тесты проверяют единый источник helper-ов для монолита и regression module.

Reliability-смысл шага: теперь следующий family module можно подключать к общим численным
и routing helpers без обратной зависимости на монолит.

## Завершённый этап: распил survival-семейства

- Создан `black_box_revelations_survival.py`.
- Вынесены Kaplan-Meier, Cox PH, Greenwood intervals, Breslow ties diagnostic и PH-check.
- Монолит сохраняет совместимые alias-имена, но больше не содержит тела survival-функций.
- Добавлен boundary-тест `tests/test_survival_module_boundaries.py`.
- Survival-модуль использует `black_box_revelations_common.py` напрямую, без runtime setup.

Reliability-смысл шага: KM/Cox теперь изолированы как отдельное методологическое семейство,
а stop-логика для hazard ratio остаётся защищённой теми же публикационными контрактами.

## Завершённый этап: распил profiling-слоя

- Создан `black_box_revelations_profile.py`.
- Вынесены `_build_profile`, `measurement_stage`, ID-like, time-hint, kind и near-constant
  эвристики колонок.
- Монолит сохраняет совместимые alias-имена, но больше не содержит тело
  детерминированного профилирования.
- Добавлен boundary-тест `tests/test_profile_module_boundaries.py`.

Reliability-смысл шага: первый этап обработки данных теперь отделён от method routing,
LLM-разметки, HTML-отчёта и оценивателей. Это снижает риск, что будущий распил
семантики или маршрутизации случайно изменит базовый профиль колонок.

## Завершённый этап: распил propensity / observational adjustment family

- Создан `black_box_revelations_propensity.py`.
- Вынесены propensity preflight, `_prepare_propensity_analysis`, PSM, IPTW, AIPW/DR,
  DML, balance/overlap helpers и линейные nuisance-прогнозы.
- Монолит сохраняет совместимые alias-имена для validation harness и старых ноутбуков.
- Добавлен boundary-тест `tests/test_propensity_module_boundaries.py`.

Reliability-смысл шага: PSM, IPTW, DR и DML теперь живут рядом с общей propensity-моделью,
overlap, balance, ESS и stop-логикой слабого пересечения групп. Это снижает риск, что
одна observational-ветка будет обновлена без синхронного обновления остальных.

## Завершённый этап: causal-common и IV/RD/ITS/Synthetic family

- Создан `black_box_revelations_causal_common.py`.
- Вынесены `_stopped_causal_pipeline`, `_numeric_controls` и `_mean_effect_interval`.
- `black_box_revelations_propensity.py` теперь использует этот общий causal-common слой,
  а не хранит собственную копию остановки и интервала среднего эффекта.
- Создан `black_box_revelations_causal_designs.py`.
- Вынесены IV / 2SLS, Regression Discontinuity, Interrupted Time Series,
  Synthetic Control и эвристики поиска их специальных колонок.
- Монолит сохраняет совместимые alias-имена для старых тестов, validation harness и ноутбуков.
- Добавлен boundary-тест `tests/test_causal_designs_module_boundaries.py`.

Reliability-смысл шага: причинные design-ветки теперь отделены от монолита, но продолжают
использовать единые стоп-объекты и publication governance. Это важно перед следующим
усилением: placebo-проверками Synthetic Control, более строгими RD/IV предпосылками и
общим тестовым стендом для причинных методов.

## Завершённый этап: hardening IV/RD/ITS/Synthetic Control и DiD после независимого ревью

- DiD pre-trend, event-study и placebo решения больше не зависят от единицы измерения
  outcome; отклонения нормируются на pre-period SD.
- Static treatment group поддерживается вместе с отдельной датой intervention; сниппет
  повторяет объектный estimand, а staggered adoption не публикует общий эффект.
- Для DiD раскрываются объекты, потерянные из-за неполного pre/post, и требуется не менее
  десяти кластеров в каждой группе для объектной нормальной аппроксимации.
- IV сохраняет provenance инструмента. Name heuristic остаётся `draft`; явный инструмент
  допускает HC0 sandwich-инференцию 2SLS, но не объявляется слабоустойчивым выводом.
- RD использует стабильные машинные термы, rule-of-thumb bandwidth, sensitivity windows
  и точный биномиальный аудит количества наблюдений около порога.
- ITS использует реальное прошедшее время и Newey-West HAC; сильная остаточная
  автокорреляция блокирует публикацию интервала.
- Synthetic Control принимает дату или бинарный intervention-флаг, проецирует веса на
  симплекс, исключает неполных доноров с аудитом и использует placebo-in-space вместо
  iid-интервала временных разрывов.
- Validation harness различает полноценные, частичные и внешне непроверяемые проверки;
  Synthetic Control получил исполнимый internal-reference gate для simplex/placebo.

Открытые ограничения: Anderson-Rubin inference для слабых IV, полноценный McCrary-
density test и treatment jump для fuzzy RD, сезонные/составные модели ITS, а также
когортный оцениватель для staggered DiD.

## Завершённый этап: typed checkpoint research pipelines

- Создан `black_box_revelations_pipeline_contracts.py`.
- Введены `ResearchPipelineContract`, `PipelineResultRow` и `PipelineDiagnostic`.
- Старые pipeline-словари проходят `dict -> dataclass -> dict` без изменения публичной
  структуры отчёта.
- Каждый финальный pipeline получает компактный `pipeline_contract` с id, методом,
  статусом, числом строк результата, ключами diagnostics и фактом governance validation.
- Неизвестные поля сохраняются в `extra`, чтобы распил не терял ad-hoc диагностики.
- `_build_reliability_summary` первым начал читать финальные pipeline через
  `ResearchPipelineContract`, сохраняя legacy fallback для минимальных unit-тестов и
  внешних диагностических вызовов.
- `_synchronize_method_contracts_with_pipelines` также перешёл на typed-доступ к
  `result_publication`, `interpretation`, `multiple_testing` и primary specification,
  сохраняя legacy fallback.
- `_apply_multiple_testing_audit` читает identity, method, specification, result rows,
  diagnostics, publication и interpretation через `ResearchPipelineContract`, но продолжает
  возвращать публичный legacy dict.
- Добавлен boundary-тест `tests/test_pipeline_contracts.py`.

Reliability-смысл шага: теперь дальнейшая типизация governance/reporting может идти
постепенно. Мы уже ловим отсутствие обязательных полей, неверный `result_table` и
несогласованный governance-контракт до генерации HTML и перед reliability-аудитом.

## Завершённый этап: стабилизация Stage 2 без новых методологий

В этом проходе мы не добавляли CUPAC/sklearn-ML и не расширяли список методов. Вместо этого
закрыли методологический долг текущего ядра:

- A/B safety: auto-CUPED остаётся только exploratory diagnostic, заранее заданный
  `research_context.cuped_baseline` даёт publishable CUPED-интервал, `crossfit` честно
  помечен как not implemented.
- Multiple testing audit: отчёт теперь явно предупреждает, что Benjamini-Hochberg лучше
  интерпретируется при независимости или положительной зависимости проверок; скорректированный
  exploratory p-value не становится confirmatory result.
- Производные метрики: audit помечает группы похожих метрик как возможные семейства
  производных показателей, чтобы пользователь не читал их как независимые проверки.
- Статистический backend: `black_box_revelations_stats.py` использует optional
  `scipy.stats` для t-CDF/t-PPF, а при отсутствии SciPy возвращается к zero-dependency
  fallback на регуляризованной incomplete beta и двоичном поиске.
- DML: текущая ветка честно маркирована как `linear_nuisance_orthogonalized_ols`, а не как
  полноценный ML-DML с гибкими nuisance-моделями.
- DiD/TWFE family: вычисляемая DiD-ветка вынесена в `black_box_revelations_did.py`; TWFE
  остаётся navigation-only в registry/safety matrix.

Stage 2 закрыт в текущем состоянии: методологические долги стабилизированы, общий
validation harness и release harness проходят, а дальнейшие изменения считаются уже
частью Stage 3 или последующей методной полировки.
## Завершённый этап: Report Validation Harness 2.0

- В `validation_harness.py` добавлен продуктовый слой `run_report_validation_harness()`.
- Численный стенд 1.0 остаётся отдельным: он проверяет bias, coverage, power, type-I error и reference/stress layers.
- Стенд 2.0 проверяет готовые отчёты `reveal_dataframe()` по контракту `ReportPipelineExpectation`.
- Контракт фиксирует ожидаемый scenario, family, pipeline id, method, status, publication status и blocking reason codes.
- Покрыты идеальные ветки A/B, DiD, KM/Cox, OLS, logistic, Poisson, PSM/IPTW, DR, DML, IV, RD, ITS и Synthetic Control.
- Покрыты adversarial-остановки: weak IV, one-sided RD, short post-period ITS, Synthetic Control без доноров, DML без остаточной вариации, poor overlap, A/B SRM и differential attrition.
- Добавлен data-quality сценарий для SKU-like датафрейма со списками и numpy-массивами внутри ячеек.
- Добавлен writer `write_report_validation_report()` для сохранения `outputs/validation/report_validation_harness.json`.
- Добавлена `coverage_matrix`: компактное покрытие по методам, ideal/adversarial сценариям,
  проверенным blocking codes, publication statuses и упавшим сценариям.
- Добавлен writer `write_report_validation_markdown()` для сохранения
  `outputs/validation/report_validation_harness.md`.
- Тесты `tests/test_validation_harness.py` теперь проверяют оба слоя: старый численный контракт 1.0 и новый report contract 2.0.

Reliability-смысл шага: дальнейшие изменения HTML, routing, safety и распил методных модулей теперь можно проверять не только unit-тестами, но и поведением всего отчёта на эталонных и опасных сценариях.

## Завершённый этап: LLM provider-layer для open source

- Создан `black_box_revelations_llm.py`.
- Добавлен минимальный контракт `LLMProvider.generate_json(prompt, schema_name=...)`.
- Добавлен `OpenAICompatibleProvider` для OpenAI SDK и совместимых gateway: корпоративные gateway, GLM/vLLM/LiteLLM/Ollama-прокси и другие OpenAI-style endpoint.
- Добавлен `StaticLLMProvider` для deterministic tests, demo и notebook-сценариев без сетевого вызова.
- Prompt generation и JSON parsing вынесены из монолита в provider-layer.
- `reveal_dataframe(..., llm_provider=...)` стал рекомендуемым open source API.
- Legacy-вызов `api_token` + `llm_gateway` + `model` сохранён как совместимый shortcut.
- Одновременная передача `llm_provider` и legacy-параметров запрещена, чтобы не было неоднозначной конфигурации.
- Добавлены unit-тесты на provider contract и интеграционные тесты `reveal_dataframe` с mock provider.

Reliability-смысл шага: LLM-подключение стало расширяемой границей, а не корпоративной особенностью ядра. Сетевой вызов, prompt и parsing теперь можно тестировать отдельно, не затрагивая safety/governance расчёты.

## Завершённый этап: Stage 3 HTML UI/UX hardening

- В HTML добавлена верхняя sticky-навигация `report-nav` по крупным зонам отчёта: обзор, данные, вопросы, методы, пайплайны, диагностики, словарь.
- Основные зоны получили стабильные anchors: `overview`, `data`, `questions`, `methods`, `pipelines`, `diagnostics`, `glossary`.
- Табличная устойчивость усилена: широкие таблицы остаются внутри `table-wrap`, используют фиксированную раскладку и горизонтальный scroll.
- Вкладки пайплайнов получили fallback: если `featured_in_html` не проставлен, HTML всё равно показывает до трёх наиболее полезных пайплайнов.
- Словарь терминов теперь имеет стабильный HTML-раздел даже в отчётах без релевантных терминов.
- CSS обновлён для sticky navigation, mobile/wide layout, безопасных tab labels и более стабильного поведения длинного текста.
- Добавлен технический паспорт отчёта с версией библиотеки, флагами сборки, временем генерации и путём модуля.
- Интервальные графики получили раскрываемую крупную версию для случаев, где компактный SVG слишком мал.
- Блок `Визуальная подсказка` заменён на более честное `Быстрое сравнение`; для близких значений используется ранжированная таблица вместо почти одинаковых полос.
- Аудит множественного поиска теперь показывает человекочитаемый итог, а технические p-value скрывает в раскрываемый блок.
- Report Validation Harness 2.0 теперь проверяет HTML UX-инварианты: наличие навигации, anchors, responsive table wrappers, pipeline tabs, status badges, отсутствие технических JSON-path leakage.
- Добавлены reporting-тесты на навигацию и связку HTML UX checks с `run_report_validation_harness()`.

Reliability-смысл шага: визуальный слой стал проверяемым продуктовым контрактом. HTML всё ещё не принимает методологических решений, но теперь его читаемость, навигация и базовая layout-безопасность защищены тестами и report validation harness.

## Завершённый этап: Research-question trace и data-needed UX

- Каждый `research_question` после safety-аудита получает `question_trace`.
- Trace показывает цепочку: что увидела LLM или deterministic-навигация, какой вопрос
  сформулирован, какие методы-кандидаты есть, что разрешила safety matrix, что можно
  проверить сейчас и какой датафрейм нужен дальше.
- No-LLM режим больше не оставляет пустую карту вопросов: если LLM не подключена,
  вопросы строятся из `research_specifications`; если постановки нет, создаётся
  data-readiness вопрос.
- HTML-карточки вопросов получили сюжетный слой `Почему появился этот вопрос`,
  `Что можно проверить сейчас`, `Что разрешила матрица`, `Какой датафрейм нужен дальше`.
- Report Validation Harness 2.0 теперь проверяет наличие этих UX-инвариантов.

Reliability-смысл шага: LLM и deterministic-навигация стали объяснимыми для пользователя.
Отчёт показывает не только рекомендацию, но и происхождение вопроса, разрешённую
интерпретацию и следующий data collection шаг.

## Завершённый этап: safety edge hardening перед 0.3

- DiD pre-trend получил pooled within-group scale и корректную обработку полностью
  плоского pre-period.
- Governance удаляет effect metrics из всех остановленных пайплайнов, сохраняя
  только диагностические доказательства решения.
- Категориальные A/B guardrails не дублируют родительский minimum p-value в
  confirmatory Holm-family.
- Явные nested-роли из `research_context` отклоняются до method routing.
- Result tables используют единое отображение малых p-value.
- Method Validation Harness проверяет DiD pre-trend на повторных симуляциях и
  точный размер семейства категориального A/B guardrail.
- Report Validation Harness проверяет отсутствие inferential metrics у каждого
  скрытого adversarial-пайплайна и явный nested-context путь.

Следующий крупный этап остаётся архитектурным: миграция runtime-модулей в
`src/black_box_revelations/` с compatibility-слоем и проверкой wheel/sdist в чистом
окружении. Новые методы до завершения этой миграции не добавляются.
