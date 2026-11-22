# Архитектурный roadmap Black Box Revelations

## Цель

Архитектурная работа сохраняет простой базовый вызов, но допускает необязательный
предметный контекст:

```python
report = reveal_dataframe(
    df,
    column_descriptions=None,
    research_context=None,
)
```

Пользователь по-прежнему может передать только датафрейм. Описания и явные роли
помогают постановке вопроса, но не отключают проверки безопасности.

## Зафиксированные инварианты

До разделения монолита тестами защищены:

- матрица безопасности является единым источником итогового решения;
- технический статус расчёта отделён от методологического решения;
- остановленный расчёт скрывает оценки, интервалы и p-value;
- причинный черновик публикует оценку только со статусом `restricted`;
- непричинный черновик показывается как `shown_with_caveats`, а не `published`;
- причинная интерпретация не разрешается без `safety_decision = ready`;
- каждый метод имеет единый исследовательский контракт;
- эвристические пороги раскрываются в отчёте;
- идеальные сценарии проходят расчёт, adversarial-сценарии корректно останавливаются;
- публичная структура отчёта сохраняет обратную совместимость.
- причины остановки имеют стабильный код, категорию, источник и способ исправления;
- вычисленный результат, допустимый вывод и запрещённая интерпретация разделены.
- основная и альтернативные постановки проходят один `_finalize_research_pipelines`;
- матрица безопасности является единственным внутренним каталогом методов.

## Целевые внутренние границы

```text
reveal_dataframe
    |
    +-- profile
    |     профиль, типы, пропуски, ассоциации
    |
    +-- semantics
    |     гипотезы ролей, уровня строки и исследовательских постановок
    |
    +-- routing
    |     каталог методов, матрица безопасности, приоритеты
    |
    +-- methods
    |     технические расчёты и наблюдаемые диагностики
    |
    +-- governance
    |     контракты, блокировки, публикация результатов, reliability-аудит
    |
    +-- reporting
          текстовый и HTML-отчёт
```

LLM-разметка должна оставаться отдельным необязательным адаптером и не принимать
решения о блокировке или публикации результата.

Подробный порядок методологического усиления и сертификации методов описан в
[`RELIABILITY_ROADMAP.md`](RELIABILITY_ROADMAP.md).

## Порядок извлечения из монолита

1. Извлечь типизированные входные и выходные схемы и реестр эвристических правил.
2. Извлечь `governance`: применение безопасности, контракт публикации и аудит.
3. Извлечь генераторы синтетических сценариев и общий тестовый harness.
4. Извлечь независимые расчётные семейства без изменения их словарного результата.
5. Извлечь профилирование и маршрутизацию.
6. Последним извлечь HTML-рендеринг, потому что он зависит от всех контрактов.

После каждого шага должны проходить полный набор тестов и сравнение структурированных
отчётов на идеальных и adversarial-сценариях.

## Запрещённые изменения во время рефакторинга

- добавление новых методов;
- изменение порогов без отдельного обоснования и теста чувствительности;
- изменение estimand существующего пайплайна;
- ослабление блокировок ради более красивого отчёта;
- перенос причинных решений в LLM;
- удаление полей публичного отчёта без версии миграции.

## Текущий архитектурный шаг

Типизированные входные и ключевые выходные governance-контракты уже извлечены в
`black_box_revelations_contracts.py`. Публичный отчёт также содержит единый реестр
уровней поддержки методов и явную sampling policy.

Следующим кандидатом на физическое извлечение является слой `governance`, потому что он:

- общий для всех методов;
- уже описан единым контрактом;
- защищён инвариантными тестами;
- почти не зависит от деталей конкретных оценивателей.

Перед физическим извлечением `governance` осталось зафиксировать снимки публичной
структуры результата и перенести функции без изменения их контрактов.

В governance-слой теперь также входит аудит множественного поиска: классификация
режима анализа, семей проверок, BH/Holm-поправки и запрет подтверждающей интерпретации
исследовательских `p-value`.

Перед фиксацией snapshot-контрактов необходимо нормализовать NumPy-скаляры в
`research_pipelines`: сейчас отдельные вложенные диагностические значения могут быть
`numpy.int64` и не сериализуются стандартным `json.dumps` без дополнительного encoder.

A/B-паспорт является первым специализированным контрактом уровня `strict_candidate`.
При физическом извлечении методов он должен переехать вместе с A/B-оценщиком, а
общая публикационная блокировка SRM/attrition должна остаться в governance-слое.

## Завершённый архитектурный шаг: извлечение governance-публикации

Первый физический распил выполнен без изменения публичного API `reveal_dataframe()`:

- создан `black_box_revelations_governance.py`;
- из монолита вынесены `INFERENTIAL_RESULT_FIELDS`, `BLOCKING_REASON_RULES`,
  `normalize_blocking_reason`, `build_interpretation_contract` и
  `enforce_result_publication_contract`;
- удалён старый legacy-блок публикационного governance из `black_box_revelations.py`;
- монолит продолжает вызывать те же внутренние alias-имена
  `_enforce_result_publication_contract`, `_normalize_blocking_reason` и
  `_build_interpretation_contract`, поэтому внешний словарь отчёта не меняется;
- полный набор тестов и общий validation harness подтверждают сохранение поведения.

Следующий кандидат на извлечение — A/B-оцениватель вместе с его strict-candidate
паспортом. Method support registry можно вынести рядом, но только если это не смешает
архитектурную правку с изменением статусов методов.

## Завершённый архитектурный шаг: извлечение верхнеуровневого A/B evaluator

Второй физический распил выполнен без изменения публичного API и словаря отчёта:

- создан `black_box_revelations_ab.py`;
- верхнеуровневый evaluator `_build_group_comparison_pipeline` вынесен из монолита как
  `build_group_comparison_pipeline`;
- монолит сохраняет прежнее внутреннее имя `_build_group_comparison_pipeline`, но теперь
  оно является alias на A/B-модуль;
- SRM, attrition, CUPED, MDE, sequential audit, guardrails и strict-candidate паспорт
  продолжают попадать в отчёт в прежних ключах;
- на момент этого шага низкоуровневые статистические примитивы ещё оставались в монолите;
  следующим шагом они вынесены в отдельный toolkit.

Это была промежуточная, но полезная граница: A/B-оркестрация была отделена от общего файла,
после чего общий статистический toolkit был вынесен отдельно под теми же тестами.

## Завершённый архитектурный шаг: извлечение статистического toolkit

Третий физический распил выполнен как низкоуровневая, почти безрисковая граница:

- создан `black_box_revelations_stats.py`;
- из монолита вынесены `holm_adjustment`, `two_group_difference`, Wilson/Newcombe-интервалы,
  регуляризованная неполная beta-функция и CDF/PPF распределения Стьюдента;
- `black_box_revelations.py` сохраняет прежние внутренние alias-имена `_two_group_difference`,
  `_holm_adjustment`, `_wilson_interval`, `_student_t_cdf` и `_student_t_ppf`, поэтому старые ноутбуки
  и regression-тесты не ломаются;
- `black_box_revelations_ab.py` теперь импортирует Holm и сравнение двух групп напрямую из toolkit,
  а не получает их через runtime-контракт от монолита;
- `ab_validation.py` сверяет низкоуровневую статистику напрямую через `black_box_revelations_stats.py`.

Смысл шага: A/B, confidence intervals и будущие независимые сверки теперь опираются на один
проверяемый источник статистической математики. После этого A/B-specific helpers вокруг CUPED,
MDE, SRM, sequential audit и guardrails также вынесены в A/B-модуль.

## Завершённый архитектурный шаг: извлечение A/B-specific helpers

A/B-модуль теперь содержит не только верхнеуровневый evaluator, но и собственные диагностики:

- SRM и расчёт размеров групп назначения;
- differential outcome missingness;
- MDE текущего дизайна;
- experiment contract;
- sequential audit;
- exposure / exclusion / interference protocol audit;
- guardrail audit;
- strict-candidate certification;
- поиск randomization unit, baseline-кандидатов для CUPED и planned allocation;
- scoring и practical-effect label для A/B-сравнения.

`black_box_revelations.py` сохраняет старые underscore alias-имена, но больше не передаёт A/B helpers
через runtime-конфигурацию. После этого registry/каталог методов вынесен отдельным шагом; следующий
архитектурный кандидат - аккуратный распил простых регрессионных веток.

## Завершённый архитектурный шаг: извлечение method registry

Каталог методов вынесен в `black_box_revelations_methods.py`.

В модуль перенесены:

- `CALCULATION_SUPPORT`;
- `METHOD_LIBRARY_LINKS`;
- построение `method_support_registry`;
- фабрика публичного `MethodSupportContract`;
- канонизация названий методов и распространённых alias-ов;
- построение публичного списка методов из safety matrix;
- прикрепление готовых `method_contract` к pipelines и safety matrix.

Монолит сохраняет прежние alias-имена, но больше не является источником правды по уровню поддержки
методов. Большой `_build_method_contracts` пока остаётся в монолите как orchestration-слой: он зависит
от ролей, grain hypothesis, decision gates и уже рассчитанных pipelines. Его безопаснее выносить после
разделения регрессионных/причинных семейств или через отдельный builder с явным dependency contract.
## Завершённый архитектурный шаг: извлечение регрессионного семейства

Семейство простых регрессионных пайплайнов вынесено в
`black_box_revelations_regression.py`.

В модуль перенесены:

- `_build_ols_pipeline`, `_build_logistic_pipeline`, `_build_poisson_pipeline`;
- fit/design helpers для OLS, Logistic Regression и Poisson Regression;
- диагностики устойчивости, holdout-проверки, ROC/PR-AUC и Poisson exposure-routing;
- совместимые старые underscore alias-имена в `black_box_revelations.py`.

Это поведенческий распил без изменения публичного API `reveal_dataframe()` и без изменения
словаря отчёта. После следующего шага временный `configure_regression_runtime` удалён:
общие численные и routing helpers вынесены в `black_box_revelations_common.py`, а монолит
и регрессионный модуль импортируют их напрямую.

Зафиксированные проверки шага:

- `tests/test_regression_module_boundaries.py` проверяет, что регрессионные builders живут
  в новом модуле и совместимые alias-имена монолита смотрят туда же;
- регрессионный срез тестов OLS / Logistic / Poisson прошёл без изменения результатов;
- полный локальный набор тестов и общий validation harness должны проходить после каждого
  дальнейшего распила.

Следующий архитектурный кандидат — перейти к следующему семейству методов по той же схеме:
сначала boundary module, затем постепенное избавление от shared dependencies. Если общий
слой начнёт разрастаться, его можно будет разделить на `routing`, `numerics` и
`leakage_guards`.

## Завершённый архитектурный шаг: общий common-слой

Создан `black_box_revelations_common.py`.

В модуль вынесены:

- общие пороги `CAUSAL_HEURISTIC_THRESHOLDS`, `FORMULA_LIKE_CORRELATION_THRESHOLD`,
  `MAX_INFERENCE_ROWS`;
- `_safe_lstsq`, `_cluster_warning`, `_round_float`, `_first`, `_dedupe`;
- outcome-family routing: `_build_outcome_model` и `_looks_like_count_outcome`;
- leakage/formula guards для регрессионных и causal-веток;
- OLS stop/scoring helpers, которые нужны регрессионному модулю и старым alias-именам.

`black_box_revelations_regression.py` больше не имеет runtime-конфигурации. Граница защищена
обновлённым `tests/test_regression_module_boundaries.py`: тест проверяет, что regression
module и монолит используют один и тот же common helper source.

## Завершённый архитектурный шаг: извлечение survival-семейства

Survival-семейство вынесено в `black_box_revelations_survival.py`.

В модуль перенесены:

- Kaplan-Meier pipeline;
- Cox Proportional Hazards pipeline;
- диагностика Breslow ties;
- частичное правдоподобие Cox и PH-диагностика по остаткам Шёнфельда;
- duration/event routing и preflight-stop helpers;
- Greenwood log-log interval.

Монолит сохраняет старые underscore alias-имена, но больше не содержит тела KM/Cox-функций.
Survival-модуль импортирует общие пороги, `_dedupe`, `_round_float` и `_column_semantic_text`
из `black_box_revelations_common.py`, без runtime-конфигурации.

Граница защищена `tests/test_survival_module_boundaries.py` и survival/Cox-срезом тестов.

## Завершённый архитектурный шаг: извлечение профилирования

Детерминированный профиль датафрейма вынесен в `black_box_revelations_profile.py`.

В модуль перенесены:

- `_build_profile`;
- эвристика `measurement_stage`;
- определение почти константных колонок;
- определение базового типа колонки;
- ID-like и time-hint эвристики.

Монолит сохраняет старые underscore alias-имена, но больше не содержит тело
профилирования. Новый модуль не зависит от LLM, method routing, HTML-отчёта или
оценивателей; он использует только pandas и `_round_float` из common layer.

Граница защищена `tests/test_profile_module_boundaries.py` и полным regression-набором
отчётов.

## Завершённый архитектурный шаг: извлечение propensity / observational adjustment family

Наблюдательная корректировка вынесена в `black_box_revelations_propensity.py`.

В модуль перенесены:

- propensity preflight;
- общая подготовка propensity score, overlap и balance;
- PSM ATT nearest-neighbor внутри caliper;
- IPTW ATE со стабилизированными весами, ESS и балансом после взвешивания;
- Doubly Robust / AIPW;
- частично-линейный DML и линейные nuisance-прогнозы;
- family-helper для weighted mean/variance.

Монолит сохраняет старые underscore alias-имена, поэтому validation harness и старые
ноутбуки продолжают обращаться к прежним приватным именам. Модуль импортирует только
common helpers и не имеет обратной зависимости на `black_box_revelations.py`.

Граница защищена `tests/test_propensity_module_boundaries.py`, PSM/IPTW/DR/DML-срезом
`tests/test_reveal_dataframe.py` и общим validation harness.

## Завершённый архитектурный шаг: causal-common и causal design family

Общий причинный слой вынесен в `black_box_revelations_causal_common.py`.

В него перенесены:

- единый stopped-pipeline для причинных оценивателей;
- выбор небольшого набора числовых факторов сравнения;
- mean-effect interval для DR/DML/Synthetic Control и будущих причинных веток.

IV, Regression Discontinuity, Interrupted Time Series и Synthetic Control вынесены в
`black_box_revelations_causal_designs.py`.

В модуль перенесены:

- поиск кандидатов на инструмент, running variable и вмешательство;
- компактный 2SLS с диагностикой силы первого этапа;
- локальная линейная RD только при явном пороге;
- segmented ITS с проверкой точек до/после и автокорреляции остатков;
- Synthetic Control с неотрицательными весами доноров и pre-fit RMSPE.

Propensity-модуль теперь использует `black_box_revelations_causal_common.py` для общих
stop/interval helper-ов, поэтому PSM/IPTW/DR/DML и IV/RD/ITS/Synthetic Control больше не
дублируют причинную остановку. Монолит сохраняет прежние underscore alias-имена.

Граница защищена `tests/test_causal_designs_module_boundaries.py`, срезом
IV/RD/ITS/Synthetic тестов и общим validation harness.

## Завершённый архитектурный шаг: typed checkpoint для research pipelines

Создан `black_box_revelations_pipeline_contracts.py`.

Это не полный переход с `dict[str, Any]` на dataclass, а мягкий промежуточный слой:

- методы по-прежнему возвращают legacy-словари;
- после safety, governance, method contracts и multiple-testing audit каждый pipeline
  проходит `ResearchPipelineContract`;
- обязательные поля, `metrics`, `result_table` и `governance_contract` валидируются;
- неизвестные поля не теряются, а сохраняются как `extra`;
- наружу возвращается прежний словарь плюс компактный `pipeline_contract`.

Смысл шага: дальнейший распил может опираться на проверяемую схему pipeline, не ломая
ноутбуки и HTML-отчёты. Следующие шаги могут постепенно заменять `.get(...)` в
governance/reporting на typed-доступ.

Текущие внутренние потребители typed-доступа: reliability summary, синхронизация method
contracts и аудит множественного поиска. Последний уже читает id pipeline, метод,
постановку исследования, строки результата, diagnostics, publication и interpretation через
`ResearchPipelineContract`, а затем пишет поправки и governance обратно в legacy payload.

Граница защищена `tests/test_pipeline_contracts.py` и полным regression-набором.

## Завершённый архитектурный шаг: Stage 2 stabilization

Цель шага — не добавлять новые методологии, а отполировать уже существующие ветки.

Сделано:

- `black_box_revelations_stats.py` получил optional SciPy backend для t-CDF/t-PPF и
  zero-dependency fallback policy.
- DML в `black_box_revelations_propensity.py` явно маркирован как
  `linear_nuisance_orthogonalized_ols`; будущие sklearn backend'и описаны как контракт,
  но не считаются реализованными.
- `_apply_multiple_testing_audit` добавляет cautions про ограничения BH и группирует
  похожие метрики как возможные производные семейства.
- DiD-ветка вынесена в `black_box_revelations_did.py`; старая DiD-копия удалена из
  монолита, а `black_box_revelations.py` оставляет только compatibility alias'ы.
  TWFE остаётся navigation-only.

Следующие архитектурные долги после Stage 2: вынести routing/semantics и оставить
HTML/reporting последним крупным модулем.

## Завершённый архитектурный шаг: Stage 3 reporting hardening

Создан и стабилизирован выделенный HTML/reporting слой:

Граница:

- `black_box_revelations.py` собирает данные, контракты, пайплайны и governance;
- `black_box_revelations_reporting.py` превращает уже готовый `report dict` в single-file HTML;
- `black_box_revelations_reporting_components.py` содержит карточки, таблицы, вкладки,
  графики, микро-исследования и safety/method blocks;
- `black_box_revelations_reporting_styles.py` является единственным источником CSS;
- `black_box_revelations_reporting_glossary.py` является единственным источником словаря терминов.

Layout-инварианты Stage 3:

- широкие таблицы живут внутри `.table-wrap` и скроллятся по горизонтали внутри контейнера;
- карточки и grid-элементы имеют `min-width: 0`, чтобы длинный текст не растягивал сетку;
- ячейки таблиц используют `overflow-wrap: anywhere`;
- таблицы используют `table-layout: fixed`;
- result tables в pipeline-вкладках получают такой же scroll-контейнер, как общие таблицы;
- при наличии `estimate/coef + ci_low/ci_high` показывается SVG interval plot без внешних
  зависимостей;
- для тесных интервальных графиков доступен раскрываемый крупный график;
- визуальный fallback для близких значений использует ранжированное сравнение вместо
  одинаковых полос;
- аудит множественного поиска показывает человекочитаемый итог, а технические p-value
  прячет в раскрываемый блок;
- технические JSON-path не должны попадать в пользовательский текст отчёта.

Следующее усиление Stage 3: добавить screenshot/e2e-проверку HTML на ideal, adversarial
и боевых отчётах. Это следующий слой защиты визуального качества, а не блокер текущего
demo-ready состояния.

## Следующий структурный этап: пакет 0.3

Текущая поставка всё ещё использует плоский список `py-modules`. Переход на
`src/black_box_revelations/` намеренно не смешивается с методологическими исправлениями:
он меняет пути импортов, сборку wheel и границы публичного API.

Перед 0.3 нужно:

- перенести runtime-модули в единый пакет `black_box_revelations`;
- вынести release/validation harness и генераторы сценариев из корня `site-packages`
  либо поместить их в явный подпакет `black_box_revelations.validation`;
- сохранить временные compatibility-импорты для ноутбуков пользователей;
- добавить проверку wheel/sdist в чистом окружении и тест отсутствия лишних
  top-level модулей после установки;
- заменить кэш полного дерева альтернативных постановок на селективный routing,
  чтобы методы, не зависящие от изменившихся ролей, не пересчитывались повторно.

До выполнения этого этапа плоская упаковка и частичное повторение расчётов считаются
явно зарегистрированным архитектурным долгом, а не закрытым пунктом ревью.
