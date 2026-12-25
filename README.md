# Black Box Revelations

**Русский** | [English](README.en.md)

[![PyPI](https://img.shields.io/pypi/v/black-box-revelations)](https://pypi.org/project/black-box-revelations/)
[![Downloads per month](https://img.shields.io/pypi/dm/black-box-revelations)](https://pypistats.org/packages/black-box-revelations)
[![GitHub Release](https://img.shields.io/github/v/release/Luckyenough64/black-box-revelations)](https://github.com/Luckyenough64/black-box-revelations/releases/latest)

[![CI](https://github.com/Luckyenough64/black-box-revelations/actions/workflows/ci.yml/badge.svg)](https://github.com/Luckyenough64/black-box-revelations/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License](https://img.shields.io/github/license/Luckyenough64/black-box-revelations)](LICENSE)

Black Box Revelations - Python-библиотека для первичного исследовательского навигатора по датафрейму.

Идея простая: пользователь передает `pandas.DataFrame`, а библиотека профилирует данные, ищет возможные исследовательские вопросы, проверяет применимость статистических и причинных методов, строит HTML-отчет и явно отделяет то, что можно посчитать, от того, что пока нельзя интерпретировать как доказательство.

![Превью HTML-отчета](docs/assets/report-preview.ru.svg)

## TL;DR

Black Box Revelations - safety-first research navigator для `pandas.DataFrame`.

Он не "открывает причинную истину". Вместо этого он:

1. профилирует датафрейм;
2. предлагает проверяемые исследовательские маршруты;
3. проверяет, какие методы применимы к текущей форме данных;
4. блокирует небезопасные статистические и причинные выводы;
5. генерирует standalone HTML-отчет с ограничениями интерпретации.

## Статус проекта

Текущий статус: experimental pre-release / research prototype.

Black Box Revelations не является causal oracle, AutoML-системой или заменой аналитика.
Библиотека помогает увидеть проверяемые исследовательские маршруты, ограничения методов
и недостающие данные, но финальная интерпретация остается ответственностью исследователя.

## Что делает библиотека

- строит безопасный профиль датафрейма без отправки сырых строк в LLM;
- определяет возможные роли колонок: метрики, воздействия, время, сущности, контроли;
- формирует исследовательские вопросы с LLM или без нее;
- проверяет применимость A/B, OLS, Logistic, Poisson, DiD/TWFE, PSM/IPTW, DML, Doubly Robust, IV, RD, ITS, Synthetic Control, Kaplan-Meier и Cox PH;
- блокирует методологически опасные выводы через единый publication contract;
- генерирует standalone HTML-отчет для Jupyter или браузера;
- объясняет, что увидела LLM, что она предложила и что разрешила матрица безопасности.

Язык HTML по умолчанию русский. Для английского обзора используйте
`report = reveal_dataframe(df, language="EN", html_path="report.html")`.
Регистр не важен. Обе версии используют одну разметку и одинаковые правила публикации.
Встроенные подписи переводятся локально. Код, исходные данные и неизвестные словарю
фразы могут оставаться на исходном языке. Для LLM язык пояснений запрашивается в основном вызове.

## Установка

В английских диагностиках **failed** означает провал выполненной проверки,
а **not checked** означает, что проверку не проводили. Неизвестный статус
не подтверждает прохождение проверки.

Из [PyPI](https://pypi.org/project/black-box-revelations/) для Python 3.10 и новее:

```bash
python -m pip install black-box-revelations
```

С поддержкой LLM:

```bash
python -m pip install "black-box-revelations[llm]"
```

### Установка из исходников

Из корня репозитория:

```bash
pip install -e .
```

С LLM-поддержкой через OpenAI-compatible SDK:

```bash
pip install -e ".[llm]"
```

Для разработки:

```bash
pip install -e ".[dev]"
```

## Локальный Web UI

После установки можно запустить локальный интерфейс:

```bash
black-box-revelations-web
```

По умолчанию он открывается на `http://127.0.0.1:8765/`, принимает CSV, XLSX/XLS
или Parquet-файл и строит HTML-отчёт без LLM. Лучший формат для первого запуска:
UTF-8 CSV с запятой, плоской структурой и уникальными именами колонок.
Поля для токена и gateway в UI намеренно отсутствуют:
pre-release интерфейс остаётся локальным no-LLM входом, а LLM-провайдеры
подключаются через Python API. Подробнее: [LOCAL_WEB_UI.md](LOCAL_WEB_UI.md).

## Быстрый старт

Самый короткий маршрут для первого запуска: [QUICKSTART.md](QUICKSTART.md).

Без LLM, API-ключа и внешнего gateway:

```python
from black_box_revelations import reveal_dataframe

report = reveal_dataframe(
    df,
    html_path="black_box_revelations_report.html",
)

print(report["text"])
report["html"]
report["research_pipelines"]
```

Если датафрейм большой и хочется видеть этап выполнения в Jupyter:

```python
report = reveal_dataframe(df, progress=True)
```

Для собственного logger можно передать callback:

```python
events = []
report = reveal_dataframe(df, progress=events.append)
```

Это полноценный режим: библиотека строит профиль, матрицу безопасности, пайплайны,
publication contract и HTML-отчет локально. LLM нужна только для дополнительной
семантической разметки и более свободных исследовательских вопросов. Подробнее:
[NO_LLM_MODE.md](NO_LLM_MODE.md). Готовые copy-paste сценарии запуска лежат в
[EXAMPLES.md](EXAMPLES.md).

## Требования к входному датафрейму

`reveal_dataframe()` ожидает обычный непустой `pandas.DataFrame` с плоскими и
уникальными именами колонок. На входе библиотека сразу отклоняет:

- датафрейм без строк или без колонок;
- `MultiIndex`-колонки;
- повторяющиеся имена колонок;
- имена, которые становятся дублями после приведения к строке, например `1` и `"1"`.

Это сделано специально: такие структуры заставляют pandas возвращать неоднозначные
колонки и часто приводят к непонятным ошибкам уже внутри методов. Вложенные значения
в ячейках, например списки или `numpy.ndarray`, не приводят к падению профиля, но
попадают в предупреждения отчёта: для моделирования их лучше заранее нормализовать
в атомарные признаки вроде `has_reason_109`, `reason_count` или `primary_reason`.

## LLM через OpenAI-compatible gateway

Legacy-вариант:

```python
from black_box_revelations import reveal_dataframe

report = reveal_dataframe(
    df,
    api_token="YOUR_TOKEN",
    llm_gateway="https://your-gateway.example/api/",
    model="your-model-name",
    html_path="black_box_revelations_report.html",
)
```

Provider-вариант:

```python
from black_box_revelations import reveal_dataframe
from black_box_revelations_llm import OpenAICompatibleProvider

provider = OpenAICompatibleProvider(
    api_key="YOUR_TOKEN",
    base_url="https://your-gateway.example/api/",
    model="your-model-name",
)

report = reveal_dataframe(df, llm_provider=provider)
```

Сырые строки датафрейма в LLM не отправляются. Prompt строится из агрегированного профиля, названий колонок, диагностик и ограниченного списка агрегированных связей.
Перед основным запросом библиотека делает короткий LLM preflight: проверяет, что provider, модель и ключ отвечают. Итог виден в `report["llm_status"]` и техническом паспорте HTML-отчёта.

## Подсказки по колонкам и контексту

Библиотека может работать только с датафреймом, но качество постановок растет, если передать описания колонок:

```python
report = reveal_dataframe(
    df,
    column_descriptions={
        "user_id": "идентификатор пользователя",
        "created_at": "дата события",
        "conversion": "факт целевого действия",
        "experiment_group": "группа A/B-теста",
    },
)
```

`column_descriptions` лучше использовать для смысла конкретных колонок. Если нужно
описать весь датасет своими словами, передайте свободные вводные в `research_context`:

```python
report = reveal_dataframe(
    df,
    column_descriptions={
        "user_id": "уникальный идентификатор пользователя",
        "auth_channel": "канал авторизации: sms, push, email, qr и так далее",
        "success": "успешно ли завершилась авторизация",
    },
    research_context={
        "study_brief": "Данные про надежность и экономику авторизации пользователей.",
        "research_goal": "Найти гипотезы про падение успешности, стоимость каналов и риски для UX.",
        "grain": "одна строка на попытку авторизации",
    },
)
```

`research_context` — строгий словарь. Неизвестные ключи отклоняются, чтобы опечатка
не меняла выводы молча. Контекст помогает навигатору, но не отключает safety-проверки.
Подробный справочник с примерами для A/B, DiD/TWFE, KM/Cox, PSM/IPTW/DR, IV, RD,
ITS, Synthetic Control, DML и регрессий лежит в [RESEARCH_CONTEXT.md](RESEARCH_CONTEXT.md).

Основные поля `research_context`:

| Поле | Когда заполнять |
| --- | --- |
| `study_brief` | Свободное описание датасета и предметной области. |
| `research_goal` | Что вы хотите понять или проверить. |
| `grain` | Что означает одна строка: пользователь-день, сессия, заказ, SKU-день, экспериментальная единица. |
| `outcome` | Главная метрика или событие, которое хочется объяснить. Должна быть колонкой датафрейма. |
| `treatment` | Воздействие, группа, флаг, канал или фактор сравнения. Должен быть колонкой датафрейма. |
| `entity` | Сущность для панели или кластеризации: пользователь, клиент, разработчик, SKU. |
| `time` | Временная колонка для DiD, ITS, Synthetic Control, trend checks. |
| `controls` | Список колонок-контролей, если вы заранее знаете корректные факторы до воздействия. |
| `duration`, `event` | Для Kaplan-Meier/Cox: длительность наблюдения и бинарный факт события. |
| `instrument` | Для IV: заранее известный инструмент. Не делает IV валидным сам по себе. |
| `running_variable` | Для RD: forcing/running variable вокруг порога. |
| `rd_cutoff` | Для RD: заранее заданное числовое значение порога назначения. |
| `intervention` | Для DiD/ITS/Synthetic Control: дата, флаг или колонка события/релиза. |
| `randomization_unit` | Для A/B: единица рандомизации, например `user_id`. |
| `planned_treatment_share` | Для A/B/SRM: заранее ожидаемая доля treatment-группы, например `0.5`. |
| `primary_method`, `primary_estimator` | Для подтверждающего анализа: заранее выбранный метод и оцениватель. |
| `secondary_metrics`, `guardrail_metrics` | Для A/B и множественных проверок: вторичные и защитные метрики. |
| `alpha`, `target_power` | Уровень значимости и целевая мощность для расчётов и аудита. |
| `analysis_looks`, `sequential_method`, `observed_information_fractions`, `observed_p_values` | Если эксперимент смотрели несколько раз по ходу накопления данных. |
| `exposure_column`, `exclusion_rule`, `interference_assumption` | Для A/B-аудита exposure, исключений и интерференции. |
| `cuped_baseline`, `cuped_mode` | Для CUPED: заранее заданная baseline-метрика и режим `auto`, `predeclared` или `crossfit`. |
| `debug_llm_raw_response` | Локальная отладка LLM-парсинга. По умолчанию `False`; сырой ответ LLM не попадает в публичный report payload и HTML. |
| `analysis_mode` | `exploratory` для поиска гипотез или `confirmatory` для заранее заданной проверки. |

Для подтверждающего анализа можно передать `research_context`:

```python
report = reveal_dataframe(
    df,
    research_context={
        "analysis_mode": "confirmatory",
        "primary_method": "A/B Test",
        "primary_estimator": "unadjusted_difference",
        "outcome": "conversion",
        "treatment": "experiment_group",
        "randomization_unit": "user_id",
        "planned_treatment_share": 0.5,
        "alpha": 0.05,
    },
)
```

Контекст помогает навигатору, но не отключает проверки безопасности.

## Как читать результат

Главный принцип: отчет не превращает корреляцию в причинный эффект.

- `ready` означает, что пайплайн прошел минимальные проверки для ограниченной интерпретации.
- `draft` означает, что метод можно рассматривать как черновой исследовательский маршрут.
- `blocked` означает, что навигатор остановил публикацию результата и объяснил, какие данные или предпосылки нужны дальше.

В блоке «Матрица безопасности методов» у каждого метода есть подсказка «Какой датафрейм нужен».
Она отвечает на практический вопрос: какой уровень строки, какие поля и какие подтверждения
нужны, чтобы метод перестал быть просто названием и стал проверяемым исследовательским
маршрутом. В Python-словаре это лежит в `report["method_safety_matrix"][*]["data_needed"]`.

Для обучения и подготовки данных есть готовые маленькие шаблоны:

```python
from data_shape_examples import available_data_shape_examples, make_example_dataframe

print(available_data_shape_examples())
df_ab = make_example_dataframe("ab_test")
df_did = make_example_dataframe("difference_in_differences")
```

Даже если метод рассчитан, итоговая строка с эффектом проходит через publication contract. Если контракт запрещает публикацию, отчет должен показывать причину остановки, а не красивый, но опасный коэффициент.

## Большие таблицы

В разделе «Данные» доступны 15 самых медленных колонок. Полный список:
`report["summary"]["column_timings"]`. Время подготовки включает проверку пропусков
и вложенности, частоты измеряются отдельно. Общее время также включает статистики.
Это локальные замеры, а не прогноз длительности следующего запуска.

Профиль подсказывает, когда пары Previous/текущий статус похожи на журнал переходов,
а счётчики могут зависеть от объёма. Это эвристики по именам, не доказательства.
Для A/B проверяйте отбор строк в `metrics.row_flow`. Без плановой доли SRM неизвестен,
а не провален. Если LLM недоступна в Jupyter, проверьте `sys.executable` и
`%pip show openai` именно в текущем ядре.

### Планирование ресурсов

Для воспроизводимого нагрузочного прогона без LLM:

```python
from validation_harness import run_load_validation
result = run_load_validation(rows=2_000_000, columns=167, memory_budget_mb=8192)
print(result["seconds"], result["runtime"]["rss_peak_mib"])
```

Стенд создаёт синтетические данные с компактными категориями до запуска
мониторинга. Бюджет не ограничивает память генератора. Успех означает
формирование отчёта, а не соблюдение норматива времени или памяти.

В Linux планировщик читает доступные лимиты и текущее потребление памяти
cgroup v1/v2. Если дополнительные буферы по оценке не помещаются в остаток,
расчёт останавливается до профилирования. Уже загруженный датафрейм повторно
не прибавляется. При отсутствии счётчиков остаётся явный бюджет пользователя.

```python
print(plan_resources(df)["container"])
runtime = report["resource_plan"]["runtime"]
print(runtime["rss_peak_mib"], runtime["cgroup_peak_mib"])
print(pd.DataFrame(runtime["stages"]))
```

Для примера импортируйте pandas как pd. HTML показывает этапы до рендеринга,
словарь также включает сборку и запись отчёта. RSS процесса и память cgroup
не складываются. В контейнере могут работать другие процессы; наблюдаемый
уровень cgroup не обязательно совпадает с метрикой всего пода Kubernetes.
Опрос раз в 50 мс может пропустить короткий пик. Замеры начинаются после загрузки данных.

При автопоиске прогнозный буфер учитывается для 150–500 000 строк.
Для отключённого прогноза передайте планировщику `full_prediction=False`,
для явного расчёта на большой таблице — `True`.

```python
from black_box_revelations import plan_resources, reveal_dataframe

print(plan_resources(df, full_prediction=True, memory_budget_mb=8192))
report = reveal_dataframe(
    df, large_data="auto", memory_budget_mb=8192,
    conformal="auto_full", progress=True,
)
print(report["resource_plan"])
```

Свыше 500 000 строк `auto` включает `bounded`. В этом режиме профиль строится
по всем строкам без проверки полных дублей. Проводится только основная постановка.
Дорогие методы откладываются: список в `resource_plan["deferred"]`.
OLS, Kaplan–Meier, Cox и IPTW доступны и в bounded при прохождении диагностик.
PSM по-прежнему отложен: расчёт вероятностей не заменяет подбор пар.
Установите `python -m pip install ".[monitor]"` для измерения RSS.
В `report["resource_plan"]["measurements"]` и HTML доступны время вызовов
и наблюдаемый пик RSS всего процесса с шагом около 50 мс. Это не точный
максимум и не изолированное потребление памяти методом. Без psutil есть только время.
Для прогноза по всем строкам отдельно подтвердите `conformal="auto_full"`.
Для проверки плана подтверждающего анализа добавьте `confirmatory=True` в plan_resources.

`large_data="full"` снимает ограничения планировщика на семейства и альтернативы,
но **не отменяет** внутренние ограничения методов и проверки безопасности.
Корреляции, разведочная логистическая и пуассоновская регрессии используют до
100 000 строк. В подтверждающем режиме эти регрессии откладываются свыше
100 000 входных строк. Осторожно: полный режим может быть очень медленным.

Бюджет в МиБ необязателен. Превышение оценки вызывает MemoryError до анализа.
Это не ограничитель памяти процесса: строки, вложенные объекты, число категорий,
временные копии и сторонние библиотеки могут увеличить фактический расход.
Оставляйте запас. Режим не меняет лимиты загрузки локального Web UI.

## Прогнозная неопределённость (опционально)

Для нестандартных имён можно описать колонку как «целевая метрика», а признак
как «известно до прогноза» в column_descriptions. При отсутствии знакомых
целей проверяется единственный подходящий бинарный кандидат на обучении.
Неоднозначность требует явного outcome. Проверьте смысл и доступность признаков.

Без пакета автопоиск оставит подсказку в `prediction_search` без пустой вкладки.
Для `ConformalConfig` и `auto_full` причина недоступности видна во вкладке.
Пропуски идентификаторов останавливают автопоиск, но не основной анализ.

Из корня проекта установите `python -m pip install ".[conformal]"`.
Теперь достаточно `report = reveal_dataframe(df)`. До профилирования и LLM
автопоиск фиксирует одну задачу по обучающим строкам. Например, для `cost`,
`weight` и `distance` он проверит прогноз стоимости. Итог находится в
`predictive_uncertainty`, причина пропуска в `prediction_search`.
Отключение: `conformal=None`. Без необязательных пакетов останется обычный отчёт.

По умолчанию автопоиск работает на 150–500 000 строках. Для больших таблиц
используйте `reveal_dataframe(df, conformal="auto_full", progress=True)`.
Это явное согласие на длительный расчёт и повышенный расход памяти без
подвыборки в прогнозной ветке. Остальные методы сохраняют свои ограничения.
Автопоиск предполагает независимость строк
при отсутствии распознанных ID и дат. При необходимости укажите `entity`
и `time` в research_context. Проверьте доступность признаков на момент прогноза:
по названиям нельзя исключить все утечки. Для явного управления:
До просмотра результатов задайте признаки, доступные на момент прогноза,
и колонку `part` со значениями `train`, `calibration`, `test`.
Для независимых строк можно заранее случайно разделить данные, например 60/20/20.

```python
from black_box_revelations import ConformalConfig, reveal_dataframe

cfg = ConformalConfig(
    task="auto", outcome="cost", features=("distance", "weight"),
    split="part", alpha=0.1, segment="region",
)
report = reveal_dataframe(df, conformal=cfg)
print(report["predictive_uncertainty"])
```

Вкладка «Прогнозная неопределённость» показывает покрытие и размер прогноза.
Необязательный `segment` допускает до 20 групп без пропусков на тесте:
в HTML попадут названия групп от 30 строк. Не передавайте персональные данные.
Режим `auto` использует только обучающие метки: 0/1 для классификации,
от 10 разных чисел для регрессии, иначе запрашивает явный выбор.
Убедитесь, что числа не являются кодами категорий.
Для полностью наблюдаемого числового исхода используется линейная регрессия,
для `task="binary"` (0/1) логистическая регрессия и множества классов LAC.
Укажите `entity` для проверки непересечения объектов и `time` для проверки
хронологии. Для цензурированных длительностей укажите `censored=True`: расчёт
будет заблокирован. Эти свойства не определяются автоматически.

При 90% нужно минимум 9 калибровочных строк для конечного порога, но это
не гарантирует стабильности. Сравнивайте фактическое покрытие на тесте
с шириной интервала или средним числом допустимых классов. Это не интервал
причинного эффекта. Разведочная часть отчёта видит весь датафрейм:
не используйте её для подбора признаков на том же тесте. Для отдельной
проверки без разведки вызовите `evaluate_conformal(df, cfg)` из
`black_box_revelations_conformal`.

## Документация

- [ALGORITHM_SPECIFICATION.md](ALGORITHM_SPECIFICATION.md) - подробная логика алгоритма, методологические ограничения и визуальная карта полного flow.
- [AGENTIC_ARCHITECTURE.md](AGENTIC_ARCHITECTURE.md) - границы LLM/agent слоя, traces и validation harness.
- [QUICKSTART.md](QUICKSTART.md) - запуск за 5 минут: no-LLM, LLM, Web UI и что делать с blocked-методами.
- [RESEARCH_CONTEXT.md](RESEARCH_CONTEXT.md) - полный справочник по `research_context` и примеры по методам.
- [NO_LLM_MODE.md](NO_LLM_MODE.md) - как использовать библиотеку без LLM и что при этом сохраняется.
- [EXAMPLES.md](EXAMPLES.md) - короткие воспроизводимые сценарии запуска.
- [LOCAL_WEB_UI.md](LOCAL_WEB_UI.md) - локальный Web UI для CSV без внешних web-зависимостей.
- [DATA_SHAPE_EXAMPLES.md](DATA_SHAPE_EXAMPLES.md) - примеры формы датафреймов для основных методов.
- [DATA_FLOW.md](DATA_FLOW.md) - поток данных от датафрейма до отчета.
- [RELIABILITY_ROADMAP.md](RELIABILITY_ROADMAP.md) - надежность, блокировки и план усиления.
- [ARCHITECTURE_ROADMAP.md](ARCHITECTURE_ROADMAP.md) - план распила монолита.
- [ROADMAP.md](ROADMAP.md) - ближайшие итерации до следующего pre-release.
- [SECURITY.md](SECURITY.md) - политика безопасности и приватности.
- [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) - критерии около-релизного состояния.
- [INDEPENDENT_REVIEW_PASS.md](INDEPENDENT_REVIEW_PASS.md) - независимый pre-release review-pass.
- [CHANGELOG.md](CHANGELOG.md) - история изменений.
- [docs/releases/v0.2.0.md](docs/releases/v0.2.0.md) - релизная заметка для версии `0.2.0`.
- [docs/releases/v0.2.1.md](docs/releases/v0.2.1.md) - быстрый reliability/UX fix с progress-логом и LLM preflight.
- [Версия 0.3.0](docs/releases/v0.3.0.md) - прогнозная неопределённость, большие таблицы и изменения при обновлении.
- [docs/releases/v0.2.2.md](docs/releases/v0.2.2.md) - hardening после строгого ревью: LLM-boundary, IV/DiD публикация результатов и release gates.
- [CONTRIBUTING.md](CONTRIBUTING.md) - правила contribution и контракт нового метода.

## Тесты

```bash
python -m pytest tests -q
```

На Windows в текущем рабочем окружении использовался Anaconda Python:

```powershell
C:\Python\anaconda3\python.exe -m pytest tests -q
```

Быстрая релизная проверка упаковки, документации и security-инвариантов:

```bash
python release_harness.py
```

Полный релизный прогон с тестами и validation harness:

```bash
python release_harness.py --tests --method-validation --report-validation
```

## Статус

Проект находится в MVP/pre-release состоянии. Он уже умеет строить полезные исследовательские отчеты, но не является автоматическим доказательством причинности. Его задача - ускорять путь аналитика к хорошей постановке, показывать риски и не давать уверенно публиковать методологически слабые выводы.
