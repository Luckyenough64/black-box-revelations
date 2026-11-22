# Changelog

Все заметные изменения Black Box Revelations фиксируются в этом файле.

Формат следует идее [Keep a Changelog](https://keepachangelog.com/), а версии - SemVer
по мере взросления публичного API.

## Unreleased

### Changed

- Диагностики теперь управляют публикацией: провал pre-trend/placebo останавливает
  DiD, сильный baseline-дисбаланс останавливает A/B, а предупреждения снижают score.
- PSM, IPTW, DR и DML используют общий leakage-гейт; кросс-секционные оценщики
  останавливаются на панельных данных.
- Корреляционный скрининг использует детерминированную подвыборку, матричные
  Pearson/Spearman и Holm-поправку по всем парам.
- A/B различает явный, структурно распознанный и найденный только по имени дизайн.
- LLM prompt не содержит числовые min/max; OpenAI-compatible provider поддерживает
  fallback с Responses API на Chat Completions.
- RD принимает заранее заданный числовой `rd_cutoff`, а A/B-интервалы учитывают
  пользовательский `alpha`.
- IPTW использует Hájek sandwich variance, ITS - small-sample corrected HAC с
  t-инференцией, а validation harness вызывает production-оценщики IV и ITS.
- DiD-диагностики стали масштабно-инвариантными, поддерживают статическую группу с
  отдельной датой вмешательства и не публикуют общий эффект при staggered adoption.
- IV сохраняет происхождение инструмента: эвристически найденный кандидат остаётся
  `draft`, а для явно заданного сильного инструмента доступна HC0 sandwich-инференция.
- RD получил устойчивые машинные термы, rule-of-thumb bandwidth и точный биномиальный
  аудит баланса наблюдений около порога.
- ITS использует реальное календарное время и Newey-West HAC; при сильной остаточной
  автокорреляции неопределённость скрывается.
- Synthetic Control поддерживает бинарный intervention-флаг, настоящую проекцию весов
  на симплекс, аудит неполных доноров и placebo-in-space вместо iid-интервала.
- Validation harness проверяет simplex/placebo-контракт Synthetic Control и различает
  частичные диагностики от проваленных исполняемых gates.
- Report Validation Harness включает adversarial-проверки провала параллельной
  динамики DiD и сильного дисбаланса факторов до A/B-эксперимента; обе причины
  имеют стабильный код `diagnostic_failure`.
- Остановленные модели больше не сохраняют коэффициенты, интервалы и p-value в
  публичном техническом следе или графике; причины и решения диагностик остаются.

## 0.2.2 - 2026-09-07

### Changed

- LLM-boundary стал строже: prompt больше не передает сырые `top_values`, а публичные ошибки provider'а редактируют токены и внутренние gateway.
- LLM-insights больше не могут самостоятельно объявлять себя связанными с вычисленными evidence refs.
- IV-пайплайн публикует точечную 2SLS-оценку без p-value и доверительного интервала, пока MVP не считает корректную IV-инференцию.
- DiD-пайплайн согласует опубликованную оценку и интервал на уровне объектов.
- Release CLI возвращает ненулевой exit code, если сохраненный release-harness JSON имеет `decision=failed`.
- Validation harness теперь проваливает метод при красном исполняемом reference/stress gate.
- Confirmatory A/B-аудит дедуплицирует основной двухгрупповой контраст, не включает SRM и exploratory auto-CUPED в Holm-family.
- Исследовательские вопросы повторно синхронизируются с финальным статусом матрицы безопасности.
- Validation harness 1.1 раздельно сообщает smoke, reference и MVP calibration gate и не заявляет статистическую сертификацию.
- Локальная документация Web UI включается в wheel и доступна вне исходного checkout.
- Удалены 21 перекрытая legacy-реализация из главного orchestration-модуля; добавлен AST-инвариант против повторного появления такого мертвого кода.

### Fixed

- Cox останавливается при любой неположительной duration и не превращает
  невалидный логарифм времени в успешную PH-диагностику.
- Guardrail-метрики отделены от primary Holm-family; p-value остановленных моделей
  не участвуют в аудите множественного поиска.
- Вложенные list/array/dict-ячейки исключены из автоматически выбранных факторов.
- Малые p-value в HTML показываются как `< 0.0001`, а не как `0.0`.

- PSM safety-gate больше не превращает валидный `max_abs_smd=0.0` в аварийное значение.
- Датафреймы с нестроковыми именами колонок отклоняются понятной ошибкой до эвристик.
- Невалидная LLM-схема не попадает в карточки отчета как будто это валидный insight или method card.

## 0.2.1 - 2026-08-28

### Added

- `progress=True` и `progress=callback` для наблюдаемого запуска в Jupyter и скриптах.
- LLM preflight перед основным запросом к OpenAI-compatible provider.
- `llm_status` в report payload и HTML-паспорте отчёта.
- Отдельная release note `docs/releases/v0.2.1.md`.

### Changed

- Research-question trace теперь различает LLM-сформированные вопросы и локальные deterministic-вопросы при подключенной LLM.
- Prompt и HTML-формулировки аккуратнее используют термин `treatment`: в русском тексте это фактор сравнения или воздействие, а не медицинское лечение.

## 0.2.0 - 2026-08-27

### Added

- Подробный справочник `RESEARCH_CONTEXT.md` с полями контекста и примерами для основных методологических семей.
- Документ `NO_LLM_MODE.md`, который фиксирует no-LLM режим как полноценный поддерживаемый путь запуска.
- Документ `EXAMPLES.md` с короткими copy-paste сценариями для Jupyter, HTML-отчета, `research_context`, `column_descriptions` и OpenAI-compatible provider.
- Локальный Web UI `black-box-revelations-web` для загрузки CSV и построения HTML-отчета без LLM, описанный в `LOCAL_WEB_UI.md`.
- Ранний контракт формы входного датафрейма: пустые таблицы, `MultiIndex`-колонки, дубли имен и коллизии после приведения имен к строке отклоняются понятной ошибкой.

### Changed

- README сильнее ориентирован на новых пользователей: quickstart начинается с локального no-LLM запуска, отдельно описаны требования к датафрейму и ссылки на практические примеры.
- Release harness теперь проверяет наличие onboarding-документов, чтобы публичная поставка не теряла пользовательские инструкции.

## 0.1.0 - 2026-07-27

### Added

- Первый публичный research prototype.
- `reveal_dataframe(df, ...)` как основной Python API.
- Safety-first HTML-отчет с матрицей методов, микро-исследованиями и data-needed подсказками.
- Publication contract для разделения вычисленных результатов и допустимых интерпретаций.
- Поддержка A/B, CI, OLS, Logistic, Poisson, DiD/TWFE, PSM/IPTW, DR/AIPW, DML, IV, RD, ITS, Synthetic Control, Kaplan-Meier и Cox PH.
- Опциональный OpenAI-compatible LLM provider и no-LLM режим.
- Validation harness, agent-output validation harness и release harness.
- Документы `SECURITY.md`, `RELEASE_CHECKLIST.md`, `AGENTIC_ARCHITECTURE.md`, `DATA_SHAPE_EXAMPLES.md` и `INDEPENDENT_REVIEW_PASS.md`.

### Security

- Сырые строки датафрейма не отправляются в LLM.
- Сырой LLM-output скрыт из публичного report payload по умолчанию.
- HTML-отчеты и локальные outputs исключены из публикации.
