# Black Box Revelations: independent review pass

Дата: 23 июля 2026.

Evidence mode: `doc-and-repo`.

Стадия проекта: pre-release candidate для демо, внутреннего пилота и контролируемой open-source подготовки.

Вердикт: approve for demo / soft pre-release with monitored concerns.

Критических блокеров не найдено. Это не означает, что библиотека стала автоматическим доказателем причинности. Это означает, что на проверенном срезе кода, документации и release gates не найдено риска уровня "нельзя показывать демо" или "отчет системно публикует опасные причинные выводы без safety-контракта".

## Что проверялось

- Публичный API: `reveal_dataframe(df, ...)`, `column_descriptions`, `research_context`, legacy LLM-аргументы и `LLMProvider`.
- Privacy boundary: отсутствие сырых строк датафрейма в LLM-prompt, скрытие сырого LLM-ответа по умолчанию, явный debug-флаг.
- Causal safety boundary: safety matrix, `blocked` / `draft` / `ready`, publication contract, запрет повышать статус через LLM/agent output.
- Reporting UX: HTML-отчет, вкладки, data-needed подсказки, glossary, traces "что увидела LLM" и "что разрешила матрица".
- Validation layer: pytest, release harness, report validation, agent-output validation, public dataframe examples.
- Open-source hygiene: `LICENSE`, `MANIFEST.in`, `.gitignore`, optional `openai` extra, отсутствие очевидных committed secrets в root `.py` / `.md` / `.toml`.
- Документация: `README.md`, `ALGORITHM_SPECIFICATION.md`, `DATA_FLOW.md`, `AGENTIC_ARCHITECTURE.md`, `SECURITY.md`, `RELEASE_CHECKLIST.md`, roadmap-файлы.

## Проверки

В этом проходе выполнены:

```text
C:\Python\anaconda3\python.exe release_harness.py --agent-validation --report-validation
outputs\validation\release_harness.json

C:\Python\anaconda3\python.exe -m pytest tests\test_release_packaging.py tests\test_release_harness.py tests\test_agent_validation_harness.py tests\test_reporting_module.py -q
24 passed
```

Полный методологический harness и полный `pytest tests` должны запускаться перед тегом релиза или публичной публикацией, потому что independent review pass проверяет релизную поверхность и границы, а не заменяет численную сверку каждого метода.

## Итоговая оценка

| Измерение | Оценка | Комментарий |
| --- | --- | --- |
| Problem framing | B+ | Библиотека честно позиционируется как исследовательский навигатор, а не как машина причинных истин. |
| Causal safety | A- | Safety matrix и publication contract стали главным защитным слоем. LLM не может самостоятельно разрешить публикацию эффекта. |
| Data contract | A- | `research_context`, `column_descriptions`, safe table ops и data-shape examples закрывают большую часть рисков формы данных. |
| LLM boundary | A- | LLM опциональна, provider-compatible, raw output скрыт по умолчанию. |
| Agent boundary | B+ | Архитектура и harness есть, но runtime agent contracts пока остаются design-ready, а не полноценной агентной системой. |
| Validation | A- | Есть release, report, agent и method harness. Следующий уровень - больше snapshot-инвариантов на HTML и доменные отчеты. |
| Reporting UX | A- | Отчет уже похож на продуктовый интерфейс. Остаточный риск - длинные таблицы и перегрузка новичка в сложных методах. |
| Open-source hygiene | B+ | Лицензия, manifest, optional extras и gitignore есть. Перед публикацией нужно решить flat-module vs package-layout. |
| Maintainability | B+ | Распил монолита заметно продвинулся, но reporting и orchestration еще остаются самыми тяжелыми зонами. |

## Findings

### Critical

Критических блокеров не найдено.

### Major

#### 1. Independent review не должен заменять validation harness

Status: accepted risk.

Почему важно: ревью проверяет архитектурную согласованность и релизную поверхность, но не доказывает корректность p-value, доверительных интервалов, bootstrap/Monte Carlo или edge cases каждого метода.

Что делать: перед релизным тегом запускать полный `pytest tests`, `release_harness.py --tests --method-validation --report-validation --agent-validation` и пересобирать ideal/adversarial reports после изменений методологической логики.

#### 2. Agent layer пока design-ready, а не runtime-agent platform

Status: acceptable for current release stage.

Почему важно: документация уже описывает Research Question Agent, Causal Critic Agent и Report Narrator Agent. Сейчас это корректно как архитектурная граница и validation harness, но не как обещание автономных production-агентов.

Что делать: если агенты станут runtime-компонентами, сначала ввести typed contracts для agent outputs, snapshot traces и adversarial fixtures для каждого агентного шага.

### Minor

#### 1. Release commands стоит разделить на fast и full

Status: follow-up.

Почему важно: полный method-validation может быть тяжелым, а быстрый pre-commit/review контур должен оставаться дешевым.

Что делать: в будущем добавить два профиля в release harness: `--profile fast` и `--profile full`, либо явно документировать короткую и полную команды.

#### 2. Static secret scan остается поверхностным

Status: accepted risk for MVP.

Почему важно: текущий release harness сканирует root `.py`, `.md`, `.toml`; он ловит очевидные токены, но не является полноценным secret scanning инструментом.

Что делать: перед публичным GitHub-релизом дополнить внешним secret scanner или CI-проверкой, а локальные HTML/data artifacts продолжать держать вне пакета.

#### 3. Domain examples полезно расширить

Status: follow-up.

Почему важно: базовые data-shape examples учат форме методов, но пользователю легче начать с доменных шаблонов: авторизация, HRD, SKU/survival, чатботы.

Что делать: добавить доменные примеры без приватных данных и без попытки лечить конкретные боевые датасеты.

## Остаточные риски

- Пользователь может прочитать `draft` как рекомендацию запускать метод без дизайна. Смягчение уже есть через статусы, data-needed подсказки и forbidden conclusions, но формулировки нужно продолжать полировать.
- LLM может предложить убедительную гипотезу с красивым текстом. Смягчение: safety core и publication contract не доверяют LLM как источнику доказательства.
- Большие датафреймы могут требовать sampling, safe table ops и осторожного UX. Смягчение уже частично есть, но performance profile стоит проверять на отдельных сценариях.
- HTML остается локальным sensitive artifact: даже без raw LLM output отчет может содержать названия колонок, агрегаты и бизнес-контекст.

## Good Decisions To Preserve

- Deterministic core решает, что можно публиковать; LLM только предлагает и объясняет.
- Blocked method всегда должен говорить, какие данные или предпосылки нужны дальше.
- `research_context` помогает маршрутизации, но не отключает safety gates.
- OpenAI-compatible provider остается опциональным, чтобы библиотека работала без LLM.
- Data-needed UX и examples должны жить рядом с методологическими блокировками, а не отдельной справкой, которую никто не откроет.

## Следующие шаги

1. Запустить полный release harness перед демо-пакетом и сохранить свежие validation artifacts.
2. Продолжить HTML snapshot/report assertions: вкладки, таблицы, графики, отсутствие переполнений и понятные empty states.
3. Расширить agent-output validation для будущих runtime agents: disagreement, leakage, overclaiming, malformed JSON, unsafe narrator.
4. Добавить доменные public examples для авторизации, HRD, SKU/survival и чатботов.
5. Перед публичным open-source релизом принять решение по layout: оставить flat modules или перейти к package directory.
