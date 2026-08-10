# Black Box Revelations: system design review

Дата ревью: 6 июля 2026.

Этот документ фиксирует первый формальный проход по локальному skill
`black-box-revelations-system-design-review`. Ревью оценивает проект как ML/AI-систему,
а не только как набор Python-модулей.

## Scorecard

Evidence mode: `doc-and-repo`.

Project stage: сильный MVP / pre-release candidate.

Verdict: approve with concerns.

Worst-case mistake: пользователь принимает исследовательскую или предиктивную ассоциацию
за причинный эффект и запускает бизнес-решение без дизайна, который этот эффект
идентифицирует.

Top fix: продолжить укреплять численную сверку, user-facing data requirements и
snapshot/report assertions. Open-source release hygiene, privacy-hardening LLM
diagnostics и базовый agent-output validation закрыты отдельными проверяемыми gates.

| Dimension | Grade | Reason |
| --- | --- | --- |
| Problem framing | B+ | README и спецификация ясно описывают задачу: навигатор исследований, а не автоматический доказатель причинности. Персона пользователя и job-to-be-done понятны, но product-level success metrics пока не формализованы. |
| Causal safety | A- | Safety matrix, publication contract, blocked/draft/ready статусы и запрет causal overreach хорошо выражены в коде и документации. Остается риск неидеальной формулировки в LLM-тексте, но deterministic core держит финальное решение. |
| Data contract | A- | `column_descriptions`, `research_context`, grain/time/entity/outcome/treatment, safe table ops и публичные `data_shape_examples.py` покрывают основные риски формы данных. Дальше можно расширять доменные примеры. |
| LLM boundary | A- | LLM опциональна, работает через provider interface, legacy shortcut требует явный `model`, raw rows не отправляются, сырой LLM-output скрыт по умолчанию и доступен только через явный debug flag. |
| Agent boundary | A- | `AGENTIC_ARCHITECTURE.md` фиксирует роли, traces и no-bypass rule; `agent_validation.py` проверяет malformed/overclaiming/privacy-sensitive фикстуры. Runtime-агенты пока не внедрены, поэтому слой остается design-ready. |
| Validation harness | A- | 267 pytest-тестов, release harness, validation harness, ideal/adversarial reports. Следующий уровень - больше snapshot/report assertions и отдельный harness для LLM/agent outputs. |
| Method implementation | B+ | Методологическое ядро покрывает широкий набор дизайнов и имеет preflight/publication gates. Для open-source стоит продолжить независимую сверку численных backend'ов и edge cases. |
| Reporting UX | A- | HTML-отчеты стали продуктовым интерфейсом: вкладки, micro-studies, glossary, method matrix, traces и data-needed подсказки для методов. Остаются точечные UX-риски на больших таблицах/диагностиках. |
| Release readiness | B+ | `pyproject.toml`, optional extras, `LICENSE`, `MANIFEST.in`, `.gitignore` и release harness checks есть. Остается будущий выбор: flat-module distribution или package layout перед полноценной публикацией. |
| Maintenance | B | Roadmap и docs хорошо отражают историю решений. Нужно регулярно обновлять review artifact и добавить короткий policy, когда пересобирать reports/harness после изменений. |

Reusable takeaway: проект уже сильнее обычного MVP, потому что он считает не только
результаты, но и границы интерпретации. Главная дальнейшая работа - не добавлять новые
методы, а укреплять доверие: agent-output validation, численная сверка и ясные
user-facing data requirements.

## Evidence

Проверенный evidence set:

- `README.md`: quick start, LLM configuration, `research_context`, safe interpretation.
- `ALGORITHM_SPECIFICATION.md`: фактический алгоритм, LLM boundary, publication governance, full flow.
- `DATA_FLOW.md`: поток данных, LLM provider layer, method routing, governance.
- `SECURITY.md`: privacy posture, LLM prompt boundary, HTML report sensitivity.
- `RELEASE_CHECKLIST.md`: near-release criteria.
- `pyproject.toml`: dependencies, optional extras, packaged modules.
- Runtime modules: `black_box_revelations.py`, `black_box_revelations_llm.py`,
  `black_box_revelations_governance.py`, `black_box_revelations_contracts.py`,
  method modules and reporting modules.
- Tests: 20 test files, 263 test functions.
- Harness artifacts: `outputs/validation/release_harness.json`.

Verification run:

```text
C:\Python\anaconda3\python.exe -m pytest
263 passed in 172.02s

C:\Python\anaconda3\python.exe release_harness.py
outputs\validation\release_harness.json
decision: passed, 7/7 checks
```

## Findings

### Critical

На текущем evidence-pass критических блокеров не найдено.

Это не означает, что система production-ready для всех доменов. Это означает, что
просмотренные safety boundaries, LLM boundary и release harness не показывают
немедленного риска уровня "нельзя показывать демо" или "нельзя продолжать разработку".

### Major

#### 1. Невалидный LLM-ответ сохранялся как диагностический raw text

Evidence:

- `black_box_revelations_llm.py`: `parse_llm_json_response()` сохраняет `raw_text`;
- `black_box_revelations.py`: `_sanitize_llm_markup()` раньше перекладывал часть ответа в
  `diagnostic_raw_text` по умолчанию;
- `SECURITY.md` корректно предупреждает, что даже агрегированные metadata могут быть чувствительными.

Status: closed on 23 July 2026.

Why it matters:

Сырые строки датафрейма не отправляются в LLM, это хороший базовый контракт. Но сам LLM
может вернуть текст, который пересказывает чувствительные названия колонок, редкие
категории, бизнес-контекст или агрегаты. Если такой текст попадет в report payload,
это не raw-row leakage, но все равно privacy surface.

Fix:

- `raw_text` удаляется из публичного `llm_markup` как для валидного JSON, так и для
  невалидного ответа.
- `diagnostic_raw_text` появляется только при явном
  `research_context.debug_llm_raw_response=True`.
- В обычном HTML/report payload остаётся только факт fallback без сырого текста модели.

Test:

- `test_invalid_llm_text_does_not_become_an_insight`;
- `test_invalid_llm_text_can_be_debugged_only_with_explicit_flag`;
- `test_valid_llm_raw_text_is_removed_from_public_report_payload`;
- `test_invalid_llm_raw_text_is_hidden_from_public_report_by_default`;
- `test_invalid_llm_raw_text_debug_mode_is_explicit_in_research_context`.

#### 2. Open-source release surface была смешана с локальной лабораторной поверхностью

Status: mostly closed on 23 July 2026. Остался будущий архитектурный выбор:
оставаться на flat-module distribution или перейти к package layout перед полноценной
публикацией.

Evidence:

- В корне проекта присутствует большой `work/ecc`, который не относится к runtime
  `black-box-revelations`;
- `.gitignore` теперь исключает `work/`, `outputs/`, HTML-отчеты, notebooks/data и `.env`;
- `LICENSE` и `MANIFEST.in` добавлены;
- `pyproject.toml` уже задает flat-module distribution и optional extras.

Why it matters:

Для локальной разработки это допустимо. Для публикации пакетной или GitHub-версии это
создает риск случайно включить нерелизные материалы, чужой проектный контекст,
приватные outputs или сбить пользователей с толку.

Fix:

- Перед публичной публикацией отдельно решить, нужен ли переход к package layout.
- Поддерживать release harness проверкой на нерелизные top-level directories.

Test:

- `test_open_source_license_exists`;
- `test_manifest_excludes_local_lab_artifacts`;
- `test_gitignore_excludes_private_and_generated_artifacts`;
- `test_release_harness_checks_static_release_contract`.

#### 3. Agentic layer является design boundary, а не runtime/eval boundary

Status: design boundary documented on 23 July 2026.

Evidence:

- `AGENTIC_ARCHITECTURE.md` и локальный skill `black-box-revelations-system-design-review` фиксируют границы:
  агенты предлагают/критикуют, deterministic core публикует/блокирует;
- Runtime пока работает через `LLMProvider.generate_json()` и structured JSON;
- базовый `agent_validation.py` проверяет agent-output boundary на deterministic fixtures.

Why it matters:

Это правильное состояние для текущего этапа: не нужно торопиться встраивать агентов в
runtime. Если дальше появятся полноценные Research Question Agent, Causal Critic Agent
или Report Narrator Agent, текущий harness нужно расширить под typed contracts и
snapshot traces.

Fix:

- Расширить typed runtime contracts для agent outputs до внедрения runtime agents.
- Дополнить agent-output fixtures beyond MVP: disagreement, prompt leakage, unsafe narrator.
- Расширить report trace: "что увидел агент", "что предложил", "что разрешил safety core".

Test:

- `test_agent_question_cannot_raise_publication_status`;
- `test_causal_critic_missing_assumption_blocks_causal_language`;
- `test_agent_trace_is_redacted_and_schema_valid`;
- `test_agent_validation_harness_passes_core_adversarial_fixtures`.

### Minor

#### 1. Product success metrics не формализованы

Evidence:

- README хорошо объясняет назначение;
- roadmap описывает технические этапы;
- явных продуктовых критериев вроде "аналитик быстрее формулирует проверяемую гипотезу"
  или "меньше ложных causal claims на review" пока нет.

Fix:

- Добавить в roadmap или отдельный product brief 3-5 eval-oriented метрик:
  time-to-first-testable-question, false-causal-claim rate, blocked-method clarity,
  analyst usefulness score, report comprehension score.

#### 2. Data-needed guidance стала более системной

Status: base public examples closed on 23 July 2026.

Evidence:

- Отчеты подсказывают, какие данные нужны через `method_safety_matrix[*]["data_needed"]`;
- `DATA_SHAPE_EXAMPLES.md` и `data_shape_examples.py` дают canonical dataframe shapes;
- HTML method matrix показывает callout `Шаблон для старта` с `make_example_dataframe(...)`;
- method matrix и glossary помогают пользователю понять, почему метод остановлен.

Fix:

- Расширить примеры доменными вариантами: продуктовая авторизация, HRD, SKU/survival,
  маркетинговые эксперименты.
- Добавить сквозные ссылки из будущих доменных HTML-сценариев на соответствующие шаблоны.

## Good Decisions To Preserve

- Decision: deterministic core остается финальным судьей публикации результата.
  Evidence: publication contract и safety matrix описаны в README/spec/data flow.
  Why it helps: LLM может ошибаться в формулировках, но не может сама повысить уровень
  доказательности результата.

- Decision: LLM опциональна и подключается через provider interface.
  Evidence: `LLMProvider`, `OpenAICompatibleProvider`, `StaticLLMProvider`, optional
  `llm` extra.
  Why it helps: библиотека остается переносимой, тестируемой и пригодной для локальных
  или корпоративных gateway.

- Decision: no-LLM path является first-class.
  Evidence: `reveal_dataframe(df)` работает без LLM credentials; release harness
  проверяет optional dependency policy.
  Why it helps: open-source пользователь может начать без ключей, денег и сетевого доступа.

- Decision: validation harness включает ideal и adversarial scenarios.
  Evidence: `validation_harness.py`, `ideal_research_scenarios.py`, `outputs/ideal_reports`,
  `outputs/adversarial_reports`.
  Why it helps: проект проверяет не только "когда метод должен работать", но и "когда
  его нужно остановить".

## Questions

- Нужно ли сохранять диагностический raw LLM output где-либо по умолчанию?
  Why it changes the recommendation: если ответ "нет", это становится ближайшим privacy
  hardening task перед open-source.

- Хотим ли мы публиковать проект как flat-module distribution или перейти к package layout?
  Why it changes the recommendation: package layout упростит релизную поверхность и
  отделение runtime от локальных artifacts.

- Будет ли `work/ecc` оставаться в рабочей папке?
  Why it changes the recommendation: если да, release harness должен явно исключать
  нерелизные директории и проверять top-level surface.

## Prioritized Fix Plan

1. Privacy hardening for invalid LLM diagnostics: закрыто 23 July 2026.
   `raw_text` скрыт по умолчанию, `diagnostic_raw_text` доступен только через
   `research_context.debug_llm_raw_response=True`; обновлены tests, README, SECURITY
   и спецификация.

2. Open-source surface cleanup: закрыто для текущего flat-module pre-release.
   Добавлены `LICENSE`, `MANIFEST.in`, `.gitignore`-исключения и release-harness checks.
   Открытым остается только будущий выбор package layout перед полноценной публикацией.

3. Agentic architecture design doc and base harness: закрыто 23 July 2026.
   `AGENTIC_ARCHITECTURE.md` описывает роли, input/output contracts, traces и запрет
   на обход publication contract. `agent_validation.py` добавляет deterministic
   malformed/overclaiming/privacy-sensitive проверки. Следующий шаг - typed contracts
   и snapshot traces для будущих runtime agents.

4. Data-needed UX: базово закрыто 23 July 2026.
   `method_safety_matrix[*]["data_needed"]` и HTML method matrix показывают уровень строки,
   минимальную структуру, найденные поля и следующие шаги для разблокировки метода.

5. Independent review pass:
   запустить свежий агент/новую сессию с `$black-box-revelations-system-design-review`
   и минимальным контекстом: репозиторий, docs, tests, generated reports. Сравнить его
   findings с этим документом.

## Current Release Position

Проект можно считать готовым к внутреннему демо и дальнейшему pre-release hardening.

Для публичного open-source релиза рекомендуется сначала закрыть:

- explicit license;
- release surface cleanup;
- no raw invalid LLM diagnostic by default;
- отдельный agent-output validation plan перед runtime-агентами.

Главный продуктовый риск сейчас не в том, что библиотека "слишком слабая", а в том, что
она уже выглядит достаточно убедительно. Поэтому будущие улучшения должны усиливать
границы доверия, а не только расширять список методов.
