# Changelog

Все заметные изменения Black Box Revelations фиксируются в этом файле.

Формат следует идее [Keep a Changelog](https://keepachangelog.com/), а версии - SemVer
по мере взросления публичного API.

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
