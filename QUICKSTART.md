# Quickstart

Этот файл нужен для первого запуска Black Box Revelations без чтения всей
спецификации. Цель: за 5 минут получить HTML-отчёт и понять, почему часть методов
может быть остановлена.

## 1. Установка

Из папки проекта:

```bash
pip install -e .
```

Для запуска с LLM через OpenAI-compatible gateway:

```bash
pip install -e ".[llm]"
```

Для разработки и тестов:

```bash
pip install -e ".[dev]"
```

## 2. Самый короткий запуск без LLM

```python
from black_box_revelations import reveal_dataframe

report = reveal_dataframe(
    df,
    html_path="black_box_revelations_report.html",
)

print(report["text"])
report["html"]
```

Этот режим полностью локальный. Он строит профиль датафрейма, матрицу безопасности,
исследовательские пайплайны, publication contract и HTML-отчёт. LLM не нужна.

Если ноутбук долго показывает только `[*]`, включите progress:

```python
report = reveal_dataframe(df, progress=True)
```

Так библиотека будет печатать крупные этапы: профиль, роли, LLM preflight, пайплайны, governance и сборку отчёта.

## 3. Запуск с LLM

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

Перед основным LLM-запросом библиотека делает preflight. Статус можно проверить так:

```python
report["llm_status"]
```

Сырые строки датафрейма в LLM не отправляются. В prompt попадают названия колонок,
агрегированный профиль, диагностики и ограниченный набор агрегированных связей.

## 4. Запуск через локальный Web UI

```bash
black-box-revelations-web
```

или:

```bash
python -m black_box_revelations_web
```

Откройте `http://127.0.0.1:8765/`, загрузите CSV, XLSX/XLS или Parquet-файл и
получите HTML-отчёт.

Рекомендуемый CSV для первого запуска:

- UTF-8;
- разделитель: запятая;
- одна строка = одна понятная единица наблюдения;
- плоские уникальные имена колонок;
- без вложенных списков и массивов в ячейках.

XLSX/Parquet тоже поддерживаются, если в текущем Python-окружении установлены
соответствующие pandas backends, например `openpyxl` для XLSX или `pyarrow` для
Parquet.

## 5. Как помочь навигатору понять данные

Минимально можно передать только `df`. Лучше добавить описания колонок:

```python
report = reveal_dataframe(
    df,
    column_descriptions={
        "user_id": "идентификатор пользователя",
        "created_at": "время события",
        "conversion": "факт целевого действия",
        "experiment_group": "группа эксперимента",
    },
)
```

Если нужно описать весь датасет и цель исследования, используйте
`research_context`:

```python
report = reveal_dataframe(
    df,
    research_context={
        "study_brief": "Данные про авторизацию пользователей.",
        "research_goal": "Найти гипотезы про успешность, стоимость и UX каналов.",
        "grain": "одна строка на попытку авторизации",
    },
)
```

`research_context` не отключает проверки безопасности. Он помогает сформулировать
вопрос, но не может заставить метод опубликовать небезопасный эффект.

## 6. Что делать, если метод заблокирован

Это нормальное поведение. `blocked` означает не "ошибка", а "текущий датафрейм не
доказывает нужный дизайн".

В отчёте смотрите:

- почему метод остановлен;
- какие предпосылки не подтверждены;
- какой датафрейм нужен;
- какие колонки или внешние правила надо добавить;
- можно ли сейчас сделать более простой описательный анализ.

Пример: для DiD навигатор может попросить панель `entity x time`, группу сравнения,
момент воздействия и проверку трендов до воздействия. Без этого DiD лучше не
публиковать, даже если в данных есть дата и флаг.

## 7. Следующий шаг после первого отчёта

Если отчёт получился, дальше обычно полезно:

1. Уточнить `grain`: что означает одна строка.
2. Добавить `column_descriptions`.
3. Передать `research_context` с целью исследования.
4. Посмотреть блок "Какой датафрейм нужен" для заблокированных методов.
5. Подготовить следующий датафрейм под один конкретный исследовательский маршрут.

Подробные примеры лежат в:

- [EXAMPLES.md](EXAMPLES.md)
- [RESEARCH_CONTEXT.md](RESEARCH_CONTEXT.md)
- [DATA_SHAPE_EXAMPLES.md](DATA_SHAPE_EXAMPLES.md)
- [LOCAL_WEB_UI.md](LOCAL_WEB_UI.md)
