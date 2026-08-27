# Examples

Этот файл показывает короткие воспроизводимые сценарии запуска Black Box Revelations.
Все примеры маленькие и синтетические: они нужны, чтобы понять механику библиотеки,
а не доказать эффект в игрушечных данных.

## 1. Самый короткий запуск без LLM

```python
from black_box_revelations import reveal_dataframe
from data_shape_examples import make_example_dataframe

df = make_example_dataframe("ab_test")

report = reveal_dataframe(
    df,
    html_path="black_box_revelations_report.html",
)

print(report["text"])
report["html"]
```

Что произойдет:

- библиотека локально построит профиль датафрейма;
- определит возможные роли колонок;
- соберет матрицу безопасности методов;
- построит исследовательские пайплайны;
- сохранит standalone HTML-отчет.

LLM, API-ключ и внешний gateway для этого примера не нужны.

## 2. Подтверждающий A/B-сценарий

Если дизайн уже известен заранее, лучше передать его явно через `research_context`.
Так навигатор понимает, что это не свободный поиск гипотез, а заранее заданная проверка.

```python
from black_box_revelations import reveal_dataframe
from data_shape_examples import make_example_dataframe

df = make_example_dataframe("ab_test")

report = reveal_dataframe(
    df,
    html_path="ab_report.html",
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

report["method_safety_matrix"]
report["research_pipelines"]
```

Важно: `research_context` помогает задать дизайн, но не отключает проверки
безопасности. Если данные не похожи на корректный A/B-тест, результат останется
черновым или будет остановлен.

## 3. Описания колонок своими словами

Если названия колонок короткие или внутренние, добавьте `column_descriptions`.
Это не является доказательством причинности, но помогает роли и отчётные тексты
сделать понятнее.

```python
from black_box_revelations import reveal_dataframe
from data_shape_examples import make_example_dataframe

df = make_example_dataframe("survival_km_cox")

report = reveal_dataframe(
    df,
    html_path="survival_report.html",
    column_descriptions={
        "entity_id": "идентификатор объекта наблюдения",
        "duration_days": "сколько дней объект наблюдался до события или конца окна",
        "event_observed": "1 если событие произошло, 0 если наблюдение цензурировано",
        "group": "группа сравнения",
        "baseline_score": "фактор, измеренный до начала наблюдения",
    },
    research_context={
        "study_brief": "Проверяем различия во времени до события между группами.",
        "primary_method": "Kaplan-Meier",
        "duration": "duration_days",
        "event": "event_observed",
        "treatment": "group",
    },
)

print(report["text"])
```

## 4. LLM через OpenAI-compatible gateway

LLM-слой опционален. Он помогает формулировать исследовательские вопросы и
человеческие объяснения, но не принимает решение о публикации результата.

```python
from black_box_revelations import reveal_dataframe
from black_box_revelations_llm import OpenAICompatibleProvider
from data_shape_examples import make_example_dataframe

df = make_example_dataframe("difference_in_differences")

provider = OpenAICompatibleProvider(
    api_key="YOUR_TOKEN",
    base_url="https://your-gateway.example/api/",
    model="your-model-name",
)

report = reveal_dataframe(
    df,
    llm_provider=provider,
    html_path="did_report.html",
)
```

Сырые строки датафрейма в LLM не отправляются. Prompt строится из профиля,
названий колонок, агрегированных диагностик и ограниченного списка связей.

## 5. Посмотреть доступные формы датафреймов

```python
from data_shape_examples import available_data_shape_examples, data_shape_example

print(available_data_shape_examples())

shape = data_shape_example("propensity_matching")
print(shape["grain"])
print(shape["columns"])
print(shape["research_context_hint"])
```

Подробная шпаргалка по формам данных лежит в
[DATA_SHAPE_EXAMPLES.md](DATA_SHAPE_EXAMPLES.md), а полный справочник по
`research_context` — в [RESEARCH_CONTEXT.md](RESEARCH_CONTEXT.md).

## 6. Минимальный шаблон для Jupyter

```python
from IPython.display import HTML
from black_box_revelations import reveal_dataframe

report = reveal_dataframe(
    df,
    html_path="black_box_revelations_report.html",
)

HTML(report["html"])
```

Если HTML получился большим, удобнее открыть сохраненный файл в браузере.
