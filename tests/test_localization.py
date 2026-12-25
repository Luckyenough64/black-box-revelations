"""Проверки перевода, структуры и сохранности опубликованных результатов."""

import ast
from html import unescape
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import black_box_revelations_translations as translations
from black_box_revelations import ConformalConfig, reveal_dataframe
from black_box_revelations_reporting import format_html_report
from ideal_research_scenarios import ADVERSARIAL_SCENARIOS, SCENARIOS


def test_catalog():
    tree = ast.parse(Path(translations.__file__).read_text(encoding="utf-8"))
    catalog = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                   and node.targets[0].id == "_EN")
    assert len(catalog.keys) == len(translations._EN)
    forbidden = re.compile(
        r"\b(blackberry|quilt|quirky|fermentation|lamb|bye|owls|censorship|pipleins?|piplin[s]?|pipayne|"
        r"speaker[s]?|right-wing|security matrix|coupled with steam|censored surveillance)\b", re.I)
    for source, value in translations._EN.items():
        assert value.strip() and not re.search(r"[а-яё\d]", value, re.I), source
        assert not forbidden.search(value), (source, value)
        assert not re.search(r"\b(\w+)\s+\1\b", value, re.I), (source, value)
    for source, expected in {
        "Это черновая": "This is a draft", "Подобрано пар": "Matched pairs",
        "средняя абсолютная ошибка": "mean absolute error", "инференция": "inference",
        "пересечение групп": "group overlap", "правое цензурирование": "right censoring",
        "цензурированные наблюдения": "censored observations",
        "Не пройдены проверки параллельной динамики": "Parallel trends checks failed",
        "не проверен": "not checked", "неизвестно": "unknown",
        "недостаточно данных": "insufficient evidence", "не прошёл": "failed",
        "балл около порога": "score near the threshold",
        "эффект запуска без проверки динамика до события": "launch effect without checking pre-trends",
    }.items():
        assert translations._EN[source] == expected


def test_identifiers_and_counts():
    report = {"columns": [{"name": "у"}, {"name": "Оценка"}],
              "research_pipelines": [{"result_table": [{"segment": "Пока"}]}]}
    html = "<p>Подобрано пар: 12 из 30 treated-объектов.</p><td>Оценка</td><td>Пока</td>"
    assert translations.english_html(html, report) == (
        "<p>Matched pairs: 12 out of 30 treated units.</p><td>Оценка</td><td>Пока</td>")


def check_renderers(report):
    ru, en = (format_html_report(report, language=lang) for lang in ("ru", "en"))
    for pattern in (r"</?[a-zA-Z0-9-]+", r"<code.*?</code>", r"<script.*?</script>",
                    r"<style.*?</style>", r"\d+(?:[.,]\d+)*", r'(?:class|data-[\w-]+)="[^"]*"'):
        assert re.findall(pattern, unescape(ru), re.S) == re.findall(pattern, unescape(en), re.S)
    prose = re.sub(r"<code.*?</code>", "", en, flags=re.S)
    assert not re.search("[а-яё]", prose, re.I), re.findall("[а-яё]+", prose, re.I)[:12]


@pytest.mark.parametrize("factory", [*SCENARIOS.values(), *ADVERSARIAL_SCENARIOS.values()],
                         ids=[*SCENARIOS, *ADVERSARIAL_SCENARIOS])
def test_scenarios(factory):
    check_renderers(reveal_dataframe(factory()))


def test_prediction():
    x = np.arange(300) % 17
    df = pd.DataFrame({"x": x, "y": x + np.sin(x),
                       "part": np.repeat(["train", "calibration", "test"], 100)})
    report = reveal_dataframe(df, conformal=ConformalConfig("regression", "y", ("x",), "part"))
    assert report["predictive_uncertainty"]
    check_renderers(report)
