from __future__ import annotations

import pytest
import pandas as pd
import black_box_revelations_web as web

from black_box_revelations_web import (
    WebUIError,
    analyze_upload,
    build_error_html,
    build_index_html,
    build_local_doc_html,
    build_markdown_doc_html,
    parse_column_descriptions,
    parse_json_object,
    read_csv_upload,
    read_table_upload,
    render_markdown_body,
    resolve_csv_delimiter,
)


def test_web_index_explains_local_no_llm_mode() -> None:
    html = build_index_html()

    assert "Black Box Revelations" in html
    assert "Табличный файл" in html
    assert "CSV, XLSX/XLS и Parquet" in html
    assert "GitHub" in html
    assert "README" in html
    assert "Quickstart" in html
    assert "/docs/quickstart" in html
    assert "research_context" in html
    assert "/docs/research-context" in html
    assert "github.com/Luckyenough64/black-box-revelations/blob/main/RESEARCH_CONTEXT.md" not in html
    assert "Разделитель CSV" in html
    assert "Запятая" in html
    assert "Точка с запятой" in html
    assert "UTF-8" in html
    assert "Privacy-first режим" in html
    assert "по умолчанию не использует LLM" in html
    assert "api_key" not in html
    assert "api_token" not in html
    assert "llm_gateway" not in html


def test_web_error_html_escapes_user_controlled_message() -> None:
    html = build_error_html("<script>alert(1)</script>")

    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_inline_markdown_rejects_protocol_relative_links() -> None:
    html = web._render_inline_markdown("[опасная ссылка](//evil.example/path)")

    assert "href=" not in html
    assert "опасная ссылка" in html


def test_parse_optional_json_object_accepts_empty_value() -> None:
    assert parse_json_object("", "research_context") is None


def test_parse_optional_json_object_rejects_invalid_json() -> None:
    with pytest.raises(WebUIError, match="валидным JSON"):
        parse_json_object("{", "research_context")


def test_parse_optional_json_object_rejects_non_object() -> None:
    with pytest.raises(WebUIError, match="JSON-объектом"):
        parse_json_object("[1, 2]", "research_context")


def test_parse_column_descriptions_requires_string_values() -> None:
    with pytest.raises(WebUIError, match="column_descriptions"):
        parse_column_descriptions('{"x": 1}')


def test_read_csv_upload_accepts_csv_bytes() -> None:
    df = read_csv_upload(b"user_id,conversion\nu1,1\nu2,0\n", "demo.csv", 1024)

    assert list(df.columns) == ["user_id", "conversion"]
    assert len(df) == 2


def test_read_table_upload_accepts_excel_when_backend_is_available(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_read_excel(buffer: object, sheet_name: int = 0) -> pd.DataFrame:
        assert sheet_name == 0
        return pd.DataFrame({"user_id": ["u1"], "conversion": [1]})

    monkeypatch.setattr("black_box_revelations_web.pd.read_excel", fake_read_excel)

    df = read_table_upload(b"fake-xlsx", "demo.xlsx", 1024)

    assert list(df.columns) == ["user_id", "conversion"]
    assert len(df) == 1


def test_read_table_upload_accepts_parquet_when_backend_is_available(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_read_parquet(buffer: object) -> pd.DataFrame:
        return pd.DataFrame({"sku": [101], "availability": [1]})

    monkeypatch.setattr("black_box_revelations_web.pd.read_parquet", fake_read_parquet)

    df = read_table_upload(b"fake-parquet", "demo.parquet", 1024)

    assert list(df.columns) == ["sku", "availability"]
    assert len(df) == 1


def test_read_table_upload_explains_missing_excel_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_read_excel(buffer: object, sheet_name: int = 0) -> pd.DataFrame:
        raise ImportError("Missing optional dependency 'openpyxl'")

    monkeypatch.setattr("black_box_revelations_web.pd.read_excel", fake_read_excel)

    with pytest.raises(WebUIError, match="openpyxl"):
        read_table_upload(b"fake-xlsx", "demo.xlsx", 1024)


def test_read_table_upload_explains_missing_parquet_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_read_parquet(buffer: object) -> pd.DataFrame:
        raise ImportError("Unable to find a usable engine")

    monkeypatch.setattr("black_box_revelations_web.pd.read_parquet", fake_read_parquet)

    with pytest.raises(WebUIError, match="pyarrow/fastparquet"):
        read_table_upload(b"fake-parquet", "demo.parquet", 1024)


def test_read_csv_upload_accepts_semicolon_delimiter() -> None:
    df = read_csv_upload(
        "user_id;conversion\nu1;1\nu2;0\n".encode("utf-8"),
        "demo.csv",
        1024,
        delimiter=resolve_csv_delimiter("semicolon"),
    )

    assert list(df.columns) == ["user_id", "conversion"]
    assert len(df) == 2


def test_resolve_csv_delimiter_rejects_unknown_name() -> None:
    with pytest.raises(WebUIError, match="Неизвестный CSV-разделитель"):
        resolve_csv_delimiter("pipe")


def test_read_csv_upload_rejects_unsupported_extension() -> None:
    with pytest.raises(WebUIError, match="Формат файла не поддерживается"):
        read_csv_upload(b"abc", "demo.json", 1024)


def test_read_csv_upload_rejects_large_file() -> None:
    with pytest.raises(WebUIError, match="слишком большой"):
        read_csv_upload(b"a,b\n1,2\n", "demo.csv", 4)


def test_analyze_upload_returns_report_html_without_llm(tmp_path) -> None:
    report = analyze_upload(
        b"user_id,experiment_group,conversion,pre_activity,expected_treatment_share\n"
        b"u1,control,0,3,0.5\n"
        b"u2,treatment,1,4,0.5\n"
        b"u3,control,1,6,0.5\n"
        b"u4,treatment,1,5,0.5\n",
        "ab.csv",
        column_descriptions_json='{"conversion": "факт целевого действия"}',
        research_context_json=(
            '{"primary_method": "A/B Test", "outcome": "conversion", '
            '"treatment": "experiment_group", "randomization_unit": "user_id"}'
        ),
        delimiter_name="comma",
    )

    assert "html" in report
    assert "research_pipelines" in report
    assert "Black Box Revelations" in report["html"]


def test_local_research_context_doc_route_is_available_without_github_push() -> None:
    html = build_local_doc_html("/docs/research-context")

    assert "RESEARCH_CONTEXT.md" in html
    assert "study_brief" in html
    assert "<script>" not in html


def test_local_docs_fall_back_to_installed_wheel_resources(tmp_path, monkeypatch) -> None:
    empty_source = tmp_path / "source"
    installed_docs = tmp_path / "installed-docs"
    empty_source.mkdir()
    installed_docs.mkdir()
    (installed_docs / "README.md").write_text("# Документация из wheel", encoding="utf-8")
    monkeypatch.setattr(web, "ROOT", empty_source)
    monkeypatch.setattr(web, "INSTALLED_DOCS_ROOT", installed_docs)

    html = web.build_local_doc_html("/docs/readme")

    assert "Документация из wheel" in html


def test_local_quickstart_doc_route_is_available_without_github_push() -> None:
    html = build_local_doc_html("/docs/quickstart")

    assert "QUICKSTART.md" in html
    assert "Самый короткий запуск без LLM" in html
    assert "<script>" not in html


def test_local_docs_render_markdown_instead_of_raw_pre_block() -> None:
    html = build_local_doc_html("/docs/readme")

    assert "<h1>README.md</h1>" in html
    assert "<h1>Black Box Revelations</h1>" in html
    assert "<pre># Black Box Revelations" not in html
    assert "<li>" in html
    assert "</li>" in html


def test_markdown_doc_renderer_escapes_raw_html() -> None:
    html = build_markdown_doc_html("demo.md", "# Demo\n\n<script>alert(1)</script>\n\n`code`")

    assert "<h1>Demo</h1>" in html
    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<code>code</code>" in html


def test_markdown_doc_renderer_renders_tables() -> None:
    html = render_markdown_body(
        "| Поле | Тип | Зачем нужно |\n"
        "| --- | --- | --- |\n"
        "| `outcome` | `str` | Главная метрика |\n"
        "| `treatment` | `str` | Группа сравнения |\n"
    )

    assert '<div class="table-wrap">' in html
    assert "<table>" in html
    assert "<th>Поле</th>" in html
    assert "<td><code>outcome</code></td>" in html
    assert "| --- |" not in html


def test_research_context_doc_renders_field_table() -> None:
    html = build_local_doc_html("/docs/research-context")

    assert "<table>" in html
    assert "<th>Поле</th>" in html
    assert "<th>Тип</th>" in html
    assert "<td><code>study_brief</code></td>" in html
    assert "| --- | --- | --- |" not in html
