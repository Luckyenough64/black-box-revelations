"""Локальный Web UI для Black Box Revelations без внешних web-зависимостей."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import sysconfig
from email.parser import BytesParser
from email.policy import default
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd

from black_box_revelations import reveal_dataframe


ROOT = Path(__file__).resolve().parent
INSTALLED_DOCS_ROOT = Path(sysconfig.get_path("data")) / "black_box_revelations_docs"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_MAX_UPLOAD_MB = 25
SUPPORTED_UPLOAD_EXTENSIONS = {".csv", ".xlsx", ".xls", ".parquet"}
CSV_DELIMITERS = {
    "comma": ",",
    "semicolon": ";",
    "tab": "\t",
}
LOCAL_DOC_ROUTES = {
    "/docs/readme": "README.md",
    "/docs/quickstart": "QUICKSTART.md",
    "/docs/research-context": "RESEARCH_CONTEXT.md",
    "/docs/local-web-ui": "LOCAL_WEB_UI.md",
}
SAFE_LINK_SCHEMES = ("http://", "https://", "/", "#")


class WebUIError(ValueError):
    """Понятная ошибка локального Web UI."""


def build_index_html() -> str:
    """Возвращает стартовую страницу локального интерфейса."""
    return """<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Black Box Revelations</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f5f7fb;
      --panel: #ffffff;
      --ink: #152033;
      --muted: #657084;
      --line: #d8deea;
      --accent: #2357d9;
      --accent-soft: #e8eefc;
      --danger: #9b1c1c;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font: 15px/1.5 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--ink);
      background: var(--bg);
    }
    main {
      width: min(960px, calc(100% - 32px));
      margin: 40px auto;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 28px;
      box-shadow: 0 18px 50px rgba(30, 44, 80, 0.08);
    }
    h1 {
      margin: 0 0 8px;
      font-size: 30px;
      letter-spacing: 0;
    }
    p { margin: 0 0 16px; color: var(--muted); }
    .links {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 16px;
    }
    .links a {
      color: var(--accent);
      background: #f2f5fc;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 8px 10px;
      text-decoration: none;
      font-weight: 800;
    }
    form { display: grid; gap: 18px; margin-top: 24px; }
    label { display: grid; gap: 8px; font-weight: 700; }
    label span { color: var(--muted); font-weight: 500; }
    input[type="file"], select, textarea {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      padding: 12px;
      color: var(--ink);
      font: inherit;
    }
    textarea {
      min-height: 118px;
      resize: vertical;
      font-family: ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace;
      font-size: 13px;
    }
    button {
      width: fit-content;
      border: 0;
      border-radius: 8px;
      background: var(--accent);
      color: #fff;
      padding: 12px 18px;
      font-weight: 800;
      cursor: pointer;
    }
    button:hover { filter: brightness(0.96); }
    .note {
      display: grid;
      gap: 8px;
      margin-top: 22px;
      padding: 14px;
      border: 1px solid #c7d4f6;
      border-radius: 8px;
      background: var(--accent-soft);
      color: #24385f;
    }
    .note p { color: #24385f; margin: 0; }
    .error { color: var(--danger); }
    code { background: rgba(21, 32, 51, 0.07); padding: 2px 5px; border-radius: 5px; }
  </style>
</head>
<body>
  <main>
    <h1>Black Box Revelations</h1>
    <p>Локальный интерфейс для быстрого запуска исследовательского навигатора по табличному файлу.</p>
    <div class="links" aria-label="project-links">
      <a href="https://github.com/Luckyenough64/black-box-revelations" rel="noreferrer">GitHub</a>
      <a href="/docs/readme">README</a>
      <a href="/docs/quickstart">Quickstart</a>
      <a href="/docs/research-context">research_context</a>
      <a href="/docs/local-web-ui">Web UI help</a>
    </div>
    <form method="post" action="/analyze" enctype="multipart/form-data">
      <label>
        Табличный файл
        <span>Поддерживаются CSV, XLSX/XLS и Parquet. Лучший формат для первого запуска: UTF-8 CSV с запятой.</span>
        <input name="dataset" type="file" accept=".csv,.xlsx,.xls,.parquet,text/csv,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,application/vnd.ms-excel,application/octet-stream" required>
      </label>
      <label>
        Разделитель CSV
        <span>Применяется только к CSV. По умолчанию ожидается запятая. Для Excel-выгрузок из русской локали часто нужен вариант с точкой с запятой.</span>
        <select name="delimiter">
          <option value="comma" selected>Запятая: ,</option>
          <option value="semicolon">Точка с запятой: ;</option>
          <option value="tab">Tab</option>
        </select>
      </label>
      <label>
        Описания колонок JSON, опционально
        <span>Например: {"user_id": "пользователь", "conversion": "факт конверсии"}.</span>
        <textarea name="column_descriptions" placeholder="{ }"></textarea>
      </label>
      <label>
        Research context JSON, опционально
        <span>Например: {"grain": "одна строка на пользователя", "outcome": "conversion"}.</span>
        <textarea name="research_context" placeholder="{ }"></textarea>
      </label>
      <button type="submit">Построить отчёт</button>
    </form>
    <section class="note" aria-label="privacy">
      <p><strong>Privacy-first режим:</strong> Web UI запускается локально и по умолчанию не использует LLM.</p>
      <p>Сырые строки не отправляются внешним провайдерам; HTML-отчёт строится в этом процессе Python.</p>
      <p>Для очень больших файлов лучше запускать Python API: там проще читать Parquet, контролировать sampling и заранее агрегировать данные.</p>
    </section>
  </main>
</body>
</html>"""


def _render_inline_markdown(text: str) -> str:
    """Рендерит безопасный минимум inline Markdown."""
    escaped = escape(text)

    def replace_link(match: re.Match[str]) -> str:
        label = match.group(1)
        href = match.group(2)
        if href.startswith("//") or not href.startswith(SAFE_LINK_SCHEMES):
            return label
        return f'<a href="{escape(href, quote=True)}" rel="noreferrer">{label}</a>'

    escaped = re.sub(r"!\[([^\]]*)\]\(([^\s)]+)\)", r'<span class="md-image-ref">\1</span>', escaped)
    escaped = re.sub(r"\[([^\]]+)\]\(([^\s)]+)\)", replace_link, escaped)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    return escaped


def _is_markdown_table_separator(line: str) -> bool:
    """Проверяет separator-строку Markdown-таблицы."""
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells)


def _split_markdown_table_row(line: str) -> list[str]:
    """Разбивает простую Markdown-строку таблицы на ячейки."""
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _render_markdown_table(lines: list[str], start_index: int) -> tuple[str | None, int]:
    """Рендерит простую Markdown-таблицу, если она начинается с текущей строки."""
    if start_index + 1 >= len(lines):
        return None, start_index
    header_line = lines[start_index].strip()
    separator_line = lines[start_index + 1].strip()
    if "|" not in header_line or not _is_markdown_table_separator(separator_line):
        return None, start_index

    headers = _split_markdown_table_row(header_line)
    if not headers:
        return None, start_index

    rows: list[list[str]] = []
    index = start_index + 2
    while index < len(lines):
        candidate = lines[index].strip()
        if not candidate or "|" not in candidate:
            break
        cells = _split_markdown_table_row(candidate)
        if len(cells) < len(headers):
            cells = [*cells, *([""] * (len(headers) - len(cells)))]
        rows.append(cells[: len(headers)])
        index += 1

    head = "".join(f"<th>{_render_inline_markdown(cell)}</th>" for cell in headers)
    body = "\n".join(
        "<tr>" + "".join(f"<td>{_render_inline_markdown(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    html = (
        '<div class="table-wrap">'
        "<table>"
        f"<thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody>"
        "</table>"
        "</div>"
    )
    return html, index


def render_markdown_body(markdown_text: str) -> str:
    """Рендерит безопасное подмножество Markdown для локальных документов."""
    html_parts: list[str] = []
    list_open = False
    code_open = False
    code_lines: list[str] = []
    lines = markdown_text.splitlines()

    def close_list() -> None:
        nonlocal list_open
        if list_open:
            html_parts.append("</ul>")
            list_open = False

    def close_code() -> None:
        nonlocal code_open, code_lines
        if code_open:
            html_parts.append(f"<pre><code>{escape(chr(10).join(code_lines))}</code></pre>")
            code_open = False
            code_lines = []

    index = 0
    while index < len(lines):
        raw_line = lines[index]
        line = raw_line.rstrip()
        if line.strip().startswith("```"):
            if code_open:
                close_code()
            else:
                close_list()
                code_open = True
                code_lines = []
            index += 1
            continue
        if code_open:
            code_lines.append(raw_line)
            index += 1
            continue

        stripped = line.strip()
        if not stripped:
            close_list()
            index += 1
            continue

        table_html, next_index = _render_markdown_table(lines, index)
        if table_html:
            close_list()
            html_parts.append(table_html)
            index = next_index
            continue

        heading = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if heading:
            close_list()
            level = len(heading.group(1))
            html_parts.append(f"<h{level}>{_render_inline_markdown(heading.group(2))}</h{level}>")
            index += 1
            continue

        bullet = re.match(r"^[-*]\s+(.+)$", stripped)
        if bullet:
            if not list_open:
                html_parts.append("<ul>")
                list_open = True
            html_parts.append(f"<li>{_render_inline_markdown(bullet.group(1))}</li>")
            index += 1
            continue

        numbered = re.match(r"^\d+\.\s+(.+)$", stripped)
        if numbered:
            close_list()
            html_parts.append(f"<p>{_render_inline_markdown(stripped)}</p>")
            index += 1
            continue

        close_list()
        html_parts.append(f"<p>{_render_inline_markdown(stripped)}</p>")
        index += 1

    close_code()
    close_list()
    return "\n".join(html_parts)


def build_markdown_doc_html(title: str, markdown_text: str) -> str:
    """Показывает локальный Markdown как безопасно отрендеренный документ."""
    body = render_markdown_body(markdown_text)
    return f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    body {{
      margin: 0;
      font: 15px/1.55 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: #152033;
      background: #f5f7fb;
    }}
    main {{
      width: min(1040px, calc(100% - 32px));
      margin: 32px auto;
      background: #fff;
      border: 1px solid #d8deea;
      border-radius: 8px;
      padding: 24px;
    }}
    h1 {{ margin: 0 0 16px; font-size: 24px; }}
    h2 {{ margin: 28px 0 10px; font-size: 20px; }}
    h3 {{ margin: 22px 0 8px; font-size: 17px; }}
    p, li {{ color: #334155; }}
    ul {{ margin: 0 0 16px 22px; padding: 0; }}
    li {{ margin: 6px 0; }}
    a {{ color: #2357d9; font-weight: 700; }}
    code {{
      background: rgba(21, 32, 51, 0.07);
      border-radius: 5px;
      padding: 2px 5px;
      font-family: ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace;
      font-size: 0.92em;
    }}
    pre {{
      white-space: pre-wrap;
      word-break: break-word;
      background: #f8fafc;
      border: 1px solid #d8deea;
      border-radius: 8px;
      padding: 16px;
      overflow: auto;
    }}
    pre code {{ background: transparent; padding: 0; }}
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
      margin: 14px 0 20px;
      border: 1px solid #d8deea;
      border-radius: 8px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      min-width: 640px;
    }}
    th, td {{
      border-bottom: 1px solid #d8deea;
      padding: 10px 12px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: #f8fafc;
      color: #152033;
      font-weight: 800;
    }}
    tr:last-child td {{ border-bottom: 0; }}
    .md-image-ref {{
      display: inline-block;
      color: #657084;
      border: 1px dashed #c7d4f6;
      border-radius: 6px;
      padding: 2px 6px;
      background: #f8fafc;
    }}
  </style>
</head>
<body>
  <main>
    <p><a href="/">Вернуться к загрузке файла</a></p>
    <h1>{escape(title)}</h1>
    <section class="markdown-doc">
      {body}
    </section>
  </main>
</body>
</html>"""


def build_local_doc_html(route: str) -> str:
    """Возвращает локальную страницу документации для Web UI."""
    filename = LOCAL_DOC_ROUTES.get(route)
    if not filename:
        raise WebUIError("Такой страницы документации нет.")
    candidates = (ROOT / filename, INSTALLED_DOCS_ROOT / filename)
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        raise WebUIError(f"Локальный документ {filename} не найден.")
    return build_markdown_doc_html(filename, path.read_text(encoding="utf-8"))


def build_error_html(message: str) -> str:
    """Возвращает страницу с понятной ошибкой UI."""
    return f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Black Box Revelations: ошибка</title>
  <style>
    body {{
      margin: 0;
      font: 15px/1.5 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: #152033;
      background: #f5f7fb;
    }}
    main {{
      width: min(760px, calc(100% - 32px));
      margin: 48px auto;
      background: #fff;
      border: 1px solid #d8deea;
      border-radius: 8px;
      padding: 24px;
    }}
    h1 {{ margin-top: 0; font-size: 24px; }}
    p {{ color: #657084; }}
    a {{ color: #2357d9; font-weight: 700; }}
  </style>
</head>
<body>
  <main>
    <h1>Не получилось построить отчёт</h1>
    <p>{escape(message)}</p>
    <p><a href="/">Вернуться к загрузке файла</a></p>
  </main>
</body>
</html>"""


def parse_json_object(raw_value: str, field_name: str) -> dict[str, Any] | None:
    """Разбирает опциональное JSON-поле формы."""
    value = raw_value.strip()
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise WebUIError(f"Поле {field_name} должно быть валидным JSON-объектом: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise WebUIError(f"Поле {field_name} должно быть JSON-объектом, а не списком или строкой.")
    return parsed


def parse_column_descriptions(raw_value: str) -> dict[str, str] | None:
    """Разбирает описания колонок из JSON."""
    parsed = parse_json_object(raw_value, "column_descriptions")
    if parsed is None:
        return None
    invalid = [key for key, value in parsed.items() if not isinstance(key, str) or not isinstance(value, str)]
    if invalid:
        raise WebUIError("column_descriptions должен быть объектом вида {\"column\": \"описание\"}.")
    return dict(parsed)


def _filename_extension(filename: str) -> str:
    match = re.search(r"(\.[A-Za-z0-9]+)$", filename.strip())
    return match.group(1).lower() if match else ""


def resolve_csv_delimiter(delimiter_name: str) -> str:
    """Возвращает безопасный CSV-разделитель по имени из формы."""
    if delimiter_name not in CSV_DELIMITERS:
        allowed = ", ".join(sorted(CSV_DELIMITERS))
        raise WebUIError(f"Неизвестный CSV-разделитель: {delimiter_name}. Доступно: {allowed}.")
    return CSV_DELIMITERS[delimiter_name]


def read_table_upload(
    content: bytes,
    filename: str,
    max_upload_bytes: int,
    *,
    delimiter: str = ",",
) -> pd.DataFrame:
    """Читает поддерживаемый табличный файл из upload payload."""
    if not filename:
        raise WebUIError("Выберите CSV, XLSX/XLS или Parquet-файл.")
    extension = _filename_extension(filename)
    if extension not in SUPPORTED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))
        raise WebUIError(f"Формат файла не поддерживается. Доступно: {allowed}.")
    if not content:
        raise WebUIError("Файл пустой.")
    if len(content) > max_upload_bytes:
        limit_mb = max_upload_bytes / (1024 * 1024)
        raise WebUIError(f"Файл слишком большой для локального Web UI: лимит {limit_mb:.0f} MB.")
    buffer = io.BytesIO(content)
    try:
        if extension == ".csv":
            return pd.read_csv(buffer, sep=delimiter)
        if extension in {".xlsx", ".xls"}:
            return pd.read_excel(buffer, sheet_name=0)
        if extension == ".parquet":
            return pd.read_parquet(buffer)
    except ImportError as exc:
        if extension in {".xlsx", ".xls"}:
            hint = "Для Excel-файлов установите optional backend, например openpyxl, или сохраните файл как CSV."
        else:
            hint = "Для Parquet установите pyarrow/fastparquet или запустите анализ через Python API в окружении с parquet-engine."
        raise WebUIError(f"Не удалось прочитать {extension}: {hint}") from exc
    except Exception as exc:  # pragma: no cover - pandas дает разные типы ошибок по версиям.
        raise WebUIError(f"Не удалось прочитать {extension}: {exc}") from exc
    raise WebUIError(f"Формат файла не поддерживается: {extension}.")


def read_csv_upload(
    content: bytes,
    filename: str,
    max_upload_bytes: int,
    *,
    delimiter: str = ",",
) -> pd.DataFrame:
    """Обратная совместимость для тестов и внешних вызовов CSV-helper."""
    return read_table_upload(content, filename, max_upload_bytes, delimiter=delimiter)


def analyze_upload(
    content: bytes,
    filename: str,
    *,
    column_descriptions_json: str = "",
    research_context_json: str = "",
    delimiter_name: str = "comma",
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_MB * 1024 * 1024,
) -> dict[str, Any]:
    """Строит report payload по загруженному табличному файлу."""
    delimiter = resolve_csv_delimiter(delimiter_name)
    df = read_table_upload(content, filename, max_upload_bytes, delimiter=delimiter)
    column_descriptions = parse_column_descriptions(column_descriptions_json)
    research_context = parse_json_object(research_context_json, "research_context")
    return reveal_dataframe(
        df,
        column_descriptions=column_descriptions,
        research_context=research_context,
    )


def _parse_multipart_form(headers: Any, body: bytes) -> dict[str, Any]:
    content_type = headers.get("Content-Type", "")
    if not content_type.startswith("multipart/form-data"):
        raise WebUIError("Форма должна отправляться как multipart/form-data.")
    message = BytesParser(policy=default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    )
    fields: dict[str, Any] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            fields[name] = {"filename": filename, "content": payload}
        else:
            fields[name] = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
    return fields


class BlackBoxRevelationsRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler локального интерфейса."""

    server_version = "BlackBoxRevelationsWeb/0.1"

    def _send_html(self, html: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        content = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:  # noqa: N802 - имя задано BaseHTTPRequestHandler.
        path = urlparse(self.path).path
        if path == "/":
            self._send_html(build_index_html())
            return
        if path in LOCAL_DOC_ROUTES:
            try:
                self._send_html(build_local_doc_html(path))
            except WebUIError as exc:
                self._send_html(build_error_html(str(exc)), HTTPStatus.NOT_FOUND)
            return
        if path == "/health":
            self._send_json({"status": "ok", "mode": "local-no-llm"})
            return
        self._send_html(build_error_html("Такой страницы нет."), HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802 - имя задано BaseHTTPRequestHandler.
        path = urlparse(self.path).path
        if path != "/analyze":
            self._send_html(build_error_html("Такой страницы нет."), HTTPStatus.NOT_FOUND)
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            max_upload_bytes = int(getattr(self.server, "max_upload_bytes", DEFAULT_MAX_UPLOAD_MB * 1024 * 1024))
            if content_length <= 0:
                raise WebUIError("Запрос пустой.")
            if content_length > max_upload_bytes + 1024 * 1024:
                raise WebUIError(f"Запрос слишком большой: лимит файла {max_upload_bytes / (1024 * 1024):.0f} MB.")
            fields = _parse_multipart_form(self.headers, self.rfile.read(content_length))
            upload = fields.get("dataset")
            if not isinstance(upload, dict):
                raise WebUIError("Табличный файл не найден в форме.")
            report = analyze_upload(
                upload.get("content", b""),
                str(upload.get("filename", "")),
                column_descriptions_json=str(fields.get("column_descriptions", "")),
                research_context_json=str(fields.get("research_context", "")),
                delimiter_name=str(fields.get("delimiter", "comma")),
                max_upload_bytes=max_upload_bytes,
            )
            self._send_html(str(report["html"]))
        except WebUIError as exc:
            self._send_html(build_error_html(str(exc)), HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # pragma: no cover - защита UI от белого экрана.
            self._send_html(build_error_html(f"Внутренняя ошибка анализа: {exc}"), HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, format: str, *args: Any) -> None:
        """Пишет компактный access-log без содержимого пользовательских данных."""
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))


def run_web_ui(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, max_upload_mb: int = DEFAULT_MAX_UPLOAD_MB) -> None:
    """Запускает локальный Web UI."""
    server = ThreadingHTTPServer((host, port), BlackBoxRevelationsRequestHandler)
    server.max_upload_bytes = max_upload_mb * 1024 * 1024
    url = f"http://{host}:{port}/"
    print(f"Black Box Revelations Web UI запущен: {url}")
    print("Режим: локальный no-LLM. Для остановки нажмите Ctrl+C.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстанавливаю Web UI.")
    finally:
        server.server_close()


def build_arg_parser() -> argparse.ArgumentParser:
    """Создает CLI parser для локального Web UI."""
    parser = argparse.ArgumentParser(description="Локальный Web UI для Black Box Revelations.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Адрес bind. По умолчанию 127.0.0.1.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Порт. По умолчанию 8765.")
    parser.add_argument(
        "--max-upload-mb",
        type=int,
        default=DEFAULT_MAX_UPLOAD_MB,
        help="Максимальный размер загружаемого файла в MB. По умолчанию 25.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    args = build_arg_parser().parse_args(argv)
    run_web_ui(host=args.host, port=args.port, max_upload_mb=args.max_upload_mb)


if __name__ == "__main__":  # pragma: no cover
    main()
