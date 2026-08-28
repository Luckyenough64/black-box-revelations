"""CSS-стили single-file HTML-отчёта Black Box Revelations."""

from __future__ import annotations


def html_styles() -> str:
    return """
    :root {
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #17202a;
      --muted: #637083;
      --line: #d8dde6;
      --accent: #1f6feb;
      --accent-soft: #e8f1ff;
      --warn: #fff3cd;
      --warn-line: #f0cf6a;
      --good: #e8f7ee;
      --good-line: #a8dfbc;
      --neutral: #edf2f7;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, Segoe UI, Arial, sans-serif;
      line-height: 1.45;
    }
    .page { max-width: 1320px; margin: 0 auto; padding: 28px; }
    html { scroll-behavior: smooth; }
    .header {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 20px;
      margin-bottom: 18px;
    }
    h1 { margin: 0 0 4px; font-size: 30px; letter-spacing: 0; }
    h2 { margin: 0 0 14px; font-size: 19px; letter-spacing: 0; }
    p { margin: 0; color: var(--muted); }
    .stamp {
      padding: 8px 12px;
      border: 1px solid var(--line);
      background: var(--panel);
      border-radius: 8px;
      white-space: nowrap;
      color: var(--muted);
    }
    .stamp-stack {
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      gap: 8px;
      max-width: min(520px, 48vw);
    }
    .build-stamp {
      width: 100%;
      border: 1px solid var(--line);
      background: var(--panel);
      border-radius: 8px;
      color: var(--muted);
      font-size: 12px;
    }
    .build-stamp summary {
      cursor: pointer;
      padding: 8px 12px;
      font-weight: 700;
      color: var(--text);
    }
    .build-stamp-body {
      display: grid;
      gap: 5px;
      padding: 0 12px 10px;
    }
    .build-stamp code {
      white-space: normal;
      overflow-wrap: anywhere;
      color: var(--text);
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 12px;
    }
    .report-nav {
      position: sticky;
      top: 0;
      z-index: 20;
      display: flex;
      gap: 8px;
      overflow-x: auto;
      padding: 10px 0 12px;
      margin: 4px 0 8px;
      background: var(--bg);
      scrollbar-width: thin;
    }
    .report-tab {
      flex: 0 0 auto;
      display: inline-flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      min-height: 36px;
      padding: 7px 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      color: var(--text);
      text-decoration: none;
      font-size: 13px;
      font-weight: 600;
      font-family: inherit;
      box-shadow: 0 1px 2px rgba(23, 32, 42, 0.04);
      cursor: pointer;
    }
    .report-tab small {
      display: block;
      margin-top: 1px;
      color: var(--muted);
      font-size: 11px;
      font-weight: 500;
    }
    .report-tab:hover {
      border-color: var(--accent);
      color: #0b4db3;
      background: var(--accent-soft);
    }
    .report-tab.active {
      border-color: var(--accent);
      background: var(--accent-soft);
      color: #0b4db3;
    }
    .report-tab.active small { color: #0b4db3; }
    .report-tab-panel.hidden-by-report-tab { display: none; }
    .report-section { scroll-margin-top: 72px; }
    .metric, .band {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }
    .metric { padding: 14px; }
    .metric .label { color: var(--muted); font-size: 13px; }
    .metric .value { margin-top: 4px; font-size: 24px; font-weight: 700; }
    .band { padding: 18px; margin-top: 12px; overflow: hidden; }
    .warning { background: var(--warn); border-color: var(--warn-line); }
    .summary-band { border-left: 4px solid var(--accent); }
    .quality-note {
      margin-top: 12px;
      padding: 10px 12px;
      border: 1px solid var(--good-line);
      border-radius: 8px;
      background: var(--good);
      color: #1f5f3a;
      font-weight: 600;
    }
    .audit-summary {
      margin-top: 12px;
      padding: 12px;
      border: 1px solid #c9ddff;
      border-radius: 8px;
      background: var(--accent-soft);
    }
    .audit-summary p { color: var(--text); margin-top: 6px; }
    .audit-summary p:first-child { margin-top: 0; }
    .technical-details {
      margin-top: 10px;
      border-top: 1px solid #c9ddff;
      padding-top: 10px;
    }
    .technical-details summary {
      cursor: pointer;
      color: #0b4db3;
      font-weight: 700;
      list-style: none;
    }
    .technical-details summary::-webkit-details-marker { display: none; }
    .summary-list {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px 18px;
    }
    .summary-list p {
      color: var(--text);
      padding-left: 12px;
      border-left: 2px solid var(--line);
    }
    .role-grid, .insight-grid, .check-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }
    .glossary-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-top: 14px;
    }
    .glossary-item {
      border-top: 1px solid var(--line);
      padding-top: 12px;
    }
    .safety-grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 12px;
    }
    .safety-group { margin-top: 18px; }
    .safety-group:first-child { margin-top: 0; }
    .safety-card summary { cursor: pointer; list-style: none; }
    .safety-card summary::-webkit-details-marker { display: none; }
    .safety-card[open] summary { border-bottom: 1px solid var(--line); margin-bottom: 12px; }
    .priority-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
    }
    .chart-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }
    .method-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }
    .role-block, .method-card, .insight-card, .priority-block, .check-item, .chart-card, .safety-card {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      background: #fff;
      min-width: 0;
      overflow-wrap: anywhere;
    }
    .safety-columns {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      font-size: 13px;
    }
    .data-shape-hint {
      margin: 12px 0;
      padding: 12px;
      border: 1px solid #c9ddff;
      border-radius: 8px;
      background: var(--accent-soft);
    }
    .data-shape-hint p { color: var(--text); }
    .data-shape-hint .muted { color: #42526a; }
    .shape-example-callout {
      margin-top: 10px;
      padding: 10px 12px;
      border: 1px solid #b7d1ff;
      border-radius: 8px;
      background: #ffffff;
    }
    .shape-example-callout strong {
      display: block;
      margin-bottom: 4px;
      color: #0b4db3;
    }
    .shape-example-callout code {
      color: #17202a;
      overflow-wrap: anywhere;
      white-space: normal;
    }
    .trace-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-top: 12px;
    }
    .question-story {
      margin-top: 10px;
      padding: 12px;
      border: 1px solid #c7d4f6;
      border-radius: 8px;
      background: #f5f8ff;
    }
    .question-story p {
      margin-bottom: 0;
      color: #23324a;
    }
    .trace-cell {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px;
      background: #fafbfc;
      min-width: 0;
    }
    .trace-cell ul {
      margin: 0;
      padding-left: 18px;
    }
    .trace-cell strong {
      display: block;
      margin-bottom: 6px;
      font-size: 12px;
      color: var(--text);
      text-transform: uppercase;
    }
    .trace-details {
      margin-top: 10px;
      color: var(--muted);
    }
    .trace-details summary {
      cursor: pointer;
      font-size: 13px;
    }
    .trace-details pre {
      margin: 8px 0 0;
      padding: 10px;
      border-radius: 8px;
      background: #f4f6f8;
      color: #2f3b4a;
      overflow-x: auto;
      white-space: pre-wrap;
      font-size: 12px;
      line-height: 1.45;
    }
    .focus-band { border-left: 4px solid #15a46c; }
    .section-kicker {
      margin: 0 0 10px;
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0;
    }
    .story-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }
    .story-card {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      background: #fff;
      min-width: 0;
      overflow-wrap: anywhere;
    }
    .story-wide { grid-column: 1 / -1; }
    .stop-line { background: #fff3cd; border-color: #f0cf6a; }
    .next-dataframe { background: var(--accent-soft); border-color: #c9ddff; }
    .code-block {
      margin: 12px 0;
      padding: 14px;
      background: #111827;
      color: #f9fafb;
      border-radius: 8px;
      overflow-x: auto;
      font-size: 13px;
      line-height: 1.5;
    }
    .compact-details {
      margin-top: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      overflow: hidden;
    }
    .compact-details summary {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 10px 12px;
      cursor: pointer;
      list-style: none;
      background: #fafbfc;
      color: var(--text);
    }
    .compact-details summary::-webkit-details-marker { display: none; }
    .compact-details summary span { font-weight: 700; }
    .compact-details summary strong {
      color: var(--muted);
      font-size: 13px;
      font-weight: 600;
    }
    .compact-details-body { padding: 0 12px 12px; }
    .bar-row {
      display: grid;
      grid-template-columns: minmax(120px, 0.9fr) minmax(120px, 2fr) auto;
      align-items: center;
      gap: 10px;
      margin-top: 8px;
      font-size: 13px;
    }
    .bar-track { height: 9px; background: #edf2f7; border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; background: var(--accent); border-radius: 999px; }
    .ranked-chart .muted { margin-top: 4px; }
    .rank-table {
      display: grid;
      gap: 6px;
      margin-top: 12px;
    }
    .rank-row {
      display: grid;
      grid-template-columns: 34px minmax(120px, 1fr) minmax(70px, auto) minmax(110px, auto);
      align-items: center;
      gap: 10px;
      padding: 8px 10px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fafbfc;
      font-size: 13px;
    }
    .rank-index {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 24px;
      height: 24px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: #0b4db3;
      font-weight: 700;
    }
    .rank-label { color: var(--text); font-weight: 600; overflow-wrap: anywhere; }
    .rank-value { color: var(--text); font-variant-numeric: tabular-nums; text-align: right; }
    .rank-delta { color: var(--muted); font-size: 12px; text-align: right; }
    .interval-chart {
      width: 100%;
      min-height: 160px;
      margin-top: 10px;
      overflow: hidden;
    }
    .interval-chart svg {
      display: block;
      width: 100%;
      height: auto;
      max-width: 100%;
    }
    .interval-axis { stroke: #9aa6b2; stroke-width: 1; }
    .interval-line { stroke: var(--accent); stroke-width: 3; stroke-linecap: round; }
    .interval-dot { fill: #17202a; }
    .interval-zero { stroke: #d1495b; stroke-width: 1; stroke-dasharray: 4 4; }
    .interval-card { overflow: visible; }
    .chart-expanded {
      margin-top: 10px;
      border-top: 1px solid var(--line);
      padding-top: 10px;
    }
    .chart-expanded summary {
      cursor: pointer;
      color: #0b4db3;
      font-weight: 700;
      list-style: none;
    }
    .chart-expanded summary::-webkit-details-marker { display: none; }
    .interval-chart-large {
      overflow-x: auto;
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fafbfc;
    }
    .interval-chart-large svg {
      min-width: 980px;
      max-width: none;
    }
    .links { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
    .links a { color: #0b4db3; text-decoration: none; border-bottom: 1px solid #c9ddff; }
    .tabs { margin-top: 6px; }
    .tabs input { position: absolute; opacity: 0; pointer-events: none; }
    .tab-labels {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      border-bottom: 1px solid var(--line);
      margin-bottom: 14px;
      max-width: 100%;
      overflow-x: auto;
    }
    .tab-labels label {
      display: inline-flex;
      align-items: center;
      min-height: 34px;
      padding: 7px 11px;
      max-width: min(360px, 100%);
      border: 1px solid var(--line);
      border-bottom: 0;
      border-radius: 8px 8px 0 0;
      background: #fafbfc;
      color: var(--muted);
      cursor: pointer;
      font-size: 13px;
      overflow-wrap: anywhere;
    }
    .tab-panel { display: none; }
    .tabs input:nth-of-type(1):checked ~ .tab-labels label:nth-of-type(1),
    .tabs input:nth-of-type(2):checked ~ .tab-labels label:nth-of-type(2),
    .tabs input:nth-of-type(3):checked ~ .tab-labels label:nth-of-type(3) {
      background: #fff;
      color: var(--text);
      border-color: var(--accent);
    }
    .tabs input:nth-of-type(1):checked ~ .tab-panels .tab-panel:nth-of-type(1),
    .tabs input:nth-of-type(2):checked ~ .tab-panels .tab-panel:nth-of-type(2),
    .tabs input:nth-of-type(3):checked ~ .tab-panels .tab-panel:nth-of-type(3) {
      display: block;
    }
    .mini-metrics {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 12px 0;
    }
    .mini-metric {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 8px 10px;
      background: #fafbfc;
      font-size: 13px;
    }
    .pipeline-layout {
      display: grid;
      grid-template-columns: minmax(0, 1.4fr) minmax(280px, 0.8fr);
      gap: 14px;
      align-items: start;
    }
    .table-wrap {
      width: 100%;
      max-width: 100%;
      overflow-x: auto;
      overflow-y: hidden;
      border: 1px solid var(--line);
      border-radius: 8px;
      margin-top: 10px;
      background: #fff;
      scrollbar-width: thin;
    }
    .table-wrap[data-density="compact"] {
      max-height: 430px;
      overflow: auto;
    }
    .result-table {
      min-width: var(--table-min-width, 720px);
      width: 100%;
      table-layout: fixed;
      border-collapse: collapse;
      font-size: 13px;
    }
    .result-table th, .result-table td {
      border-bottom: 1px solid var(--line);
      padding: 8px;
      text-align: left;
      vertical-align: top;
      overflow-wrap: anywhere;
      word-break: normal;
    }
    .result-table th { position: sticky; top: 0; background: #fafbfc; z-index: 1; }
    .role-title, .card-title { font-weight: 700; margin-bottom: 8px; }
    .priority-title { font-weight: 700; margin-bottom: 10px; }
    .priority-block.start { background: var(--good); border-color: var(--good-line); }
    .priority-block.checks { background: #fff; }
    .priority-block.early { background: #fafbfc; }
    .method-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin: 0 0 10px;
    }
    .muted { color: var(--muted); }
    .chips { display: flex; flex-wrap: wrap; gap: 8px; }
    .chip, .badge {
      display: inline-flex;
      align-items: center;
      min-height: 28px;
      padding: 4px 9px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: #0b4db3;
      font-size: 13px;
      border: 1px solid #c9ddff;
    }
    .badge { background: var(--neutral); color: #2f3b4a; border-color: var(--line); }
    .badge.causal { background: #fff3cd; color: #725200; border-color: #f0cf6a; }
    .badge.descriptive { background: #e8f1ff; color: #0b4db3; border-color: #c9ddff; }
    .badge.predictive { background: #efe9ff; color: #4d2f91; border-color: #d8ccff; }
    .badge.unsupported { background: #ffe9e9; color: #8a1f1f; border-color: #ffc9c9; }
    .badge.ready { background: #e8f7ee; color: #126b3f; border-color: #a8dfbc; }
    .badge.draft { background: #fff3cd; color: #725200; border-color: #f0cf6a; }
    .badge.blocked { background: #ffe9e9; color: #8a1f1f; border-color: #ffc9c9; }
    .badge.stopped { background: #ffe9e9; color: #8a1f1f; border-color: #ffc9c9; }
    .data-table {
      min-width: 1040px;
      width: 100%;
      table-layout: fixed;
      border-collapse: collapse;
      font-size: 13px;
    }
    .data-table th, .data-table td {
      text-align: left;
      border-bottom: 1px solid var(--line);
      padding: 9px 8px;
      vertical-align: top;
      overflow-wrap: anywhere;
      word-break: normal;
    }
    .data-table th {
      color: var(--muted);
      font-weight: 600;
      background: #fafbfc;
    }
    ul { margin: 8px 0 0 18px; padding: 0; }
    li + li { margin-top: 4px; }
    @media (max-width: 860px) {
      .page { padding: 16px; }
      .report-nav { top: 0; padding-top: 8px; }
      .report-tab { min-height: 34px; padding: 6px 10px; }
      .header { flex-direction: column; }
      .metrics, .role-grid, .method-grid, .insight-grid,
      .priority-grid, .check-grid, .summary-list, .chart-grid, .safety-columns, .trace-grid, .story-grid { grid-template-columns: 1fr; }
      .story-wide { grid-column: auto; }
      .bar-row { grid-template-columns: 1fr; gap: 4px; }
      .pipeline-layout { grid-template-columns: 1fr; }
    }
    """

