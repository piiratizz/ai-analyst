"""CLI: python -m ai_analyst <команда> ...

Приклади:
  python -m ai_analyst eda data/raw/events.csv --related data/raw/users.csv
  python -m ai_analyst ask data/clean/user_level.csv "топ-5 країн за конверсією в покупку"
  python -m ai_analyst ask -t users=data/clean/users.csv -t events=data/clean/events.csv "скільки DAU у липні?"
  python -m ai_analyst hypotheses data/clean/user_level.csv --metric retained_d7 --metric purchased --dims country platform marketing_channel --date registration_date
  python -m ai_analyst explain data/clean/user_level.csv --metric retained_d7 --date registration_date \
        --base 2026-01-01 2026-05-31 --current 2026-06-01 2026-07-08 --dims marketing_channel country platform
  python -m ai_analyst summary examples/metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .assistant import Analyst
from .facts import Metric
from .profile import read_raw


def _load(path: str, raw: bool = False) -> pd.DataFrame:
    if raw:
        return read_raw(path)
    df = pd.read_csv(path)
    for c in df.columns:  # автоматично розпізнаємо колонки з датами
        if df[c].dtype == object and any(k in c.lower() for k in ("date", "time", "timestamp", "_at")):
            parsed = pd.to_datetime(df[c], errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.9:
                df[c] = parsed
    return df


def _metric(spec: str, df: pd.DataFrame) -> Metric:
    """'retained_d7' або 'revenue:mean' або 'revenue:sum:Виручка'."""
    parts = spec.split(":")
    col = parts[0]
    agg = parts[1] if len(parts) > 1 else ("rate" if set(df[col].dropna().unique()) <= {0, 1} else "mean")
    return Metric(parts[2] if len(parts) > 2 else col, col, agg)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ai_analyst", description="AI-асистент продуктового аналітика")
    ap.add_argument("--provider", help="gemini | openai | anthropic (за замовчуванням з .env)")
    ap.add_argument("--model", help="назва моделі")
    ap.add_argument("--out", help="зберегти результат у Markdown-файл")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("eda", help="1. автоматичний EDA сирого CSV")
    p.add_argument("csv")
    p.add_argument("--related", nargs="*", default=[], help="інші CSV для перевірки зв'язків між таблицями")

    p = sub.add_parser("hypotheses", help="2. генерація гіпотез")
    p.add_argument("csv")
    p.add_argument("--metric", action="append", help="колонка[:rate|mean|sum[:назва]]; можна кілька")
    p.add_argument("--dims", nargs="*")
    p.add_argument("--date")
    p.add_argument("--context", default="немає")

    p = sub.add_parser("ask", help="3. питання природною мовою → pandas-код → результат")
    p.add_argument("csv", nargs="?", help="один CSV (буде доступний як df)")
    p.add_argument("question")
    p.add_argument("-t", "--table", action="append", default=[], help="name=path.csv; можна кілька")

    p = sub.add_parser("explain", help="4. пояснення зміни метрики між двома періодами")
    p.add_argument("csv")
    p.add_argument("--metric", required=True)
    p.add_argument("--date", required=True)
    p.add_argument("--base", nargs=2, required=True, metavar=("FROM", "TO"))
    p.add_argument("--current", nargs=2, required=True, metavar=("FROM", "TO"))
    p.add_argument("--dims", nargs="+", required=True)

    p = sub.add_parser("summary", help="5. executive summary з JSON-файлу метрик")
    p.add_argument("metrics_json")
    p.add_argument("--audience", default="CEO та продакт-менеджер")
    p.add_argument("--context", default="")

    a = ap.parse_args(argv)
    analyst = Analyst(provider=a.provider, model=a.model)

    if a.cmd == "eda":
        df = _load(a.csv, raw=True)
        related = {Path(x).stem: _load(x, raw=True) for x in a.related}
        res = analyst.auto_eda(df, Path(a.csv).stem, related)
    elif a.cmd == "hypotheses":
        df = _load(a.csv)
        metrics = [_metric(m, df) for m in a.metric] if a.metric else None
        res = analyst.suggest_hypotheses(df, metrics, a.dims, a.date, name=Path(a.csv).stem, context=a.context)
    elif a.cmd == "ask":
        tables = {}
        if a.csv:
            tables["df"] = _load(a.csv)
        for spec in a.table:
            name, path = spec.split("=", 1)
            tables[name] = _load(path)
        if not tables:
            ap.error("вкажіть CSV або -t name=path.csv")
        res = analyst.ask(a.question, tables)
    elif a.cmd == "explain":
        df = _load(a.csv)
        res = analyst.explain_change(df, _metric(a.metric, df), a.date, tuple(a.base), tuple(a.current), a.dims)
    else:
        metrics = json.loads(Path(a.metrics_json).read_text(encoding="utf-8"))
        res = analyst.executive_summary(metrics, a.audience, a.context)

    md = res.to_markdown()
    print(md)
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
        print(f"\n[збережено: {a.out}]", file=sys.stderr)


if __name__ == "__main__":
    main()
