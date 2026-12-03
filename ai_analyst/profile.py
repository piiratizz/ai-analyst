"""Детерміністичний профайлінг таблиці: усі числа для EDA рахуються тут, без LLM."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

NULL_TOKENS = {"", "null", "none", "nan", "na", "n/a", "-"}

DATE_PATTERNS = {
    "YYYY-MM-DD HH:MM:SS": r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$",
    "YYYY-MM-DD": r"^\d{4}-\d{2}-\d{2}$",
    "YYYY/MM/DD HH:MM": r"^\d{4}/\d{2}/\d{2} \d{2}:\d{2}$",
    "DD.MM.YYYY": r"^\d{2}\.\d{2}\.\d{4}$",
    "MM/DD/YYYY": r"^\d{2}/\d{2}/\d{4}$",
    "ISO з T": r"^\d{4}-\d{2}-\d{2}T",
}


def read_raw(path) -> pd.DataFrame:
    """Читає CSV «як є» — усе рядками, щоб аудит бачив сирі значення."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _r(x, n=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), n)


def _null_mask(s: pd.Series) -> pd.Series:
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        return s.isna() | s.astype(str).str.strip().str.lower().isin(NULL_TOKENS)
    return s.isna()


def _to_number(s: pd.Series):
    """Пробує перетворити рядки на числа; повертає (числа, к-сть значень із десятковою комою)."""
    t = s.astype(str).str.strip()
    comma = t.str.fullmatch(r"-?\d+,\d+").sum()
    num = pd.to_numeric(t.str.replace(",", ".", regex=False), errors="coerce")
    return num, int(comma)


def _date_formats(s: pd.Series) -> dict:
    t = s.astype(str).str.strip()
    out = {}
    for name, pat in DATE_PATTERNS.items():
        n = int(t.str.match(pat).sum())
        if n:
            out[name] = n
    return out


def _parse_dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str).str.strip().str.replace("/", "-", regex=False), format="mixed", errors="coerce", dayfirst=False)


def infer_kind(s: pd.Series, n_rows: int) -> str:
    vals = s[~_null_mask(s)].astype(str).str.strip()
    if vals.empty:
        return "empty"
    sample = vals.sample(min(len(vals), 2000), random_state=0)
    if sum(_date_formats(sample).values()) >= 0.8 * len(sample):
        return "datetime"
    num, _ = _to_number(sample)
    if num.notna().mean() >= 0.95:
        nun = vals.nunique()
        if s.name and re.search(r"(^|_)id$", str(s.name), re.I):
            return "id"
        if nun <= 2:
            return "boolean"
        return "numeric"
    nun = vals.nunique()
    if nun <= max(30, 0.01 * n_rows) or nun / len(vals) < 0.05:
        return "categorical"
    return "text"


def profile_column(s: pd.Series, n_rows: int) -> dict:
    nulls = _null_mask(s)
    vals = s[~nulls]
    kind = infer_kind(s, n_rows)
    col = {
        "column": str(s.name),
        "kind": kind,
        "missing": int(nulls.sum()),
        "missing_share": _r(nulls.mean()),
        "unique": int(vals.astype(str).str.strip().nunique()),
    }
    if s.dtype == object:
        sv = vals.astype(str)
        ws = int((sv != sv.str.strip()).sum())
        if ws:
            col["values_with_extra_spaces"] = ws
        tokens = s.astype(str).str.strip().str.lower()
        literal_nulls = int(tokens.isin(NULL_TOKENS - {""}).sum())
        if literal_nulls:
            col["literal_null_strings"] = literal_nulls  # 'null', 'NULL', 'None' як текст
    if kind in ("numeric", "boolean", "id"):
        num, comma = _to_number(vals)
        bad = int(num.isna().sum())
        num = num.dropna()
        q1, q3 = num.quantile([0.25, 0.75])
        iqr = q3 - q1
        col.update({
            "min": _r(num.min()), "p25": _r(q1), "median": _r(num.median()), "mean": _r(num.mean()),
            "p75": _r(q3), "max": _r(num.max()), "std": _r(num.std()),
        })
        if kind != "id":
            col["outliers_iqr"] = int(((num < q1 - 3 * iqr) | (num > q3 + 3 * iqr)).sum()) if iqr > 0 else 0
            col["negative"] = int((num < 0).sum())
            col["zeros"] = int((num == 0).sum())
        if comma:
            col["decimal_comma_values"] = comma
        if bad:
            col["non_numeric_values"] = bad
        if kind == "id" and col["unique"] >= 0.5 * max(len(vals), 1):  # для первинних ключів
            col["duplicated_ids"] = int(vals.astype(str).str.strip().duplicated().sum())
    elif kind == "datetime":
        fmts = _date_formats(vals)
        dt = _parse_dates(vals)
        col["date_formats"] = fmts
        col["unparsed"] = int(dt.isna().sum())
        dt = dt.dropna()
        if not dt.empty:
            daily = dt.dt.normalize().value_counts().sort_index()
            col.update({"min": str(dt.min()), "max": str(dt.max()), "days_covered": int(daily.size)})
            # «хвіст»: дні з аномально малою к-стю записів наприкінці (часто — записи з майбутнього/битий лог)
            typical = daily.median()
            sparse = daily[daily < max(1, 0.05 * typical)]
            tail = sparse[sparse.index > daily.index[int(len(daily) * 0.9)]] if len(daily) > 10 else sparse.iloc[0:0]
            if len(tail):
                col["sparse_tail_days"] = int(len(tail))
                col["sparse_tail_rows"] = int(tail.sum())
                col["last_normal_day"] = str(daily[daily >= 0.05 * typical].index.max().date())
            col["median_rows_per_day"] = _r(typical, 1)
            p99 = dt.quantile(0.99)
            late = dt[dt > p99 + pd.Timedelta(days=14)]
            if len(late):
                col["dates_far_after_p99"] = int(len(late))
                col["p99_date"] = str(p99.date())
    elif kind in ("categorical", "text"):
        sv = vals.astype(str)
        vc = sv.str.strip().value_counts()
        col["top_values"] = {k: int(v) for k, v in vc.head(8).items()}
        # варіанти написання, що збігаються після нормалізації (iOS / ios / ' IOS ')
        norm = vc.groupby(vc.index.str.lower().str.replace(r"[\s_\-]+", "", regex=True)).agg(list)
        variants = {k: [x for x in vc.index if x.lower().replace(" ", "").replace("_", "").replace("-", "") == k]
                    for k, v in norm.items() if len(v) > 1}
        if variants:
            col["spelling_variants"] = {k: v for k, v in list(variants.items())[:6]}
        rare = vc[vc < max(2, 0.001 * len(sv))]
        if kind == "categorical" and len(rare):
            col["rare_values"] = {k: int(v) for k, v in rare.head(6).items()}
    return col


def profile_table(df: pd.DataFrame, name: str = "table") -> dict:
    n = len(df)
    stripped = df.apply(lambda c: c.astype(str).str.strip()) if n else df
    prof = {
        "table": name,
        "rows": n,
        "columns": int(df.shape[1]),
        "full_duplicate_rows": int(df.duplicated().sum()) if n else 0,
        "duplicates_after_strip": int(stripped.duplicated().sum()) if n else 0,
        "columns_profile": [profile_column(df[c], n) for c in df.columns] if n else [],
        "cross_column_checks": cross_column_checks(df) if n else [],
    }
    return prof


def cross_table_checks(tables: dict[str, pd.DataFrame]) -> list[dict]:
    """Перевіряє «осиротілі» ключі: значення *_id, яких немає в таблиці, де цей id є первинним."""
    out = []
    owners = {}
    for tname, df in tables.items():
        for c in df.columns:
            v = df[c].astype(str).str.strip()
            if re.search(r"(^|_)id$", c) and len(df) and v.nunique() >= 0.95 * len(v) and c not in owners:
                owners[c] = tname
    for key, owner in owners.items():
        ref = set(tables[owner][key].astype(str).str.strip())
        for tname, df in tables.items():
            if tname == owner or key not in df.columns:
                continue
            v = df[key].astype(str).str.strip()
            v = v[v != ""]
            orphan = ~v.isin(ref)
            out.append({"key": key, "table": tname, "references": owner, "rows_checked": int(len(v)),
                        "orphan_rows": int(orphan.sum()), "orphan_unique_ids": int(v[orphan].nunique()),
                        "examples": sorted(v[orphan].unique().tolist())[:5]})
    return out


def cross_column_checks(df: pd.DataFrame) -> list[dict]:
    """Логічні перевірки між колонками однієї таблиці: кінець раніше за початок."""
    out = []
    starts = [c for c in df.columns if re.search(r"start|begin", c, re.I)]
    ends = [c for c in df.columns if re.search(r"end|finish", c, re.I)]
    for a in starts:
        for b in ends:
            da, db = _parse_dates(df[a]), _parse_dates(df[b])
            if da.notna().mean() > 0.5:
                bad = (db < da).sum()
                out.append({"check": f"{b} < {a}", "rows": int(bad)})
    return out


def schema_for_prompt(tables: dict[str, pd.DataFrame], sample_rows: int = 3) -> str:
    """Короткий опис схеми таблиць для промпту NL→pandas (типи, приклади, діапазони)."""
    lines = []
    for name, df in tables.items():
        lines.append(f"DataFrame `{name}`: {len(df):,} рядків")
        for c in df.columns:
            s = df[c]
            if pd.api.types.is_datetime64_any_dtype(s):
                info = f"datetime64, від {s.min()} до {s.max()}"
            elif pd.api.types.is_numeric_dtype(s):
                info = f"{s.dtype}, min={_r(s.min(), 2)}, max={_r(s.max(), 2)}"
            else:
                vc = s.astype(str).value_counts()
                ex = ", ".join(repr(x) for x in vc.index[:8])
                info = f"{s.dtype}, {s.nunique()} унікальних; приклади: {ex}"
            nn = int(s.isna().sum())
            lines.append(f"  - {c}: {info}" + (f"; пропусків {nn}" if nn else ""))
        lines.append("")
    return "\n".join(lines)
