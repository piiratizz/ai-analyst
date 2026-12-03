"""Розрахунок «фактів» для генерації гіпотез і декомпозиція змін метрик (усе — pandas)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Metric:
    name: str          # людська назва: "конверсія в покупку"
    column: str        # колонка в df
    agg: str = "rate"  # rate (середнє 0/1), mean, sum, count

    def value(self, df: pd.DataFrame) -> float:
        if self.agg == "count":
            return float(len(df))
        s = df[self.column]
        return float(s.sum() if self.agg == "sum" else s.mean())


def _fmt(x, agg):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "н/д"
    if agg == "rate":
        return f"{x * 100:.1f}%"
    if abs(x) >= 100:
        return f"{x:,.0f}".replace(",", " ")
    return f"{x:.2f}"


def _p_two_prop(k1, n1, k2, n2):
    """p-value двостороннього z-тесту двох пропорцій (наближення)."""
    if min(n1, n2) == 0:
        return None
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return None
    z = (k1 / n1 - k2 / n2) / se
    return math.erfc(abs(z) / math.sqrt(2))


def auto_detect(df: pd.DataFrame, max_card: int = 25):
    """Автовибір метрик і розрізів, якщо користувач їх не задав."""
    metrics, dims, date_col = [], [], None
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            date_col = date_col or c
        elif pd.api.types.is_bool_dtype(s) or (pd.api.types.is_numeric_dtype(s) and set(s.dropna().unique()) <= {0, 1}):
            metrics.append(Metric(c, c, "rate"))
        elif pd.api.types.is_numeric_dtype(s) and not c.endswith("id"):
            metrics.append(Metric(c, c, "mean"))
        elif s.nunique() <= max_card:
            dims.append(c)
    return metrics, dims, date_col


def build_facts(df: pd.DataFrame, metrics: list[Metric] | None = None, dims: list[str] | None = None,
                date_col: str | None = None, period: str = "M", min_n: int = 30, extra: list[str] | None = None) -> list[dict]:
    if metrics is None or dims is None:
        am, ad, adc = auto_detect(df)
        metrics, dims, date_col = metrics or am, dims or ad, date_col or adc
    facts: list[dict] = []

    def add(text, **vals):
        facts.append({"id": f"F{len(facts) + 1}", "fact": text, **vals})

    add(f"Усього рядків (одиниць аналізу): {len(df):,}".replace(",", " "), n=len(df))
    overall = {m.name: m.value(df) for m in metrics}
    for m in metrics:
        add(f"«{m.name}» у середньому по всіх: {_fmt(overall[m.name], m.agg)}", metric=m.name,
            value=round(overall[m.name], 4), n=len(df))

    # 1) сегменти за кожним розрізом
    for d in dims:
        g = df.groupby(d, dropna=False, observed=True)
        sizes = g.size()
        shares = sizes / len(df)
        top_share = shares.sort_values(ascending=False)
        add(f"Розподіл за «{d}»: " + ", ".join(f"{k} {v * 100:.1f}%" for k, v in top_share.head(6).items()),
            dimension=d, shares={str(k): round(v, 4) for k, v in top_share.head(6).items()})
        for m in metrics:
            vals = g.apply(lambda x: m.value(x), include_groups=False)
            for seg, v in vals.items():
                n = int(sizes[seg])
                if n < min_n:
                    continue
                base = overall[m.name]
                lift = v / base if base else None
                rec = {"dimension": d, "segment": str(seg), "metric": m.name, "value": round(v, 4), "n": n,
                       "overall": round(base, 4), "lift": round(lift, 3) if lift is not None else None}
                if m.agg == "rate":
                    rest = df[df[d] != seg]
                    k1, k2 = df.loc[df[d] == seg, m.column].sum(), rest[m.column].sum()
                    p = _p_two_prop(k1, n, k2, len(rest))
                    rec["p_value_vs_rest"] = round(p, 4) if p is not None else None
                interesting = lift is not None and abs(lift - 1) >= 0.15
                if m.agg == "rate":
                    interesting = interesting and (rec.get("p_value_vs_rest") or 1) < 0.1
                if interesting:
                    txt = (f"«{m.name}» для {d}={seg}: {_fmt(v, m.agg)} проти {_fmt(base, m.agg)} загалом "
                           f"(×{lift:.2f}, n={n})")
                    add(txt, **rec)

    # 2) динаміка в часі
    if date_col:
        per = df[date_col].dt.to_period(period)
        g = df.groupby(per)
        sizes = g.size()
        add(f"Обсяг за періодами ({period}): " + ", ".join(f"{k}: {v}" for k, v in sizes.items()),
            series={str(k): int(v) for k, v in sizes.items()})
        for m in metrics:
            vals = g.apply(lambda x: m.value(x), include_groups=False)
            vals = vals[sizes >= min_n]
            if len(vals) >= 2:
                add(f"«{m.name}» за періодами: " + ", ".join(f"{k}: {_fmt(v, m.agg)}" for k, v in vals.items()),
                    metric=m.name, series={str(k): round(v, 4) for k, v in vals.items()})
        # чи змінився склад аудиторії в часі
        if len(sizes) >= 4:
            half = sizes.index[len(sizes) // 2]
            early, late = df[per < half], df[per >= half]
            for d in dims:
                se = early[d].value_counts(normalize=True)
                sl = late[d].value_counts(normalize=True)
                diff = (sl - se).dropna().sort_values()
                if len(diff) and abs(diff).max() >= 0.05:
                    seg = diff.abs().idxmax()
                    add(f"Частка {d}={seg}: {se.get(seg, 0) * 100:.1f}% до {half} → {sl.get(seg, 0) * 100:.1f}% з {half}",
                        dimension=d, segment=str(seg), share_before=round(float(se.get(seg, 0)), 4),
                        share_after=round(float(sl.get(seg, 0)), 4))

    # 3) найсильніші відхилення у перетині двох розрізів
    if len(dims) >= 2:
        rows = []
        for i, a in enumerate(dims):
            for b in dims[i + 1:]:
                g = df.groupby([a, b], observed=True)
                sz = g.size()
                for m in metrics:
                    if m.agg != "rate":
                        continue
                    v = g[m.column].mean()
                    for key in sz[sz >= max(min_n, 50)].index:
                        base = overall[m.name]
                        if base:
                            rows.append((abs(v[key] / base - 1), a, b, key, m, v[key], int(sz[key]), base))
        for _, a, b, key, m, v, n, base in sorted(rows, key=lambda r: -r[0])[:5]:
            add(f"«{m.name}» для {a}={key[0]} × {b}={key[1]}: {_fmt(v, m.agg)} проти {_fmt(base, m.agg)} (n={n})",
                dimension=f"{a}×{b}", segment=f"{key[0]} × {key[1]}", metric=m.name, value=round(v, 4), n=n,
                lift=round(v / base, 3))

    for e in extra or []:
        add(e)
    return facts


# ------------------------------------------------------------------ декомпозиція
def decompose_change(df: pd.DataFrame, metric: Metric, date_col: str, base: tuple, current: tuple,
                     dims: list[str], top: int = 5) -> dict:
    """Розкладає зміну метрики між двома періодами на внески сегментів (rate/mix-декомпозиція)."""
    b = df[(df[date_col] >= pd.Timestamp(base[0])) & (df[date_col] <= pd.Timestamp(base[1]))]
    c = df[(df[date_col] >= pd.Timestamp(current[0])) & (df[date_col] <= pd.Timestamp(current[1]))]
    if b.empty or c.empty:
        raise ValueError("Один із періодів порожній — перевірте дати.")
    v0, v1 = metric.value(b), metric.value(c)
    total = v1 - v0
    overall = {"metric": metric.name, "agg": metric.agg, "base_value": round(v0, 4), "current_value": round(v1, 4),
               "change_abs": round(total, 4), "change_rel": round(total / v0, 4) if v0 else None,
               "base_rows": len(b), "current_rows": len(c)}
    out = {"overall": overall, "dimensions": []}
    for d in dims:
        rows = []
        segs = sorted(set(b[d].dropna().unique()) | set(c[d].dropna().unique()), key=str)
        for s in segs:
            bs, cs = b[b[d] == s], c[c[d] == s]
            if metric.agg in ("rate", "mean"):
                w0, w1 = len(bs) / len(b), len(cs) / len(c)
                r0 = metric.value(bs) if len(bs) else 0.0
                r1 = metric.value(cs) if len(cs) else 0.0
                rate_eff = w1 * (r1 - r0) if len(bs) else 0.0
                mix_eff = (w1 - w0) * r0 if len(bs) else w1 * r1
                tot = rate_eff + mix_eff
                rows.append({"segment": str(s), "base_share": round(w0, 4), "current_share": round(w1, 4),
                             "base_value": round(r0, 4), "current_value": round(r1, 4), "base_n": len(bs), "current_n": len(cs),
                             "rate_effect": round(rate_eff, 5), "mix_effect": round(mix_eff, 5), "total": round(tot, 5),
                             "share_of_change": round(tot / total, 3) if total else None})
            else:
                s0 = metric.value(bs) if len(bs) else 0.0
                s1 = metric.value(cs) if len(cs) else 0.0
                rows.append({"segment": str(s), "base_value": round(s0, 2), "current_value": round(s1, 2),
                             "total": round(s1 - s0, 2), "share_of_change": round((s1 - s0) / total, 3) if total else None})
        rows.sort(key=lambda r: -abs(r["total"]))
        concentration = sum(abs(r["total"]) for r in rows[:2]) / (sum(abs(r["total"]) for r in rows) or 1)
        out["dimensions"].append({"dimension": d, "top2_concentration": round(concentration, 3), "segments": rows[:top]})
    out["dimensions"].sort(key=lambda x: -x["top2_concentration"])
    return out
