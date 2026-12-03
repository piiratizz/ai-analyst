"""AI-асистент аналітика: 5 функцій поверх pandas + LLM.

    from ai_analyst import Analyst
    a = Analyst()                      # провайдер/ключ — з .env
    a.auto_eda(df, "events")           # 1. автоматичний EDA
    a.suggest_hypotheses(df, ...)      # 2. гіпотези з цифрами
    a.ask("топ-5 країн за виручкою", tables)   # 3. NL → pandas (код видно)
    a.explain_change(df, metric, ...)  # 4. пояснення аномалії
    a.executive_summary(metrics)       # 5. executive summary
    # 6. власна функція: fact_check — кожна відповідь LLM перевіряється на вигадані числа
"""
from __future__ import annotations

import ast
import json
import textwrap
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import prompts as P
from .facts import Metric, build_facts, decompose_change
from .llm import LLMClient
from .profile import cross_table_checks, profile_table, schema_for_prompt
from .verify import FactCheck, fact_check


def _dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False, indent=1, default=str)


def _text_of(obj) -> str:
    """Збирає весь текст відповіді LLM для перевірки чисел."""
    if isinstance(obj, dict):
        return "\n".join(_text_of(v) for k, v in obj.items() if k not in ("evidence_fact_ids", "code"))
    if isinstance(obj, list):
        return "\n".join(_text_of(v) for v in obj)
    return str(obj)


# ======================================================================= results
@dataclass
class Result:
    kind: str
    data: dict
    facts: object = None
    check: FactCheck | None = None
    meta: dict = field(default_factory=dict)

    def __getitem__(self, k):
        return self.data[k]

    def _repr_markdown_(self):
        return self.to_markdown()

    def to_markdown(self) -> str:
        return getattr(self, f"_md_{self.kind}")()

    def _check_line(self):
        if self.check is None:
            return ""
        icon = "✅" if self.check.ok else "⚠️"
        return f"\n> {icon} {self.check}\n"

    def _md_eda(self):
        d = self.data
        out = [f"### Auto-EDA: `{self.meta['table']}` — якість {d.get('quality_score')}/10",
               f"_{d.get('table_purpose', '')}_", "",
               f"Рядків: **{self.meta['rows']:,}**".replace(",", " ") + f", колонок: **{self.meta['columns']}**, "
               f"повних дублікатів: **{self.meta['dups']}**", "",
               "| Колонка | Тип | Пропуски | Унікальних |", "|---|---|---|---|"]
        for c in self.facts["profile"]["columns_profile"]:
            out.append(f"| {c['column']} | {c['kind']} | {c['missing']} ({c['missing_share'] * 100:.1f}%) | {c['unique']} |")
        out += ["", "**Проблеми якості (інтерпретація LLM):**", "", "| Рівень | Колонка | Проблема | Як виправити |", "|---|---|---|---|"]
        for i in d.get("issues", []):
            out.append(f"| {i.get('severity')} | {i.get('column')} | {i.get('problem')} — {i.get('impact', '')} | {i.get('fix')} |")
        out += ["", "**Розподіли:**"] + [f"- {x}" for x in d.get("distributions", [])]
        out += ["", "**Перші висновки:**"] + [f"- {x}" for x in d.get("first_conclusions", [])]
        return "\n".join(out) + self._check_line()

    def _md_hypotheses(self):
        ids = {f["id"]: f["fact"] for f in self.facts}
        out = [f"### Гіпотези для перевірки ({len(self.data.get('hypotheses', []))})", ""]
        for i, h in enumerate(self.data.get("hypotheses", []), 1):
            bad = [x for x in h.get("evidence_fact_ids", []) if x not in ids]
            out.append(f"**{i}. [{h.get('priority')}] {h.get('title')}**  ")
            out.append(f"Дані: {h.get('evidence')}  ")
            src = "; ".join(f"{x}: {ids[x]}" for x in h.get("evidence_fact_ids", []) if x in ids)
            out.append(f"<sub>Факти: {src}{' ⚠️ неіснуючі id: ' + ', '.join(bad) if bad else ''}</sub>  ")
            out.append(f"Механізм: {h.get('mechanism')}  ")
            out.append(f"Як перевірити: {h.get('how_to_check')}")
            out.append("")
        return "\n".join(out) + self._check_line()

    def _md_ask(self):
        d = self.data
        out = [f"### ❓ {self.meta['question']}", ""]
        if not d.get("can_answer", True):
            return "\n".join(out + [f"🚫 Неможливо відповісти з цими даними: {d.get('reason')}"])
        out += ["```python", d.get("code", ""), "```", f"_{d.get('explanation', '')}_"]
        if d.get("assumptions"):
            out += ["", "Припущення: " + "; ".join(d["assumptions"])]
        if self.meta.get("repaired"):
            out += ["", f"🔧 Код виправлено після помилки: `{self.meta['first_error']}`"]
        if self.meta.get("error"):
            out += ["", f"❌ Помилка виконання: `{self.meta['error']}`"]
        else:
            r = self.meta["result"]
            if isinstance(r, (pd.DataFrame, pd.Series)):
                out += ["", r.head(20).to_markdown()]
            else:
                out += ["", f"**Результат:** `{r}`"]
        if self.meta.get("answer"):
            out += ["", f"**Відповідь:** {self.meta['answer']}"]
        return "\n".join(out) + self._check_line()

    def _md_anomaly(self):
        d, o = self.data, self.facts["overall"]
        fmt = (lambda x: f"{x * 100:.1f}%") if o["agg"] == "rate" else (lambda x: f"{x:,.2f}".replace(",", " "))
        out = [f"### Пояснення зміни: {o['metric']}",
               f"{self.meta['base_label']}: **{fmt(o['base_value'])}** → {self.meta['cur_label']}: **{fmt(o['current_value'])}**", "",
               f"**{d.get('summary')}**", "", "| Розріз | Сегмент | Ефект | Дані | Коментар |", "|---|---|---|---|---|"]
        for x in d.get("drivers", []):
            out.append(f"| {x.get('dimension')} | {x.get('segment')} | {x.get('effect')} | {x.get('evidence')} | {x.get('comment')} |")
        out += ["", f"**Rate vs mix:** {d.get('rate_vs_mix')}", "", f"**Гіпотеза:** {d.get('hypothesis')}", "",
                "**Альтернативні пояснення:**"] + [f"- {x}" for x in d.get("alternative_explanations", [])]
        out += ["", "**Наступні перевірки:**"] + [f"- {x}" for x in d.get("next_checks", [])]
        return "\n".join(out) + self._check_line()

    def _md_summary(self):
        d = self.data
        out = [f"### {d.get('headline')}", "", "**Що сталося:**"] + [f"- {x}" for x in d.get("what_happened", [])]
        out += ["", f"**Чому це важливо:** {d.get('why_it_matters')}", "", "**Що робити:**"]
        out += [f"- {x}" for x in d.get("next_steps", [])]
        if d.get("risks_and_caveats"):
            out += ["", "**Застереження:**"] + [f"- {x}" for x in d["risks_and_caveats"]]
        return "\n".join(out) + self._check_line()


# ================================================================= safe executor
FORBIDDEN_NAMES = {"eval", "exec", "open", "compile", "__import__", "globals", "locals", "vars", "getattr",
                   "setattr", "delattr", "input", "breakpoint", "exit", "quit", "memoryview", "help"}
FORBIDDEN_ATTRS = {"to_csv", "to_excel", "to_pickle", "to_parquet", "to_sql", "to_json", "to_feather", "to_hdf",
                   "read_csv", "read_excel", "read_pickle", "read_sql", "read_json", "read_parquet", "read_html",
                   "system", "popen", "remove", "unlink", "rmtree", "query_engine"}


class UnsafeCode(ValueError):
    pass


def check_code(code: str):
    """Статична перевірка згенерованого коду: без import, I/O, dunder-атрибутів і небезпечних функцій."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise UnsafeCode("import заборонено")
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            raise UnsafeCode(f"заборонене ім'я {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS):
            raise UnsafeCode(f"заборонений атрибут .{node.attr}")
    return tree


SAFE_BUILTINS = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                 for k in ["abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max",
                           "min", "range", "round", "set", "sorted", "str", "sum", "tuple", "zip", "isinstance", "print"]}


def run_code(code: str, tables: dict[str, pd.DataFrame]):
    check_code(code)
    env = {"__builtins__": SAFE_BUILTINS, "pd": pd, "np": np}
    env.update({k: v.copy() for k, v in tables.items()})  # копії — код не зіпсує оригінальні дані
    exec(compile(code, "<llm>", "exec"), env)
    if "result" not in env:
        raise ValueError("код не створив змінну result")
    return env["result"]


# ===================================================================== assistant
class Analyst:
    def __init__(self, llm: LLMClient | None = None, **llm_kwargs):
        self.llm = llm or LLMClient(**llm_kwargs)

    # ---------------------------------------------------------------- 1. EDA
    def auto_eda(self, df: pd.DataFrame, name: str = "table", related: dict[str, pd.DataFrame] | None = None) -> Result:
        if df is None or len(df) == 0:
            raise ValueError(f"Таблиця {name!r} порожня — EDA неможливий.")
        prof = profile_table(df, name)
        cross = [c for c in cross_table_checks({name: df, **(related or {})}) if name in (c["table"], c["references"])]
        facts = {"profile": prof, "cross": cross}
        r = self.llm.complete_json(P.BASE_SYSTEM, P.EDA_USER.format(table=name, profile=_dumps(prof), cross=_dumps(cross)), tag="eda")
        return Result("eda", r.data, facts, fact_check(_text_of(r.data), facts),
                      {"table": name, "rows": prof["rows"], "columns": prof["columns"], "dups": prof["full_duplicate_rows"]})

    # ---------------------------------------------------------- 2. hypotheses
    def suggest_hypotheses(self, df: pd.DataFrame, metrics: list[Metric] | None = None, dims: list[str] | None = None,
                           date_col: str | None = None, name: str = "table", context: str = "немає",
                           extra_facts: list[str] | None = None, n_min: int = 5, n_max: int = 8, period: str = "M") -> Result:
        if df is None or len(df) == 0:
            raise ValueError("Порожній датасет — гіпотези будувати нема на чому.")
        facts = build_facts(df, metrics, dims, date_col, period=period, extra=extra_facts)
        r = self.llm.complete_json(P.BASE_SYSTEM, P.HYPOTHESES_USER.format(
            table=name, context=context, facts=_dumps(facts), n_min=n_min, n_max=n_max), tag="hypotheses")
        hyps = r.data.get("hypotheses", [])
        known = {f["id"] for f in facts}
        for h in hyps:  # гіпотеза без жодного валідного факту — позначаємо
            h["unsupported"] = not any(x in known for x in h.get("evidence_fact_ids", []))
        return Result("hypotheses", r.data, facts, fact_check(_text_of(hyps), facts))

    # ----------------------------------------------------------- 3. NL→pandas
    def ask(self, question: str, tables: dict[str, pd.DataFrame], answer: bool = True) -> Result:
        if not question or not question.strip():
            raise ValueError("Порожнє питання.")
        schema = schema_for_prompt(tables)
        user = P.NL2PANDAS_USER.format(schema=schema, question=question)
        r = self.llm.complete_json(P.NL2PANDAS_SYSTEM, user, tag="nl2pandas")
        data, meta = dict(r.data), {"question": question}
        if not data.get("can_answer", True) or not data.get("code"):
            data["can_answer"] = False
            return Result("ask", data, None, None, meta)
        code = data["code"]
        for attempt in range(2):
            try:
                meta["result"] = run_code(code, tables)
                break
            except Exception as e:  # noqa: BLE001 — показуємо будь-яку помилку і просимо модель виправити
                err = f"{type(e).__name__}: {e}"
                if attempt == 0 and not isinstance(e, UnsafeCode):
                    meta.update(repaired=True, first_error=err)
                    rr = self.llm.complete_json(P.NL2PANDAS_SYSTEM, user + "\n\n" + P.NL2PANDAS_REPAIR.format(code=code, error=err),
                                                tag="nl2pandas_repair")
                    data.update(rr.data)
                    code = data.get("code", "")
                    if not data.get("can_answer", True) or not code:
                        data["can_answer"] = False
                        return Result("ask", data, None, None, meta)
                else:
                    meta["error"] = err
                    return Result("ask", data, None, None, meta)
        res = meta["result"]
        if answer:
            shown = res.head(20).to_string() if isinstance(res, (pd.DataFrame, pd.Series)) else str(res)
            if isinstance(res, (pd.DataFrame, pd.Series)) and res.empty:
                shown = "(порожній результат)"
            ra = self.llm.complete_json(P.BASE_SYSTEM, P.NL2PANDAS_ANSWER.format(question=question, code=code, result=shown), tag="nl2pandas_answer")
            meta["answer"] = ra.data.get("answer")
            facts = res.to_dict() if isinstance(res, pd.Series) else (res.to_dict("list") if isinstance(res, pd.DataFrame) else res)
            return Result("ask", data, facts, fact_check(meta["answer"] or "", [facts, question]), meta)
        return Result("ask", data, None, None, meta)

    # -------------------------------------------------------- 4. anomalies
    def explain_change(self, df: pd.DataFrame, metric: Metric, date_col: str, base: tuple, current: tuple,
                       dims: list[str], base_label: str | None = None, cur_label: str | None = None) -> Result:
        dec = decompose_change(df, metric, date_col, base, current, dims)
        bl = base_label or f"{base[0]} – {base[1]}"
        cl = cur_label or f"{current[0]} – {current[1]}"
        r = self.llm.complete_json(P.BASE_SYSTEM, P.ANOMALY_USER.format(
            metric=metric.name, base_label=bl, cur_label=cl, overall=_dumps(dec["overall"]),
            decomposition=_dumps(dec["dimensions"])), tag="anomaly")
        return Result("anomaly", r.data, dec, fact_check(_text_of(r.data), dec), {"base_label": bl, "cur_label": cl})

    # ------------------------------------------------------------ 5. summary
    def executive_summary(self, metrics: dict, audience: str = "CEO та продакт-менеджер", context: str = "") -> Result:
        if not metrics:
            raise ValueError("Немає метрик для summary.")
        r = self.llm.complete_json(P.SUMMARY_SYSTEM, P.SUMMARY_USER.format(audience=audience, context=context or "немає",
                                                                           metrics=_dumps(metrics)), tag="summary")
        return Result("summary", r.data, metrics, fact_check(_text_of(r.data), metrics))
