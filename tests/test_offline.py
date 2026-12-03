"""Тести без мережі: LLM підміняється заглушкою. Запуск: python -m pytest -q"""
import json

import pandas as pd
import pytest

from ai_analyst import Analyst, Metric, check_code, fact_check, run_code
from ai_analyst.assistant import UnsafeCode
from ai_analyst.facts import decompose_change
from ai_analyst.llm import LLMResponse


class FakeLLM:
    """Повертає заздалегідь задані відповіді за тегом виклику."""
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def complete_json(self, system, user, tag=""):
        self.calls.append(tag)
        a = self.answers[tag]
        a = a.pop(0) if isinstance(a, list) else a
        return LLMResponse(text=json.dumps(a), data=a, model="fake")


@pytest.fixture
def df():
    return pd.DataFrame({"user_id": range(8), "country": list("AABBAABB"), "paid": [1, 0, 1, 1, 0, 0, 0, 1],
                         "revenue": [10, 0, 5, 5, 0, 0, 0, 7.5],
                         "date": pd.to_datetime(["2026-01-01"] * 4 + ["2026-02-01"] * 4)})


def test_safe_exec_blocks_io():
    for bad in ["import os", "open('x')", "df.to_csv('x')", "df.__class__", "__import__('os')"]:
        with pytest.raises(UnsafeCode):
            check_code(bad)


def test_run_code(df):
    assert run_code("result = df.groupby('country').revenue.sum()", {"df": df})["A"] == 10


def test_fact_check():
    fc = fact_check("Конверсія 12,3% (було 7.5%), виручка $93 750, а ще 55%", {"a": 0.123, "b": "7.5%", "c": 93750})
    assert fc.verified == ["12,3%", "7.5%", "$93 750"] and fc.unverified == ["55%"]


def test_decompose_sums_to_total(df):
    d = decompose_change(df, Metric("paid", "paid"), "date", ("2026-01-01", "2026-01-31"), ("2026-02-01", "2026-02-28"), ["country"])
    total = sum(s["total"] for s in d["dimensions"][0]["segments"])
    assert abs(total - d["overall"]["change_abs"]) < 1e-3


def test_ask_repairs_broken_code(df):
    llm = FakeLLM({"nl2pandas": {"can_answer": True, "code": "result = df.groupby('cntry').revenue.sum()"},
                   "nl2pandas_repair": {"can_answer": True, "code": "result = df.groupby('country').revenue.sum()"},
                   "nl2pandas_answer": {"answer": "Країна A — 10, країна B — 17.5"}})
    r = Analyst(llm=llm).ask("виручка по країнах", {"df": df})
    assert r.meta["repaired"] and r.meta["result"]["B"] == 17.5 and r.check.ok


def test_ask_refuses(df):
    llm = FakeLLM({"nl2pandas": {"can_answer": False, "code": "", "reason": "немає колонки з погодою"}})
    r = Analyst(llm=llm).ask("яка погода в Києві?", {"df": df})
    assert r.data["can_answer"] is False and "погод" in r.to_markdown()


def test_empty_df_raises():
    with pytest.raises(ValueError):
        Analyst(llm=FakeLLM({})).auto_eda(pd.DataFrame(), "empty")
