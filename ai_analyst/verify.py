"""Захист від галюцинацій: перевірка чисел у тексті LLM проти фактів, розрахованих pandas.

Ідея: усі числа рахує pandas і передає моделі як «факти». Після відповіді ми витягуємо з тексту
кожне число й шукаємо його серед фактів (з урахуванням округлення, відсотків, тисяч «K»).
Число, якого немає в даних, позначається як неперевірене — аналітик бачить, де модель могла вигадати.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

# Числа на кшталт 1 234,5 / 1,234.5 / 12.3% / $4.8K / 0.42 / −5
_NUM_RE = re.compile(
    r"(?<![\w.])([-−–]?\$?\d{1,3}(?:[   ,]\d{3})+(?:[.,]\d+)?|[-−–]?\$?\d+(?:[.,]\d+)?)\s*(%|п\.п\.|pp|[KkКк](?![a-zа-яіїє])|тис\.?)?",
)
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?|\b\d{1,2}\.\d{1,2}\.\d{4}\b|\b\d{4}-\d{2}\b")
_IGNORE_CONTEXT = re.compile(r"(тиж(день|ня|нів)|week|W\d|топ-?|top-?|F\d+|гіпотез|крок|етап|рядк|колон|днів|дні|день|місяц)", re.I)


def _flatten_numbers(obj, out: list[float]):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out.append(float(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _flatten_numbers(str(k), out)  # числа бувають і в ключах (напр. top_values: {"amount=8.99": 209})
            _flatten_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _flatten_numbers(v, out)
    elif isinstance(obj, str):
        for m in _NUM_RE.finditer(_DATE_RE.sub(" ", obj)):
            v = _parse(m)
            if v is not None:
                out.append(v[0] / 100 if v[1] == "%" else v[0])


def _parse(m: re.Match):
    raw, unit = m.group(1), (m.group(2) or "").lower()
    s = raw.replace("$", "").replace("−", "-").replace("–", "-").replace("\u00a0", " ").replace("\u202f", " ")
    if re.fullmatch(r"-?\d{1,3}( \d{3})+([.,]\d+)?", s):      # 1 234 / 1 234,5
        s = s.replace(" ", "").replace(",", ".")
    elif re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):     # 1,234 / 1,234.5
        s = s.replace(",", "")
    else:                                                       # 12,05 / 12.05
        s = s.replace(" ", "").replace(",", ".")
    try:
        v = float(s)
    except ValueError:
        return None
    dec = len(s.split(".")[1]) if "." in s else 0
    if unit in ("k", "к", "тис", "тис."):
        v *= 1000
        dec -= 3  # «4.8K» — точність до сотні
    return v, unit, dec


@dataclass
class FactCheck:
    checked: int = 0
    verified: list = field(default_factory=list)
    unverified: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.unverified

    def __str__(self):
        if not self.checked:
            return "Перевірка чисел: чисел у тексті немає."
        s = f"Перевірка чисел: {len(self.verified)}/{self.checked} підтверджено даними"
        if self.unverified:
            s += "; НЕ знайдено у фактах: " + ", ".join(self.unverified)
        return s


def _matches(v: float, unit: str, dec: int, pool: list[float]) -> bool:
    """Число з тексту підтверджене, якщо воно є коректним округленням якогось факту
    (з тією кількістю знаків, що в тексті). Для % факт-частку 0.123 порівнюємо як 12.3."""
    tol = 0.5 * 10 ** (-dec) + 1e-9
    for f in pool:
        cands = [f]
        if unit in ("%", "п.п.", "pp") and abs(f) <= 1.5:
            cands.append(f * 100)
        for g in cands:
            if abs(abs(g) - abs(v)) <= tol:  # знак ігноруємо: «впало на 5%» ↔ −0.05
                return True
    return False


def fact_check(text: str, facts) -> FactCheck:
    """Повертає, які числа з `text` підтверджуються значеннями з `facts` (будь-яка JSON-структура)."""
    pool: list[float] = []
    _flatten_numbers(facts, pool)
    pool = sorted(set(round(x, 6) for x in pool))
    # похідні величини, які модель часто обчислює сама: різниці й відношення пар фактів не рахуємо —
    # саме такі «самостійні» розрахунки і треба помічати як неперевірені.
    res = FactCheck()
    clean = _DATE_RE.sub(" ", text)
    for m in _NUM_RE.finditer(clean):
        parsed = _parse(m)
        if parsed is None:
            continue
        v, unit, dec = parsed
        ctx = clean[max(0, m.start() - 12): m.start()]
        after = clean[m.end(): m.end() + 10]
        if not unit and abs(v) <= 10 and float(v).is_integer():
            continue  # «5 гіпотез», «2 рази» — дрібні лічильники не перевіряємо
        if not unit and 1990 <= v <= 2100 and float(v).is_integer():
            continue  # роки
        if re.search(r"(n\s*[<>≤≥]|менше|понад|більше)\s*$", ctx):
            continue  # пороги з інструкції («n < 100») — не твердження про дані
        if _IGNORE_CONTEXT.search(ctx) or _IGNORE_CONTEXT.match(after.strip()):
            continue
        res.checked += 1
        label = m.group(0).strip()
        (res.verified if _matches(v, unit, dec, pool) else res.unverified).append(label)
    return res
