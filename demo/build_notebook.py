"""Генерує demo/AI_Analyst_Demo.ipynb (запуск: python demo/build_notebook.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# AI-асистент аналітика — демонстрація на реальних даних

Лабораторна робота 4 · Ярмоленко О. В., ІП-35

**Датасет:** дані freemium-застосунку з ЛР2 — `users.csv` (4 030 рядків), `events.csv` (42 420 подій),
`subscriptions.csv` (323 підписки), січень–серпень 2026.

**Принцип:** усі числа рахує pandas; LLM отримує їх як «факти» і лише інтерпретує.
Кожну відповідь моделі автоматично перевіряє `fact_check`: числа, яких немає в даних, позначаються ⚠️.

| # | Функція | Метод |
|---|---|---|
| 1 | Автоматичний EDA | `auto_eda(df, name)` |
| 2 | Генерація гіпотез | `suggest_hypotheses(df, metrics, dims, date_col)` |
| 3 | Natural Language → pandas | `ask(question, tables)` |
| 4 | Пояснення аномалій | `explain_change(df, metric, date_col, base, current, dims)` |
| 5 | Executive summary | `executive_summary(metrics)` |
| 6 | Власна: перевірка чисел на галюцинації | `fact_check(text, facts)` |
""")

code("""
import os, sys, json
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "ai_analyst").exists() else Path.cwd().parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demo"))

import pandas as pd
from IPython.display import Markdown, display
from ai_analyst import Analyst, Metric, read_raw, fact_check

analyst = Analyst()          # провайдер, модель і ключ — з файлу .env
print("LLM:", analyst.llm.provider, analyst.llm.model)
EXAMPLES = Path("examples"); EXAMPLES.mkdir(exist_ok=True)

def show(res, name):
    md_text = res.to_markdown()
    (EXAMPLES / f"{name}.md").write_text(md_text, encoding="utf-8")
    display(Markdown(md_text))
""")

md("""
## 1. Автоматичний EDA

На вхід — **сирий** CSV, прочитаний як рядки (щоб бачити реальні значення до будь-якого очищення).
pandas рахує профіль: типи, пропуски, формати дат, варіанти написання, викиди, «осиротілі» ключі.
LLM перетворює профіль на список проблем із пріоритетом і конкретними діями.
""")
code("""
raw = {n: read_raw(f"data/raw/{n}.csv") for n in ["users", "events", "subscriptions"]}
{n: d.shape for n, d in raw.items()}
""")
code("""
eda_events = analyst.auto_eda(raw["events"], "events", related={"users": raw["users"]})
show(eda_events, "1_eda_events")
""")
code("""
eda_subs = analyst.auto_eda(raw["subscriptions"], "subscriptions", related={"users": raw["users"]})
show(eda_subs, "1_eda_subscriptions")
""")
md("""
**Перевірка результату.** У ЛР2 проблеми цих таблиць знайдено вручну. Звіримо, чи асистент знайшов їх самостійно
(колонка «знайдено» — пошук ключових слів у відповіді моделі; її варто переглянути очима):
""")
code("""
known = {
    "events": {"дублікати рядків": ["дублік"], "2 формати timestamp": ["формат"], "варіанти назв подій": ["open_app", "view content", "написан", "регістр"],
               "user_id не з users.csv (90001+)": ["9000", "orphan", "осирот", "відсутн"], "події «з майбутнього» після 05.08": ["2026-08-05", "майбутн", "хвіст", "tail"]},
    "subscriptions": {"кома як десятковий роздільник": ["кома", "comma"], "від'ємні суми": ["від'єм", "негатив", "negative"],
                      "валюта usd/$/USD": ["usd", "$"], "end_date < start_date": ["end_date"], "дублікати id": ["дублік"]},
}
rows = []
for table, res in [("events", eda_events), ("subscriptions", eda_subs)]:
    text = json.dumps(res.data, ensure_ascii=False).lower()
    for problem, keys in known[table].items():
        rows.append([table, problem, "✅" if any(k.lower() in text for k in keys) else "❌"])
pd.DataFrame(rows, columns=["таблиця", "відома проблема (з ЛР2)", "знайдено"])
""")

md("""
## Підготовка даних для аналітичних функцій

Очищення — з ЛР2 (`demo/prepare_data.py`). Для гіпотез і аномалій будуємо таблицю «один рядок = один користувач»
з поведінкою за перші 28 днів: `retained_d7` (повернувся на 7–13 день), `started_trial`, `purchased`, `revenue`, `events_28d`.
Беремо лише «зрілих» користувачів (минуло ≥ 28 днів від реєстрації), щоб когорти були порівнянні.
""")
code("""
from prepare_data import load_clean, user_level
users, events, subs = load_clean()
ul = user_level(users, events, subs)
mature = ul[ul.is_mature == 1].copy()
print(f"users {len(users):,} | events {len(events):,} | subscriptions {len(subs):,} | зрілих користувачів {len(mature):,}")
mature.head()
""")

md("""
## 2. Генерація гіпотез

pandas будує набір фактів з id (F1, F2, …): середні значення, сегменти з відхиленням ≥ 15 % і p < 0,1,
динаміку за місяцями, зміну складу аудиторії, найсильніші перетини двох розрізів.
Модель мусить спиратися на конкретні id — тому кожну гіпотезу можна простежити до цифр.
""")
code("""
METRICS = [Metric("утримання D7", "retained_d7", "rate"),
           Metric("конверсія в покупку", "purchased", "rate"),
           Metric("старт тріалу", "started_trial", "rate"),
           Metric("виручка на користувача, $", "revenue", "mean")]
DIMS = ["marketing_channel", "country", "platform"]

# додаткові факти з таблиці подій (теж pandas)
wd = events.groupby(events.event_timestamp.dt.day_name()).size().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
extra = ["Подій за днями тижня (усього): " + ", ".join(f"{k}: {v}" for k, v in wd.items()),
         "Типи контенту у view_content: " + ", ".join(f"{k} {v:.1%}" for k, v in events.content_type.value_counts(normalize=True).items())]

hyp = analyst.suggest_hypotheses(mature, METRICS, DIMS, "registration_date", name="user_level",
                                 context="freemium-застосунок; продакт каже, що з новими користувачами останніх 2 місяців «щось не так»",
                                 extra_facts=extra)
show(hyp, "2_hypotheses")
""")
code("""
# факти, на які спиралася модель (перші 12 з усіх)
pd.DataFrame(hyp.facts)[["id", "fact"]].head(12)
""")

md("""
## 3. Natural Language → pandas

Асистент отримує лише **схему** таблиць (типи, діапазони, приклади значень), генерує pandas-код,
код проходить статичну перевірку (без import, файлів, мережі, `__dunder__`) і виконується на копіях даних.
Якщо код падає — модель отримує текст помилки й виправляє його (одна спроба). Код завжди показується.
""")
code("""
tables = {"users": users, "events": events, "subscriptions": subs}
q1 = analyst.ask("Покажи топ-5 країн за сумарною виручкою від підписок і кількість платників у кожній", tables)
show(q1, "3_ask_top_countries")
""")
code("""
q2 = analyst.ask("Який середній DAU по місяцях? DAU — унікальні користувачі з будь-якою подією за день", tables)
show(q2, "3_ask_dau")
""")
code("""
q3 = analyst.ask("Яка конверсія з start_trial у purchase за маркетинговими каналами? Відсортуй за спаданням", tables)
show(q3, "3_ask_trial_conversion")
""")
md("**Крайні випадки:** нелогічний запит і запит, на який у даних немає відповіді.")
code("""
q4 = analyst.ask("Яка погода була в Києві в день найбільшої кількості реєстрацій?", tables)
show(q4, "3_ask_weather")
""")
code("""
q5 = analyst.ask("Скільки користувачів відписалися через погану підтримку?", tables)
show(q5, "3_ask_no_data")
""")

md("""
## 4. Пояснення аномалії

Утримання D7 у когортах червня–липня різко нижче, ніж у січні–травні. Асистент розкладає зміну метрики
за розрізами (rate/mix-декомпозиція): чи метрика впала всередині сегментів, чи змінився склад аудиторії,
і які сегменти дали найбільший внесок. LLM формулює гіпотезу причини на основі цієї декомпозиції.
""")
code("""
anom = analyst.explain_change(mature, Metric("утримання D7", "retained_d7", "rate"), "registration_date",
                              base=("2026-01-01", "2026-05-31"), current=("2026-06-01", "2026-07-08"),
                              dims=DIMS, base_label="когорти січня–травня", cur_label="когорти червня–липня")
show(anom, "4_explain_retention")
""")
code("""
# декомпозиція, яку отримала модель (pandas): розріз з найбільшою концентрацією зміни
dim = anom.facts["dimensions"][0]
print(dim["dimension"], "— частка зміни в топ-2 сегментах:", dim["top2_concentration"])
pd.DataFrame(dim["segments"])
""")

md("""
## 5. Executive summary

Метрики рахує pandas → асистент пише короткий текст для CEO: що сталося, чому важливо, що робити.
""")
code("""
old = mature[mature.registration_date < "2026-06-01"]
new = mature[mature.registration_date >= "2026-06-01"]
weeks = lambda d: (d.registration_date.max() - d.registration_date.min()).days / 7
summary_metrics = {
    "період": "когорти січня–травня vs червня–липня 2026 (зрілі, ≥28 днів)",
    "нових користувачів на тиждень": {"січ–трав": round(len(old) / weeks(old)), "черв–лип": round(len(new) / weeks(new))},
    "утримання D7": {"січ–трав": round(old.retained_d7.mean(), 3), "черв–лип": round(new.retained_d7.mean(), 3)},
    "старт тріалу": {"січ–трав": round(old.started_trial.mean(), 3), "черв–лип": round(new.started_trial.mean(), 3)},
    "конверсія в покупку": {"січ–трав": round(old.purchased.mean(), 3), "черв–лип": round(new.purchased.mean(), 3)},
    "виручка на нового користувача, $": {"січ–трав": round(old.revenue.mean(), 2), "черв–лип": round(new.revenue.mean(), 2)},
    "подій за перші 28 днів (медіана)": {"січ–трав": int(old.events_28d.median()), "черв–лип": int(new.events_28d.median())},
    "внесок у падіння утримання": "рівномірно в усіх каналах, країнах і платформах (rate-ефект, не зміна складу)",
}
(EXAMPLES / "metrics.json").write_text(json.dumps(summary_metrics, ensure_ascii=False, indent=1), encoding="utf-8")
summ = analyst.executive_summary(summary_metrics, context="щотижневий апдейт для CEO")
show(summ, "5_executive_summary")
""")

md("""
## 6. Власна функція: перевірка чисел на галюцинації

`fact_check` витягує з тексту всі числа (12,3 % / $93 750 / ~6K / 0.42) і шукає їх серед фактів pandas з урахуванням
округлення та перетворення частка ↔ відсоток. Він вбудований у всі функції вище (рядок ✅/⚠️ під кожною відповіддю).
Нижче — навмисно «зіпсований» текст: два числа правильні, одне вигадане.
""")
code("""
fake = ("Утримання D7 впало з 71,3% до 20,4%, а конверсія в покупку — до 5,8%.")
print(fact_check(fake, anom.facts | {"summary": summary_metrics}))
""")
code("""
# підсумок перевірок по всіх відповідях моделі
pd.DataFrame([(n, r.check.checked, len(r.check.verified), ", ".join(r.check.unverified) or "—")
              for n, r in [("EDA events", eda_events), ("EDA subscriptions", eda_subs), ("гіпотези", hyp),
                           ("топ країн", q1), ("DAU", q2), ("trial→purchase", q3), ("аномалія", anom), ("summary", summ)] if r.check],
             columns=["функція", "чисел у тексті", "підтверджено", "не знайдено в даних"])
""")

md("""
## 7. Інші крайні випадки
""")
code("""
for title, fn in [("порожня таблиця", lambda: analyst.auto_eda(pd.DataFrame(), "empty")),
                  ("порожнє питання", lambda: analyst.ask("   ", tables)),
                  ("порожній період", lambda: analyst.explain_change(mature, METRICS[0], "registration_date",
                                                                      ("2030-01-01", "2030-02-01"), ("2026-06-01", "2026-07-01"), DIMS))]:
    try:
        fn(); print(title, "→ виконано")
    except ValueError as e:
        print(f"{title} → ValueError: {e}")
""")
code("""
# статистика викликів LLM за прогін (журнал logs/llm_calls.jsonl)
log = pd.read_json("logs/llm_calls.jsonl", lines=True)
log["in"] = log.usage.str.get("in"); log["out"] = log.usage.str.get("out")
log.groupby("tag").agg(викликів=("tag", "size"), сек_середнє=("seconds", "mean"), токенів_in=("in", "sum"), токенів_out=("out", "sum")).round(1)
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "demo/AI_Analyst_Demo.ipynb")
print("ok", len(C), "cells")
