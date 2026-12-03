# AI Analyst — AI-асистент продуктового аналітика

Лабораторна робота 4 з дисципліни «Методи та інструменти продуктової аналітики» · Ярмоленко Олександр, ІП-35

**AI Analyst** — Python-інструмент (бібліотека + CLI + демо-notebook), який забирає на себе рутинну частину аналітики:
аудит сирих даних, пошук гіпотез, відповіді на питання природною мовою, пояснення падінь метрик і executive summary.
Головний принцип: **усі числа рахує pandas, LLM лише інтерпретує**. Модель отримує пораховані факти з ідентифікаторами
(F1, F2, …), відповідає строгим JSON і мусить посилатися на ці факти. Після цього кожну відповідь перевіряє
вбудований `fact_check`: числа, яких немає в даних, позначаються ⚠️. Тож аналітик одразу бачить, де модель могла вигадати.

Інструмент протестовано на даних freemium-застосунку з ЛР2: `users.csv` (4 030 рядків), `events.csv` (42 420 подій),
`subscriptions.csv` (323 підписки), січень–серпень 2026. На цих даних асистент сам знайшов усі 10 відомих проблем якості
даних. Також він показав, що утримання D7 у когортах червня–липня впало з 71,3 % до 20,4 % рівномірно в усіх сегментах,
тобто це rate-ефект, а не зміна складу аудиторії.

## Реалізовані функції

| # | Функція | Метод / команда CLI | Що робить pandas | Що робить LLM |
|---|---|---|---|---|
| 1 | **Автоматичний EDA** | `auto_eda(df, name)` / `eda` | типи, пропуски, формати дат, варіанти написання, викиди 3×IQR, «хвіст» з майбутнього, осиротілі ключі між таблицями, логічні перевірки (end < start) | пріоритезований список проблем із впливом і кодом виправлення, висновки про якість |
| 2 | **Генерація гіпотез** | `suggest_hypotheses(...)` / `hypotheses` | факти з id: сегменти з відхиленням ≥15 % і p < 0,1, динаміка за місяцями, зміна складу аудиторії, перетини розрізів | 5–8 гіпотез з посиланням на id фактів, механізмом і способом перевірки |
| 3 | **Natural Language → pandas** | `ask(question, tables)` / `ask` | безпечне виконання коду (AST-перевірка, без import/I/O), копії даних | генерує код (його видно), виправляє при помилці, пояснює результат; відмовляє на нелогічні запити |
| 4 | **Пояснення аномалій** | `explain_change(...)` / `explain` | rate/mix-декомпозиція зміни метрики за кожним розрізом, концентрація внеску | драйвери, rate vs mix, гіпотеза причини, альтернативи, наступні перевірки |
| 5 | **Executive summary** | `executive_summary(metrics)` / `summary` | — (метрики на вході) | headline, що сталося, чому важливо, що робити з власниками |
| 6 | **Власна: перевірка чисел на галюцинації** | `fact_check(text, facts)` | парсинг чисел (12,3 % / $93 750 / 4,8K), звірка з фактами з урахуванням округлення | — |

Додатково: працює з різними провайдерами (Gemini, будь-який OpenAI-сумісний API, Anthropic). Якщо безкоштовна модель
перевантажена (HTTP 503), інструмент автоматично переходить на запасну. Відповіді кешуються, тож повторний прогін безкоштовний.
Усі виклики журналюються в `logs/llm_calls.jsonl`. Окремі тести працюють без мережі (`tests/`).

## Скріншоти роботи на реальних даних

Повний прогін з усіма виходами: [`demo/AI_Analyst_Demo.ipynb`](demo/AI_Analyst_Demo.ipynb).
Текстові результати кожної функції лежать у [`examples/`](examples).

**1. Auto-EDA сирої таблиці подій.** Модель отримує лише профіль, порахований pandas; усі 19 чисел у відповіді підтверджені:

![EDA](docs/img/01_eda_events.png)

Звірка з проблемами, знайденими вручну в ЛР2: асистент знайшов усі 10.

![EDA check](docs/img/02_eda_check.png)

**2. Гіпотези.** Кожна гіпотеза містить посилання на факти, з яких узято цифри:

![Hypotheses](docs/img/03_hypotheses.png)

**3. Питання природною мовою → видимий pandas-код → результат → відповідь:**

![Ask](docs/img/04_ask_top_countries.png)

Нелогічний запит: асистент не вигадує відповідь, а пояснює, чому відповісти неможливо.

![Weather](docs/img/06_ask_weather.png)

**4. Пояснення аномалії.** Падіння утримання D7 у когортах червня–липня:

![Anomaly](docs/img/07_anomaly.png)

**5. Executive summary для CEO:**

![Summary](docs/img/09_summary.png)

**6. Перевірка чисел.** Вигадане значення «5,8 %» позначено, а нижче — підсумок перевірок по всіх відповідях:

![Fact check](docs/img/10_factcheck.png)
![Fact check table](docs/img/11_factcheck_table.png)

**CLI:**

![CLI](docs/img/14_cli.png)

## Запуск

### 1. Встановлення

Потрібен Python 3.10+.

```bash
git clone <посилання на цей репозиторій>
cd ai-analyst
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate — macOS/Linux
pip install -r requirements.txt
```

### 2. Ключ API

За замовчуванням використовується **Google Gemini**, у якого є безкоштовний рівень.

1. Відкрийте https://aistudio.google.com/apikey, увійдіть через Google-акаунт і натисніть **Create API key**.
2. Скопіюйте `.env.example` у `.env` і вставте ключ:
   ```
   AI_ANALYST_PROVIDER=gemini
   GEMINI_API_KEY=ваш_ключ
   ```
   Файл `.env` додано в `.gitignore`, тому ключ не потрапить у репозиторій.

Інші провайдери:
- **OpenAI-сумісні API** (OpenAI, Groq, OpenRouter, локальний Ollama): `AI_ANALYST_PROVIDER=openai`, задайте `OPENAI_API_KEY`
  і за потреби `OPENAI_BASE_URL`.
- **Anthropic:** `AI_ANALYST_PROVIDER=anthropic` + `ANTHROPIC_API_KEY`.

Модель можна змінити змінною `AI_ANALYST_MODEL`. За замовчуванням це `gemini-3.8-flash`, із запасними
`gemini-3.5-flash`, `gemini-flash-latest` і `gemini-3.1-flash-lite`.

### 3. Демо-notebook

```bash
python demo/prepare_data.py            # очищення сирих CSV → data/clean/
jupyter notebook demo/AI_Analyst_Demo.ipynb
```

У репозиторії лежить кеш `.cache/llm`, тому notebook відтворює наведені результати навіть без ключа. Щоб отримати
свіжі відповіді моделі, видаліть кеш.

### 4. CLI

```bash
# 1. EDA сирого файлу (+ перевірка зв'язків з іншою таблицею)
python -m ai_analyst eda data/raw/events.csv --related data/raw/users.csv

# 2. Гіпотези
python -m ai_analyst hypotheses data/clean/user_level.csv --metric retained_d7 --metric purchased \
    --metric revenue:mean --dims country platform marketing_channel --date registration_date

# 3. Питання природною мовою (один CSV — доступний як df, або кілька через -t)
python -m ai_analyst ask -t users=data/clean/users.csv -t subscriptions=data/clean/subscriptions.csv \
    "топ-5 країн за виручкою"

# 4. Пояснення зміни метрики між періодами
python -m ai_analyst explain data/clean/user_level.csv --metric retained_d7 --date registration_date \
    --base 2026-01-01 2026-05-31 --current 2026-06-01 2026-07-08 --dims marketing_channel country platform

# 5. Executive summary з JSON метрик
python -m ai_analyst summary examples/metrics.json --out summary.md
```

### 5. Використання як бібліотеки

```python
from ai_analyst import Analyst, Metric, read_raw

a = Analyst()                                   # або Analyst(provider="openai", model="gpt-4o-mini")
print(a.auto_eda(read_raw("events.csv"), "events").to_markdown())
r = a.ask("середній DAU по місяцях", {"events": events_df})
r.data["code"], r.meta["result"], r.check       # код, результат, перевірка чисел
```

### 6. Тести

```bash
python -m pytest -q        # 7 тестів, працюють без API (LLM підміняється заглушкою)
```

## Структура репозиторію

```
ai_analyst/
  llm.py          клієнт LLM: Gemini / OpenAI / Anthropic, JSON mode, кеш, журнал, запасні моделі
  profile.py      детерміністичний профайлінг таблиць (для EDA)
  facts.py        факти для гіпотез, rate/mix-декомпозиція змін
  verify.py       fact_check — перевірка чисел у відповідях LLM
  prompts.py      усі промпти (пояснення — у prompts.md)
  assistant.py    клас Analyst: 5 функцій + безпечний виконавець коду + рендер у Markdown
  cli.py          командний рядок
demo/
  prepare_data.py       очищення даних ЛР2 і таблиця «користувач — поведінка за 28 днів»
  build_notebook.py     генератор демо-notebook
  AI_Analyst_Demo.ipynb виконаний notebook з результатами
data/raw/         сирі CSV з ЛР2
examples/         результати кожної функції у Markdown
docs/img/         скріншоти
logs/             журнал усіх викликів LLM (промпт → відповідь, токени, час)
tests/            офлайн-тести
prompts.md        документація промптів та ітерацій
```

## Технології

Python 3.10+, **pandas** і **numpy** (усі розрахунки), **requests** (HTTP-виклики LLM API без SDK), **python-dotenv**
(ключі), **tabulate** (Markdown-таблиці), **Jupyter** (демо), **pytest**. Як LLM використовувався Google Gemini API
(`gemini-3.5-flash` і `gemini-3.1-flash-lite`) з JSON mode (`responseMimeType: application/json`).

## Обмеження

- `fact_check` перевіряє лише числа. Хибний висновок із правильними числами він не зловить, тому відповідь усе одно
  треба читати критично.
- Дрібні цілі числа (≤ 10) не перевіряються, бо це зазвичай лічильники на кшталт «5 гіпотез». Через це «у 4 рази»
  проходить без позначки. Від таких тверджень захищає правило в промпті.
- NL → pandas виконує згенерований код локально. AST-фільтр блокує import, файли та dunder-атрибути, але це не повна
  пісочниця, тому запускати інструмент слід лише на власних даних.
- Відповіді LLM недетерміновані. Для відтворюваності використовуйте кеш і `temperature=0.2`.
