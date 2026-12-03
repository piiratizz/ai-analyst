"""Готує демо-дані: очищує сирі CSV (логіка з ЛР2) і будує таблицю «один рядок = один користувач».

    python demo/prepare_data.py            # data/raw/*.csv -> data/clean/*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW, OUT = Path("data/raw"), Path("data/clean")
DATA_END = pd.Timestamp("2026-08-05")   # останній день із повним обсягом подій (знайдено на EDA)
COUNTRY_MAP = {"Україна": "UA", "Ukraine": "UA", "ua": "UA", "Poland": "PL", "Germany": "DE",
               "United States": "US", "USA": "US", "United Kingdom": "GB", "UK": "GB"}


def load_clean():
    rd = lambda n: pd.read_csv(RAW / f"{n}.csv", dtype=str, keep_default_na=False)
    users = (rd("users").apply(lambda c: c.str.strip()).replace("", np.nan).drop_duplicates()
             .assign(user_id=lambda d: d.user_id.astype(int),
                     registration_date=lambda d: pd.to_datetime(d.registration_date, format="%Y-%m-%d", errors="coerce")
                     .fillna(pd.to_datetime(d.registration_date, format="%d.%m.%Y", errors="coerce")),
                     country=lambda d: d.country.replace(COUNTRY_MAP),
                     platform=lambda d: d.platform.str.lower().map({"ios": "iOS", "android": "Android"})))
    ev = rd("events")
    events = (ev.assign(user_id=pd.to_numeric(ev.user_id.str.strip(), errors="coerce"),
                        event_name=ev.event_name.str.strip().str.lower().str.replace(" ", "_"),
                        event_timestamp=pd.to_datetime(ev.event_timestamp, format="mixed"))
              .drop_duplicates())
    events = events[events.user_id.isin(users.user_id) & (events.event_timestamp.dt.normalize() <= DATA_END)]
    events = events.astype({"user_id": int})
    events["content_type"] = events.event_params.str.extract(r"content_type=(\w+)", expand=False)
    # дати реєстрації «з майбутнього» замінюємо датою події registration
    reg_ev = events[events.event_name == "registration"].groupby("user_id").event_timestamp.min().dt.normalize()
    fut = users.registration_date > DATA_END
    users.loc[fut, "registration_date"] = users.loc[fut, "user_id"].map(reg_ev)
    users = users[users.registration_date.notna()]
    users[["country", "platform", "marketing_channel"]] = users[["country", "platform", "marketing_channel"]].fillna("unknown")
    subs = (rd("subscriptions").apply(lambda c: c.str.strip()).replace({"": np.nan, "null": np.nan, "NULL": np.nan})
            .assign(subscription_id=lambda d: d.subscription_id.astype(int), user_id=lambda d: d.user_id.astype(int),
                    start_date=lambda d: pd.to_datetime(d.start_date), end_date=lambda d: pd.to_datetime(d.end_date),
                    amount=lambda d: pd.to_numeric(d.amount.str.replace(",", ".")).abs(),
                    currency=lambda d: d.currency.str.upper().replace({"$": "USD"}))
            .drop_duplicates().drop_duplicates(subset="subscription_id"))
    subs = subs[(subs.start_date <= DATA_END) & subs.user_id.isin(users.user_id)]
    return users, events, subs


def user_level(users, events, subs):
    """Таблиця користувачів з поведінковими метриками за перші 28 днів після реєстрації."""
    e = events.merge(users[["user_id", "registration_date"]], on="user_id")
    e["day"] = (e.event_timestamp.dt.normalize() - e.registration_date).dt.days
    w = e[(e.day >= 0) & (e.day < 28)]
    f = lambda name: w[w.event_name == name].groupby("user_id").size()
    ul = users.copy()
    ul["reg_month"] = ul.registration_date.dt.to_period("M").astype(str)
    ul["events_28d"] = ul.user_id.map(w.groupby("user_id").size()).fillna(0).astype(int)
    ul["active_days_28d"] = ul.user_id.map(w.groupby("user_id").day.nunique()).fillna(0).astype(int)
    ul["retained_d7"] = ul.user_id.isin(e[(e.day >= 7) & (e.day < 14)].user_id).astype(int)
    ul["started_trial"] = ul.user_id.isin(f("start_trial").index).astype(int)
    ul["purchased"] = ul.user_id.isin(f("purchase").index).astype(int)
    rev = subs.groupby("user_id").amount.sum()
    ul["revenue"] = ul.user_id.map(rev).fillna(0).round(2)
    ul["is_mature"] = (ul.registration_date + pd.Timedelta(days=28) <= DATA_END).astype(int)
    return ul


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    u, e, s = load_clean()
    ul = user_level(u, e, s)
    for n, d in {"users": u, "events": e, "subscriptions": s, "user_level": ul}.items():
        d.to_csv(OUT / f"{n}.csv", index=False)
        print(f"{n}: {len(d):,} рядків")
