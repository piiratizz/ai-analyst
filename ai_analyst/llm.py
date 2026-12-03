"""Тонкий клієнт до LLM API з JSON-режимом, кешем і журналом викликів.

Підтримувані провайдери (обирається змінною AI_ANALYST_PROVIDER або аргументом):
  * gemini    — Google Gemini API (безкоштовний ключ: https://aistudio.google.com/apikey)
  * openai    — OpenAI Chat Completions (або будь-який OpenAI-сумісний endpoint через OPENAI_BASE_URL)
  * anthropic — Anthropic Messages API

Використовується лише бібліотека requests, без SDK, щоб інструмент мав мінімум залежностей.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

try:  # .env не обов'язковий
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

DEFAULT_MODELS = {
    "gemini": "gemini-3.8-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
}
# запасні моделі: безкоштовні моделі Gemini часто повертають 503 «high demand» — тоді пробуємо наступну
FALLBACK_MODELS = {
    "gemini": ["gemini-3.5-flash", "gemini-flash-latest", "gemini-3.1-flash-lite"],
    "openai": [],
    "anthropic": [],
}
KEY_ENV = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    data: dict | list | None
    model: str
    cached: bool = False
    seconds: float = 0.0
    usage: dict = field(default_factory=dict)


def _extract_json(text: str):
    """Дістає JSON з відповіді, навіть якщо модель обгорнула його в ```json ... ```."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
        end = max(text.rfind("}"), text.rfind("]"))
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


class LLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None, api_key: str | None = None,
                 temperature: float = 0.2, cache_dir: str | Path | None = ".cache/llm",
                 log_path: str | Path | None = "logs/llm_calls.jsonl", timeout: int = 120, max_retries: int = 4):
        self.provider = (provider or os.getenv("AI_ANALYST_PROVIDER") or "gemini").lower()
        if self.provider not in DEFAULT_MODELS:
            raise LLMError(f"Невідомий провайдер {self.provider!r}; доступні: {', '.join(DEFAULT_MODELS)}")
        self.model = model or os.getenv("AI_ANALYST_MODEL") or DEFAULT_MODELS[self.provider]
        self.api_key = api_key or os.getenv(KEY_ENV[self.provider])
        self.temperature = temperature
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.log_path = Path(log_path) if log_path else None
        self.timeout = timeout
        self.max_retries = max_retries
        env_fb = os.getenv("AI_ANALYST_FALLBACK_MODELS")
        fb = [m.strip() for m in env_fb.split(",")] if env_fb else FALLBACK_MODELS[self.provider]
        self.models = [self.model] + [m for m in fb if m and m != self.model]
        self._active = self.model

    # ------------------------------------------------------------------ public
    def complete_json(self, system: str, user: str, *, tag: str = "") -> LLMResponse:
        """Надсилає промпт і повертає розібраний JSON. Повторює запит, якщо JSON зламаний."""
        key = hashlib.sha256(json.dumps([self.provider, self.model, self.temperature, system, user]).encode()).hexdigest()[:24]
        cached = self._cache_get(key)
        if cached is not None:
            return LLMResponse(text=cached["text"], data=_extract_json(cached["text"]), model=self.model, cached=True)

        last_err = None
        dead = set()                              # моделі, що повернули 404
        for rnd in range(1, self.max_retries + 2):  # кілька «кіл» по всіх моделях з паузою між колами
            for model in self.models:
                if model in dead:
                    continue
                self._active = model
                t0 = time.time()
                try:
                    text, usage = self._call(system, user)
                    data = _extract_json(text)
                except (json.JSONDecodeError, ValueError) as e:  # модель повернула не-JSON — просимо ще раз
                    last_err = LLMError(f"Невалідний JSON від моделі: {e}")
                    user = user + "\n\nПОПЕРЕДНЯ ВІДПОВІДЬ НЕ БУЛА ВАЛІДНИМ JSON. Поверни лише JSON-об'єкт."
                    continue
                except LLMError as e:
                    last_err = e
                    msg = str(e)
                    if "HTTP 404" in msg:
                        dead.add(model)
                        continue
                    if any(c in msg for c in ("HTTP 429", "HTTP 503", "HTTP 500", "HTTP 502", "Мережева")):
                        continue                  # перевантаження — пробуємо наступну модель
                    raise
                dt = time.time() - t0
                self._cache_put(key, text)
                self._log(tag, system, user, text, dt, usage, model)
                return LLMResponse(text=text, data=data, model=model, seconds=dt, usage=usage)
            time.sleep(min(60, 15 * rnd))
        raise last_err or LLMError("LLM не відповіла")

    # ----------------------------------------------------------------- private
    def _call(self, system: str, user: str):
        if not self.api_key:
            raise LLMError(f"Немає API-ключа: задайте змінну {KEY_ENV[self.provider]} (див. README, розділ «Ключ API»).")
        return getattr(self, f"_call_{self.provider}")(system, user)

    def _post(self, url, headers, payload):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        except requests.RequestException as e:
            raise LLMError(f"Мережева помилка: {e}") from e
        if r.status_code != 200:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:400]}")
        return r.json()

    def _call_gemini(self, system, user):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self._active}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": self.temperature, "responseMimeType": "application/json"},
        }
        js = self._post(url, {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}, payload)
        try:
            parts = js["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except (KeyError, IndexError) as e:
            raise LLMError(f"Неочікувана відповідь Gemini: {str(js)[:400]}") from e
        u = js.get("usageMetadata", {})
        return text, {"in": u.get("promptTokenCount"), "out": u.get("candidatesTokenCount")}

    def _call_openai(self, system, user):
        base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        payload = {"model": self._active, "temperature": self.temperature, "response_format": {"type": "json_object"},
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        js = self._post(f"{base}/chat/completions", {"Authorization": f"Bearer {self.api_key}"}, payload)
        u = js.get("usage", {})
        return js["choices"][0]["message"]["content"], {"in": u.get("prompt_tokens"), "out": u.get("completion_tokens")}

    def _call_anthropic(self, system, user):
        payload = {"model": self._active, "max_tokens": 4096, "temperature": self.temperature, "system": system,
                   "messages": [{"role": "user", "content": user}]}
        js = self._post("https://api.anthropic.com/v1/messages",
                        {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}, payload)
        u = js.get("usage", {})
        return "".join(b.get("text", "") for b in js["content"]), {"in": u.get("input_tokens"), "out": u.get("output_tokens")}

    def _cache_get(self, key):
        if not self.cache_dir:
            return None
        p = self.cache_dir / f"{key}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def _cache_put(self, key, text):
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{key}.json").write_text(json.dumps({"text": text}, ensure_ascii=False), encoding="utf-8")

    def _log(self, tag, system, user, text, dt, usage, model=None):
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": tag, "provider": self.provider, "model": model or self.model,
               "seconds": round(dt, 2), "usage": usage, "system": system, "user": user, "response": text}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
