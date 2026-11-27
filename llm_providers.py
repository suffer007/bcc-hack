"""Единый асинхронный интерфейс к LLM-провайдерам: Google Gemini и DeepSeek.

Анализатор работает только с `LLMProvider.generate_json(...)` и не знает, какой SDK под капотом.

- Gemini (google-genai): нативный Structured Output — `response_mime_type="application/json"` +
  `response_schema=<Pydantic-модель>`; неявное кэширование общего префикса (Gemini 2.5+);
  экспоненциальный retry при 429 / RESOURCE_EXHAUSTED (бесплатный тариф AI Studio).
- DeepSeek (OpenAI-совместимый API): JSON Mode `response_format={"type": "json_object"}`,
  схема передаётся текстом в системном промпте; автоматический дисковый кэш префикса
  (cache hit / cache miss тарифицируются раздельно).
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel

Role = Literal["user", "assistant"]


# ---------------------------------------------------------------------------
# Ошибки, независимые от провайдера
# ---------------------------------------------------------------------------


class LLMError(RuntimeError):
    """Базовая ошибка вызова LLM."""


class LLMAuthError(LLMError):
    """Неверный или отсутствующий API-ключ."""


class LLMRateLimitError(LLMError):
    """Исчерпан лимит запросов/квота (после всех повторов)."""


class LLMOverloadedError(LLMRateLimitError):
    """Модель временно перегружена на стороне провайдера (503 UNAVAILABLE) — квота при этом не исчерпана."""


class LLMModelNotFoundError(LLMError):
    """Модель не найдена или недоступна для ключа."""


class LLMConnectionError(LLMError):
    """Сетевая ошибка."""


# ---------------------------------------------------------------------------
# Контракт
# ---------------------------------------------------------------------------


@dataclass
class TokenUsage:
    input_tokens: int = 0  # вход без кэша (cache miss)
    output_tokens: int = 0  # выход, включая токены рассуждений
    cache_read_tokens: int = 0  # вход из кэша (cache hit)


@dataclass
class LLMResponse:
    text: str
    finish_reason: str  # "stop" | "length" | "blocked" | "other"
    usage: TokenUsage = field(default_factory=TokenUsage)
    detail: str = ""


class LLMProvider(Protocol):
    name: str
    label: str
    default_concurrency: int
    schema_in_prompt: bool  # True — схему нужно описать в системном промпте (нет нативного Structured Output)
    extraction_chunk_chars: int
    max_output_tokens: int

    async def generate_json(
        self, *, model: str, system: str, turns: list[tuple[Role, str]], schema: type[BaseModel], max_tokens: int
    ) -> LLMResponse: ...

    async def prewarm(self, *, model: str, system: str) -> TokenUsage | None: ...

    async def aclose(self) -> None: ...


# ---------------------------------------------------------------------------
# Google Gemini
# ---------------------------------------------------------------------------

_RETRY_DELAY = re.compile(r"(\d+(?:\.\d+)?)s")


def _gemini_retry_delay(details: Any) -> float | None:
    """Достаёт RetryInfo.retryDelay из ошибки 429 (например «37s»)."""
    try:
        items = details.get("error", {}).get("details", []) if isinstance(details, dict) else details or []
        for item in items:
            if isinstance(item, dict) and "retryDelay" in item:
                m = _RETRY_DELAY.match(str(item["retryDelay"]))
                if m:
                    return float(m.group(1))
    except Exception:  # noqa: BLE001
        return None
    return None


class GeminiProvider:
    name = "gemini"
    label = "Google Gemini"
    default_concurrency = 2  # бесплатный тариф AI Studio: низкий RPM
    schema_in_prompt = False
    extraction_chunk_chars = 24_000
    max_output_tokens = 65_536

    # 429 — квота; 503 — модель перегружена; 504 — сервер не уложился в дедлайн (тоже временная перегрузка)
    RETRYABLE_STATUS = {"RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED"}
    RETRYABLE_CODES = {429, 503, 504}
    OVERLOAD_STATUS = {"UNAVAILABLE", "DEADLINE_EXCEEDED"}

    def __init__(self, api_key: str, *, max_attempts: int = 1, thinking_budget: int | None = None,
                 timeout_s: float = 25.0) -> None:
        # По умолчанию 1 попытка и 25 с: при 503/429 от Google не ждём retryDelay, а сразу отдаём
        # управление фолбэку (в гибридном режиме этап 3 переходит на основной провайдер).
        from google import genai
        from google.genai import types

        # Таймаут на один HTTP-запрос: без него зависшее соединение блокирует прогон бесконечно
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self.timeout_s = timeout_s
        self.max_attempts = max(1, max_attempts)
        self.thinking_budget = thinking_budget

    def _config(self, system: str, schema: type[BaseModel], max_tokens: int):
        from google.genai import types

        kwargs: dict[str, Any] = dict(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.0,
            max_output_tokens=max_tokens,
        )
        if self.thinking_budget is not None:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)
        return types.GenerateContentConfig(**kwargs)

    async def _generate(self, *, model: str, contents: Any, config: Any):
        from google.genai import errors

        for attempt in range(1, self.max_attempts + 1):
            try:
                return await self._client.aio.models.generate_content(model=model, contents=contents, config=config)
            except errors.APIError as exc:
                status = (exc.status or "").upper()
                message = exc.message or str(exc)
                if exc.code in self.RETRYABLE_CODES or status in self.RETRYABLE_STATUS:
                    if attempt < self.max_attempts:
                        # 5 с → 10 с (экспонента) + джиттер; если сервер прислал retryDelay — ждём его (≤ 60 с)
                        server_delay = _gemini_retry_delay(exc.details)
                        delay = min(60.0, server_delay) if server_delay else 5.0 * 2 ** (attempt - 1)
                        await asyncio.sleep(delay + random.uniform(0, 1))
                        continue
                    if exc.code in (503, 504) or status in self.OVERLOAD_STATUS:
                        raise LLMOverloadedError(
                            f"Gemini: модель «{model}» временно перегружена ({exc.code} {status}) после "
                            f"{self.max_attempts} попыток: {message}") from exc
                    raise LLMRateLimitError(f"Gemini: лимит запросов исчерпан ({status or exc.code}): {message}") from exc
                if exc.code in (401, 403) or "api key" in message.lower():
                    raise LLMAuthError(f"Gemini: ключ отклонён ({status or exc.code}): {message}") from exc
                if exc.code == 404:
                    raise LLMModelNotFoundError(f"Gemini: модель «{model}» не найдена: {message}") from exc
                raise LLMError(f"Gemini API {exc.code} {status}: {message}") from exc
            except Exception as exc:  # noqa: BLE001 — таймауты и сбои транспорта (httpx/aiohttp/OSError)
                if attempt < self.max_attempts:
                    await asyncio.sleep(5.0 * 2 ** (attempt - 1))
                    continue
                kind = "таймаут запроса" if "timeout" in type(exc).__name__.lower() else "сетевая ошибка"
                raise LLMConnectionError(f"Gemini: {kind} ({type(exc).__name__}): {exc}") from exc
        raise LLMError("Gemini: не удалось выполнить запрос")  # pragma: no cover

    async def generate_json(
        self, *, model: str, system: str, turns: list[tuple[Role, str]], schema: type[BaseModel], max_tokens: int
    ) -> LLMResponse:
        from google.genai import types

        contents = [
            types.Content(role="user" if role == "user" else "model", parts=[types.Part.from_text(text=text)])
            for role, text in turns
        ]
        resp = await self._generate(model=model, contents=contents, config=self._config(system, schema, max_tokens))

        meta = resp.usage_metadata
        prompt = (meta.prompt_token_count or 0) if meta else 0
        cached = (meta.cached_content_token_count or 0) if meta else 0
        usage = TokenUsage(
            input_tokens=max(0, prompt - cached),
            cache_read_tokens=cached,
            output_tokens=((meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)) if meta else 0,
        )

        feedback = getattr(resp, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            return LLMResponse("", "blocked", usage, f"prompt заблокирован: {feedback.block_reason}")
        candidate = resp.candidates[0] if resp.candidates else None
        reason = getattr(getattr(candidate, "finish_reason", None), "name", "") or "STOP"
        mapped = {"STOP": "stop", "MAX_TOKENS": "length"}.get(reason)
        if mapped is None:
            mapped = "blocked" if reason in {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "RECITATION"} else "other"
        try:
            text = resp.text or ""
        except ValueError:
            text = ""
        return LLMResponse(text, mapped, usage, reason)

    async def prewarm(self, *, model: str, system: str) -> TokenUsage | None:
        # Неявное кэширование Gemini срабатывает само; отдельный прогрев потратил бы запрос из квоты free tier.
        return None

    async def aclose(self) -> None:
        try:
            await self._client.aio.aclose()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# DeepSeek (OpenAI-совместимый API)
# ---------------------------------------------------------------------------


class DeepSeekProvider:
    name = "deepseek"
    label = "DeepSeek"
    default_concurrency = 5
    schema_in_prompt = True
    extraction_chunk_chars = 12_000  # выход deepseek-chat ограничен 8K токенов
    max_output_tokens = 8_192

    def __init__(self, api_key: str, *, base_url: str = "https://api.deepseek.com", max_retries: int = 3) -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=max_retries, timeout=600.0)

    @staticmethod
    def _usage(raw: Any) -> TokenUsage:
        if raw is None:
            return TokenUsage()
        hit = getattr(raw, "prompt_cache_hit_tokens", None)
        miss = getattr(raw, "prompt_cache_miss_tokens", None)
        prompt = getattr(raw, "prompt_tokens", 0) or 0
        if hit is None and miss is None:
            details = getattr(raw, "prompt_tokens_details", None)
            hit = getattr(details, "cached_tokens", 0) or 0
            miss = prompt - hit
        return TokenUsage(
            input_tokens=int(miss or 0), cache_read_tokens=int(hit or 0),
            output_tokens=getattr(raw, "completion_tokens", 0) or 0,
        )

    async def _create(self, **kwargs: Any):
        import openai

        try:
            return await self._client.chat.completions.create(**kwargs)
        except openai.AuthenticationError as exc:
            raise LLMAuthError(f"DeepSeek: ключ отклонён: {exc.message}") from exc
        except openai.PermissionDeniedError as exc:
            raise LLMAuthError(f"DeepSeek: доступ запрещён: {exc.message}") from exc
        except openai.NotFoundError as exc:
            raise LLMModelNotFoundError(f"DeepSeek: модель «{kwargs.get('model')}» не найдена: {exc.message}") from exc
        except openai.RateLimitError as exc:
            raise LLMRateLimitError(f"DeepSeek: лимит запросов: {exc.message}") from exc
        except openai.APIConnectionError as exc:
            raise LLMConnectionError(f"DeepSeek: сетевая ошибка: {exc}") from exc
        except openai.APIStatusError as exc:
            if exc.status_code == 402:
                raise LLMError("DeepSeek: недостаточно средств на балансе (402).") from exc
            raise LLMError(f"DeepSeek API {exc.status_code}: {exc.message}") from exc

    async def generate_json(
        self, *, model: str, system: str, turns: list[tuple[Role, str]], schema: type[BaseModel], max_tokens: int
    ) -> LLMResponse:
        messages = [{"role": "system", "content": system}] + [{"role": r, "content": t} for r, t in turns]
        resp = await self._create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=min(max_tokens, self.max_output_tokens),
        )
        choice = resp.choices[0] if resp.choices else None
        reason = (choice.finish_reason if choice else "") or "stop"
        mapped = {"stop": "stop", "length": "length", "content_filter": "blocked"}.get(reason, "other")
        text = (choice.message.content if choice and choice.message else "") or ""
        return LLMResponse(text, mapped, self._usage(resp.usage), reason)

    async def prewarm(self, *, model: str, system: str) -> TokenUsage | None:
        """Строит дисковый кэш префикса (system + документ), пока идёт этап 1."""
        resp = await self._create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": "Ответь JSON: {}"}],
            response_format={"type": "json_object"},
            max_tokens=1,
        )
        return self._usage(resp.usage)

    async def aclose(self) -> None:
        await self._client.close()


# ---------------------------------------------------------------------------
# Фабрика
# ---------------------------------------------------------------------------

PROVIDERS = ("gemini", "deepseek")
DEFAULT_MODELS = {"gemini": "gemini-3.8-flash", "deepseek": "deepseek-chat"}


def resolve_api_key(provider: str) -> str | None:
    if provider == "gemini":
        return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return os.getenv("DEEPSEEK_API_KEY")


def _key_is_placeholder(key: str) -> bool:
    return not key.strip() or key.strip().lower().startswith("your_")


def create_provider(provider: str) -> LLMProvider:
    provider = provider.strip().lower()
    if provider not in PROVIDERS:
        raise LLMError(f"Неизвестный LLM_PROVIDER «{provider}». Допустимо: {', '.join(PROVIDERS)}.")
    key = resolve_api_key(provider)
    if not key or _key_is_placeholder(key):
        env = "GEMINI_API_KEY" if provider == "gemini" else "DEEPSEEK_API_KEY"
        raise LLMAuthError(f"Не задан {env}. Впишите ключ в файл .env (см. README).")
    if provider == "gemini":
        budget = os.getenv("GEMINI_THINKING_BUDGET", "").strip()
        return GeminiProvider(key, thinking_budget=int(budget) if budget else None,
                              max_attempts=int(os.getenv("GEMINI_MAX_ATTEMPTS", "1") or 1),
                              timeout_s=float(os.getenv("GEMINI_TIMEOUT_S", "25") or 25))
    return DeepSeekProvider(key, base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))


def schema_prompt(name: str, schema: type[BaseModel]) -> str:
    """Текстовое описание JSON-схемы для провайдеров без нативного Structured Output."""
    from schemas import tool_input_schema

    return f"JSON-схема «{name}»:\n{json.dumps(tool_input_schema(schema), ensure_ascii=False, separators=(',', ':'))}"
