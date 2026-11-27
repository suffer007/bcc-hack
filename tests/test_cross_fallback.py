"""Офлайн-тесты фолбэка этапа 3 (кросс-аудит) в гибридном режиме:
cross_model (gemini-3.8-flash) → сразу основной провайдер (deepseek-chat), без промежуточной Gemini-модели."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

import llm_providers
import report_builder
from analyzer import CROSS_INSTRUCTION, AnalyzerError, RequirementsAnalyzer
from llm_providers import GeminiProvider, LLMAuthError, LLMOverloadedError, LLMRateLimitError
from schemas import SetIssueType
from test_agent import SAMPLE_DOC, FakeProvider

ROOT = Path(__file__).resolve().parents[1]


class GeminiLike(FakeProvider):
    """Нативный Structured Output (схема НЕ в промпте); выбранные модели недоступны (503 / 429 / …)."""

    name, label, schema_in_prompt = "gemini", "Google Gemini", False

    def __init__(self, failing: set[str], error: type[Exception] = LLMOverloadedError) -> None:
        super().__init__()
        self.failing, self.error, self.models = failing, error, []

    async def generate_json(self, *, model, system, turns, schema, max_tokens):
        self.models.append(model)
        if model in self.failing:
            raise self.error(f"Gemini: модель «{model}» недоступна")
        return await super().generate_json(model=model, system=system, turns=turns, schema=schema, max_tokens=max_tokens)


class DeepSeekLike(FakeProvider):
    """JSON Mode: схема ответа передаётся в системном промпте."""

    name, label, schema_in_prompt = "deepseek", "DeepSeek", True

    def __init__(self, fail_cross: bool = False) -> None:
        super().__init__()
        self.fail_cross, self.cross_systems = fail_cross, []

    async def generate_json(self, *, model, system, turns, schema, max_tokens):
        if schema.__name__ == "CrossAuditResult":
            self.cross_systems.append(system)
            if self.fail_cross:
                raise AnalyzerError("DeepSeek: невалидный JSON кросс-аудита")
        return await super().generate_json(model=model, system=system, turns=turns, schema=schema, max_tokens=max_tokens)


def _run(main, cross=None, cross_model=None):
    analyzer = RequirementsAnalyzer(main, main_model="deepseek-chat", cross_provider=cross, cross_model=cross_model,
                                    batch_size=6)
    return asyncio.run(analyzer.run(document=SAMPLE_DOC.strip(), document_name="requirements.md",
                                    agent_version="v1.0.0"))


def _contradictions(run):
    return [i for i in run.set_issues if i.issue_type == SetIssueType.CONTRADICTION]


@pytest.mark.parametrize("error", [LLMOverloadedError, LLMRateLimitError])
def test_gemini_failure_switches_stage3_straight_to_deepseek(error):
    gemini = GeminiLike(failing={"gemini-3.8-flash"}, error=error)
    deepseek = DeepSeekLike()
    run = _run(deepseek, gemini, "gemini-3.8-flash")
    assert gemini.models == ["gemini-3.8-flash"]  # без промежуточной gemini-flash-latest
    assert run.set_audit_error is None and _contradictions(run)
    assert run.cross_model == "deepseek-chat (DeepSeek)"
    # промпт собран ПОД DeepSeek: схема этапа 3 в system, схема этапа 2 — нет
    assert len(deepseek.cross_systems) == 1
    assert "JSON-схема «CrossAuditResult»" in deepseek.cross_systems[0]
    assert "JSON-схема «BatchAuditResult»" not in deepseek.cross_systems[0]
    note = next(n for n in run.notes if n.startswith("Этап 3 выполнен фолбэк-моделью"))
    assert "gemini-3.8-flash" in note and error.__name__ in note and "gemini-flash-latest" not in note


def test_primary_cross_model_success_needs_no_fallback():
    gemini = GeminiLike(failing=set())
    deepseek = DeepSeekLike()
    run = _run(deepseek, gemini, "gemini-3.8-flash")
    assert gemini.models.count("gemini-3.8-flash") == 1 and deepseek.cross_systems == []
    assert run.cross_model == "gemini-3.8-flash (Google Gemini)"
    assert not any("фолбэк" in n for n in run.notes)


def test_gemini_auth_error_also_falls_back():
    gemini = GeminiLike(failing={"gemini-3.8-flash"}, error=LLMAuthError)
    run = _run(DeepSeekLike(), gemini, "gemini-3.8-flash")
    assert run.cross_model == "deepseek-chat (DeepSeek)" and run.set_audit_error is None


def test_whole_chain_failing_keeps_report_with_na_in_summary():
    gemini = GeminiLike(failing={"gemini-3.8-flash"})
    run = _run(DeepSeekLike(fail_cross=True), gemini, "gemini-3.8-flash")
    assert run.set_audit_error and run.cross_model == ""
    assert any(n.startswith("Этап 3: все модели цепочки недоступны") for n in run.notes)
    assert all(r.verdict is not None for r in run.requirements)  # этап 2 не пострадал
    assert report_builder.key_defect_categories(run)[1].count == "Н/Д"


def test_deepseek_only_mode_puts_cross_schema_into_stage3_prompt():
    """Регрессия: без гибрида этап 3 получал промпт со схемой только этапа 2."""
    deepseek = DeepSeekLike()
    run = _run(deepseek)
    assert "JSON-схема «CrossAuditResult»" in deepseek.cross_systems[0]
    assert run.set_audit_error is None


@pytest.mark.parametrize("cross_model, rows", [
    ("deepseek-chat (DeepSeek)", [("Модель аудита (этапы 2–3)", "deepseek-chat")]),
    ("gemini-3.8-flash (Google Gemini)", [("Модель аудита (этап 2)", "deepseek-chat"),
                                          ("Модель кросс-аудита (этап 3)", "gemini-3.8-flash (Google Gemini)")]),
])
def test_passport_shows_which_model_performed_stage3(cross_model, rows):
    run = _run(DeepSeekLike())
    run.cross_model = cross_model
    assert report_builder.stage_model_rows(run) == rows
    md = report_builder.build_report(run).split("## 2.")[0]
    assert all(label in md for label, _ in rows)


# ---------------------------------------------------------------------------
# Латентность этапа 3: 1 попытка к Gemini, короткий таймаут, сжатый ответ кросс-аудита
# ---------------------------------------------------------------------------


def test_gemini_defaults_fail_fast_without_retry_delay(monkeypatch):
    provider = GeminiProvider("AIza-offline")
    assert provider.max_attempts == 1 and provider.timeout_s == 25
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-offline")
    monkeypatch.delenv("GEMINI_MAX_ATTEMPTS", raising=False)
    monkeypatch.delenv("GEMINI_TIMEOUT_S", raising=False)
    created = llm_providers.create_provider("gemini")
    assert created.max_attempts == 1 and created.timeout_s == 25


def test_single_attempt_does_not_sleep_on_overload(monkeypatch):
    from google.genai import errors

    from schemas import ExtractionResult

    sleeps = []

    async def overloaded(**_kw):
        raise errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand",
                                                 "details": [{"retryDelay": "37s"}]}})

    async def record_sleep(delay, *_a, **_k):
        sleeps.append(delay)

    monkeypatch.setattr(llm_providers.asyncio, "sleep", record_sleep)
    provider = GeminiProvider("AIza-offline")
    monkeypatch.setattr(provider._client.aio.models, "generate_content", overloaded)
    with pytest.raises(LLMOverloadedError):
        asyncio.run(provider.generate_json(model="gemini-3.8-flash", system="s", turns=[("user", "u")],
                                           schema=ExtractionResult, max_tokens=10))
    assert sleeps == []  # retryDelay 37 с не ждём — сразу фолбэк


def test_env_example_enables_retries_for_gemini_only_runs():
    """.env.example — для проверяющего, который запускает агента только на Gemini: повторы при 503/429 включены.
    Код по умолчанию (без .env) остаётся fail-fast: 1 попытка — это проверяет test_gemini_defaults_fail_fast…"""
    env = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "\nGEMINI_MAX_ATTEMPTS=3\n" in env and "\nGEMINI_TIMEOUT_S=20\n" in env


def test_cross_instruction_limits_output_volume():
    assert "10–12" in CROSS_INSTRUCTION and "не больше 12" in CROSS_INSTRUCTION
    assert "1–2 конкретных предложения" in CROSS_INSTRUCTION
    assert "сначала все CONTRADICTION" in CROSS_INSTRUCTION  # противоречия не вытесняются лимитом


def test_cross_instruction_checks_api_contract_consistency():
    """Сжатие ответа не должно терять пробелы API-контракта (регрессия финального прогона по ТЗ БЦК)."""
    for rule in ("описан метод API", "GET не изменяет состояние", "ошибка не возвращается с кодом успеха",
                 "тип и единица измерения одного поля совпадают"):
        assert rule in CROSS_INSTRUCTION, rule
