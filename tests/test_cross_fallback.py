"""Офлайн-тесты фолбэк-цепочки этапа 3 (кросс-аудит) в гибридном режиме:
cross_model (gemini-3.8-flash) → gemini-flash-latest → основной провайдер (deepseek-chat)."""

from __future__ import annotations

import asyncio

import pytest

import report_builder
from analyzer import CROSS_FALLBACK_GEMINI_MODEL, AnalyzerError, RequirementsAnalyzer
from llm_providers import LLMAuthError, LLMOverloadedError
from schemas import SetIssueType
from test_agent import SAMPLE_DOC, FakeProvider


class GeminiLike(FakeProvider):
    """Нативный Structured Output (схема НЕ в промпте); выбранные модели «перегружены» (503)."""

    name, label, schema_in_prompt = "gemini", "Google Gemini", False

    def __init__(self, failing: set[str], error: type[Exception] = LLMOverloadedError) -> None:
        super().__init__()
        self.failing, self.error, self.models = failing, error, []

    async def generate_json(self, *, model, system, turns, schema, max_tokens):
        self.models.append(model)
        if model in self.failing:
            raise self.error(f"Gemini: модель «{model}» временно перегружена (503 UNAVAILABLE)")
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
    return asyncio.run(analyzer.run(document=SAMPLE_DOC.strip(), document_name="requirements_hard.md",
                                    agent_version="v1.0.0"))


def _contradictions(run):
    return [i for i in run.set_issues if i.issue_type == SetIssueType.CONTRADICTION]


def test_gemini_fails_on_both_models_then_deepseek_performs_stage3():
    gemini = GeminiLike(failing={"gemini-3.8-flash", CROSS_FALLBACK_GEMINI_MODEL})
    deepseek = DeepSeekLike()
    run = _run(deepseek, gemini, "gemini-3.8-flash")
    assert gemini.models == ["gemini-3.8-flash", CROSS_FALLBACK_GEMINI_MODEL]  # порядок цепочки
    assert run.set_audit_error is None and _contradictions(run)
    assert run.cross_model == "deepseek-chat (DeepSeek)"
    # промпт собран ПОД DeepSeek: схема этапа 3 в system, схема этапа 2 — нет
    assert len(deepseek.cross_systems) == 1
    assert "JSON-схема «CrossAuditResult»" in deepseek.cross_systems[0]
    assert "JSON-схема «BatchAuditResult»" not in deepseek.cross_systems[0]
    note = next(n for n in run.notes if n.startswith("Этап 3 выполнен фолбэк-моделью"))
    assert "gemini-3.8-flash" in note and CROSS_FALLBACK_GEMINI_MODEL in note and "LLMOverloadedError" in note


def test_flash_latest_rescues_stage3_without_touching_deepseek():
    gemini = GeminiLike(failing={"gemini-3.8-flash"})
    deepseek = DeepSeekLike()
    run = _run(deepseek, gemini, "gemini-3.8-flash")
    assert run.cross_model == f"{CROSS_FALLBACK_GEMINI_MODEL} (Google Gemini)"
    assert deepseek.cross_systems == [] and run.set_audit_error is None and _contradictions(run)


def test_primary_cross_model_success_needs_no_fallback():
    gemini = GeminiLike(failing=set())
    run = _run(DeepSeekLike(), gemini, "gemini-3.8-flash")
    assert gemini.models.count("gemini-3.8-flash") == 1 and CROSS_FALLBACK_GEMINI_MODEL not in gemini.models
    assert run.cross_model == "gemini-3.8-flash (Google Gemini)"
    assert not any("фолбэк" in n for n in run.notes)


def test_gemini_auth_error_also_falls_back():
    gemini = GeminiLike(failing={"gemini-3.8-flash", CROSS_FALLBACK_GEMINI_MODEL}, error=LLMAuthError)
    run = _run(DeepSeekLike(), gemini, "gemini-3.8-flash")
    assert run.cross_model == "deepseek-chat (DeepSeek)" and run.set_audit_error is None


def test_whole_chain_failing_keeps_report_with_na_in_summary():
    gemini = GeminiLike(failing={"gemini-3.8-flash", CROSS_FALLBACK_GEMINI_MODEL})
    run = _run(DeepSeekLike(fail_cross=True), gemini, "gemini-3.8-flash")
    assert run.set_audit_error and run.cross_model == ""
    assert any(n.startswith("Этап 3: все модели цепочки недоступны") for n in run.notes)
    assert all(r.verdict is not None for r in run.requirements)  # этап 2 не пострадал
    cats = report_builder.key_defect_categories(run)
    assert cats[1].count == "Н/Д"


def test_deepseek_only_mode_puts_cross_schema_into_stage3_prompt():
    """Регрессия: без гибрида этап 3 получал промпт со схемой только этапа 2."""
    deepseek = DeepSeekLike()
    run = _run(deepseek)
    assert "JSON-схема «CrossAuditResult»" in deepseek.cross_systems[0]
    assert run.set_audit_error is None


@pytest.mark.parametrize("cross_model, rows", [
    ("deepseek-chat (DeepSeek)", [("Модель аудита (этапы 2–3)", "deepseek-chat")]),
    ("gemini-flash-latest (Google Gemini)", [("Модель аудита (этап 2)", "deepseek-chat"),
                                             ("Модель кросс-аудита (этап 3)", "gemini-flash-latest (Google Gemini)")]),
])
def test_passport_shows_which_model_performed_stage3(cross_model, rows):
    run = _run(DeepSeekLike())
    run.cross_model = cross_model
    assert report_builder.stage_model_rows(run) == rows
    md = report_builder.build_report(run).split("## 2.")[0]
    assert all(label in md for label, _ in rows)
