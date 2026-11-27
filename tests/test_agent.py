"""Быстрые офлайн-тесты агента (без сетевых вызовов к LLM API).

Покрывают: детерминированный линтер и FinTech-профиль, расчёт ROI и SRS Quality Score,
защиту от повреждённых/пустых файлов, полный пайплайн на провайдере-заглушке,
генерацию PDF с кириллицей и экспорт исправленного черновика (--fix-output).
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pymupdf
import pytest

import fix_exporter
import linter
import llm_providers
import main
import report_builder
import roi_calculator
from analyzer import RequirementsAnalyzer
from llm_providers import LLMResponse, TokenUsage
from schemas import (
    AuditedDefect,
    AuditedRequirement,
    AuditedSetIssue,
    AuditRun,
    Criterion,
    ModelUsage,
    Requirement,
    SetIssueType,
    Severity,
    Verdict,
)

SECTIONS = ("1. Паспорт прогона", "2. Таблица нарезки требований", "3. Детальная проверка каждого требования",
            "4. Кросс-аудит всего набора требований", "5. Сводка и расчёт ROI", "6. Итоговый вердикт")

SAMPLE_DOC = """# ТЗ: Мобильный перевод между картами

2.1. Система должна быстро обрабатывать переводы между картами клиентов и отправлять push-уведомление, а также SMS.
2.2. Интерфейс перевода должен быть удобным и интуитивно понятным для пользователя.
2.3. Максимальная сумма одного перевода — 500 000 тенге.
2.4. Лимит одного перевода составляет 1 000 000 тенге для всех клиентов.
2.5. При необходимости данные о переводе сохраняются в журнал и т.д.
2.6. Комиссия за перевод списывается с баланса счёта отправителя.
2.7. Для подтверждения перевода клиент вводит OTP, полученный по SMS; в профиле отображается ИИН клиента.
2.8. Система должна интегрироваться с процессингом согласно документу «Спецификация REST API».
"""


# ---------------------------------------------------------------------------
# Вспомогательные построители
# ---------------------------------------------------------------------------


def _req(i: int, quote: str = "Система должна быстро обрабатывать перевод") -> Requirement:
    return Requirement(req_id=f"REQ-{i:03d}", doc_id=f"2.{i}", summary=f"Требование {i}", quote=quote)


def _defect(criterion: Criterion, severity: Severity) -> AuditedDefect:
    return AuditedDefect(criterion=criterion, severity=severity, quote="быстро",
                         explanation="Нельзя написать тест.", recommendation="p95 ≤ 2 с.")


def _run(requirements: list[AuditedRequirement], issues: list[AuditedSetIssue] | None = None,
         usage: list[ModelUsage] | None = None, elapsed: float = 30.0) -> AuditRun:
    return AuditRun(document_name="тест.md", document_chars=1000, started_at="2026-11-26 10:00:00",
                    provider="gemini", provider_label="Google Gemini", main_model="gemini-2.5-flash",
                    fast_model="gemini-2.5-flash", agent_version="v1.0.0", elapsed_seconds=elapsed,
                    requirements=requirements, set_issues=issues or [], usage=usage or [])


class FakeProvider:
    """Провайдер-заглушка: детерминированные ответы по схеме, без сети."""

    name, label, default_concurrency, schema_in_prompt = "gemini", "Google Gemini", 2, False
    extraction_chunk_chars, max_output_tokens = 24_000, 65_536

    def __init__(self) -> None:
        self.calls = 0

    async def generate_json(self, *, model, system, turns, schema, max_tokens):
        self.calls += 1
        user = turns[0][1]
        if schema.__name__ == "ExtractionResult":
            data = {"requirements": [{"doc_id": m.group(1), "summary": m.group(2)[:50], "quote": m.group(2)}
                                     for m in re.finditer(r"^(\d+\.\d+)\.\s+(.+)$", user, re.M)]}
        elif schema.__name__ == "BatchAuditResult":
            ids = re.findall(r"^(REQ-\d{3}) \|", user, re.M)
            quotes = re.findall(r"^Цитата: «(.+)»$", user, re.M)
            audits = []
            for n, (rid, q) in enumerate(zip(ids, quotes)):
                if rid == "REQ-003":
                    audits.append({"req_id": rid, "verdict": "PASS", "defects": []})
                    continue
                crit = ["VERIFIABILITY", "UNAMBIGUITY", "SINGULARITY", "COMPLETENESS"][n % 4]
                defect = {"criterion": crit, "severity": ["critical", "major", "minor"][n % 3],
                          "quote": " ".join(q.split()[:3]), "explanation": "QA не сможет написать автотест.",
                          "recommendation": "Система должна обрабатывать перевод за p95 ≤ "
                                            "[ТРЕБУЕТСЯ УТОЧНЕНИЕ: порог, предлагается 2 с]."}
                audits.append({"req_id": rid, "verdict": "FAIL", "defects": [defect],
                               "improved_requirement": "Система должна быстро обрабатывать переводы."})
            data = {"audits": audits}
        else:
            data = {"issues": [
                {"issue_type": "CONTRADICTION", "severity": "critical", "related_req_ids": ["REQ-003", "REQ-004"],
                 "quotes": ["Максимальная сумма одного перевода — 500 000 тенге"],
                 "description": "Разные лимиты одного перевода.", "risk": "Неверный лимит.",
                 "recommendation": "Единый лимит 500 000 тенге.", "fintech_compliance": True}],
                "overall_comment": "Набор незрелый."}
        return LLMResponse(json.dumps(data, ensure_ascii=False), "stop",
                           TokenUsage(input_tokens=900, output_tokens=400, cache_read_tokens=2100))

    async def prewarm(self, *, model, system):
        return None

    async def aclose(self):
        pass


@pytest.fixture(scope="module")
def pipeline():
    provider = FakeProvider()
    analyzer = RequirementsAnalyzer(provider, main_model="gemini-2.5-flash", batch_size=6)
    run = asyncio.run(analyzer.run(document=SAMPLE_DOC.strip(), document_name="ТЗ_перевод.md", agent_version="v1.0.0"))
    return run, provider


# ---------------------------------------------------------------------------
# Детерминированный линтер
# ---------------------------------------------------------------------------


def test_linter_flags_vague_words_open_list_and_missing_metric():
    cats = {f.category for f in linter.lint_text("Система должна быстро обрабатывать заявки и т.д.")}
    assert {"vague", "open_list", "no_metric"} <= cats


def test_linter_flags_passive_voice_without_actor():
    flags = linter.lint_text("Данные о переводе сохраняются в журнал.")
    assert any(f.category == "passive_no_actor" for f in flags)


def test_linter_accepts_measurable_requirement():
    cats = {f.category for f in linter.lint_text("Система должна формировать выписку за 2 с при 100 RPS.")}
    assert not cats & {"vague", "open_list", "no_metric", "passive_no_actor"}


def test_linter_is_fast_on_large_document():
    report = linter.lint_document(SAMPLE_DOC * 300)  # ~200 KB
    assert report.flags and report.elapsed_ms < 2000


def test_fintech_profile_finds_missing_banking_controls():
    profile = linter.fintech_profile(SAMPLE_DOC, {"REQ-001": "Система должна обрабатывать переводы между картами"})
    assert profile.is_fintech
    assert {g.key for g in profile.gaps} == {"idempotency", "rounding", "masking", "timeout_rollback"}
    audit = next(c for c in profile.controls if c.key == "audit_log")
    assert audit.found and linter.control_status_label(audit) == linter.STATUS_MENTIONED
    assert linter.control_status_label(profile.gaps[0]) == linter.STATUS_NOT_MENTIONED


def test_fintech_profile_ignores_non_banking_documents():
    profile = linter.fintech_profile("3.1. Система должна формировать отчёт о посещаемости занятий.", {})
    assert not profile.is_fintech and not profile.triggers and not profile.gaps


def test_guillemets_never_produce_double_closing_quote():
    assert linter.guillemets("документ «Спецификация API»") == "«документ „Спецификация API“»"
    assert linter.guillemets("«уже в кавычках»") == "«уже в кавычках»"
    assert "»»" not in linter.guillemets("текст «вложенный»")


# ---------------------------------------------------------------------------
# ROI и SRS Quality Score
# ---------------------------------------------------------------------------


def test_srs_quality_score_formula():
    run = _run(
        [AuditedRequirement(requirement=_req(1), verdict=Verdict.FAIL,
                            defects=[_defect(Criterion.VERIFIABILITY, Severity.CRITICAL),
                                     _defect(Criterion.UNAMBIGUITY, Severity.MAJOR)]),
         AuditedRequirement(requirement=_req(2), verdict=Verdict.PASS)],
        [AuditedSetIssue(issue_type=SetIssueType.GAP, severity=Severity.MAJOR, description="d", risk="r",
                         recommendation="x")],
    )
    # (100 − 40 − 15 + 100) / 2 = 72.5; минус штраф набора за major = 4 → 68.5
    assert roi_calculator.quality_score(run) == 68.5


def test_roi_manual_effort_and_prevented_rework(monkeypatch):
    monkeypatch.setenv("ANALYST_HOURLY_RATE_USD", "15")
    monkeypatch.setenv("TEAM_HOURLY_RATE_USD", "20")
    run = _run(
        [AuditedRequirement(requirement=_req(i), verdict=Verdict.FAIL,
                            defects=[_defect(Criterion.VERIFIABILITY, sev)])
         for i, sev in enumerate((Severity.CRITICAL, Severity.MAJOR, Severity.MINOR), 1)],
        elapsed=36.0,
    )
    roi = roi_calculator.calculate_roi(run)
    assert roi.manual_hours == pytest.approx(3 * 4 / 60)
    assert roi.rework_hours_prevented == 8 + 3  # critical 8 ч + major 3 ч, minor 0
    assert roi.manual_cost_usd == pytest.approx(0.2 * 15)
    assert roi.review_hours_saved == pytest.approx(0.2 - 36 / 3600)


def test_deepseek_cost_uses_separate_cache_hit_and_miss_prices():
    usage = ModelUsage(model="deepseek-chat", provider="deepseek", input_tokens=1_000_000,
                       cache_read_input_tokens=1_000_000, output_tokens=1_000_000)
    assert roi_calculator.billed_cost(usage) == pytest.approx(0.28 + 0.028 + 0.42)


def test_gemini_free_tier_is_billed_as_zero(monkeypatch):
    usage = ModelUsage(model="gemini-2.5-flash", provider="gemini", input_tokens=1_000_000, output_tokens=100_000)
    monkeypatch.setenv("GEMINI_FREE_TIER", "true")
    assert roi_calculator.billed_cost(usage) == 0.0
    assert roi_calculator.list_price(usage) == pytest.approx(0.30 + 0.25)
    monkeypatch.setenv("GEMINI_FREE_TIER", "false")
    assert roi_calculator.billed_cost(usage) == pytest.approx(0.55)


def test_price_lookup_prefers_longest_model_prefix():
    assert roi_calculator.price_for("gemini-2.5-flash-lite")[0] == (0.10, 0.40, 0.01)
    assert roi_calculator.price_for("gemini-2.5-flash-preview-09-2025")[0] == (0.30, 2.50, 0.03)
    assert roi_calculator.price_for("gemini-unknown", "gemini")[1] is False


# ---------------------------------------------------------------------------
# Защита от повреждённых и пустых файлов
# ---------------------------------------------------------------------------


def _pdf_with_text(path: Path, text: str = "Requirement 1. The system shall respond within 2 seconds.", **save_kw) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((50, 72), text)
    doc.save(path, **save_kw)
    return path


@pytest.mark.parametrize(
    "name, make, message",
    [
        ("damaged.pdf", lambda p: p.write_bytes(b"%PDF-1.7\n1 0 obj << /Type /Catalog >> garbage\x00\x01"),
         main.MSG_PDF_DAMAGED),
        ("renamed.pdf", lambda p: p.write_text("это не pdf", encoding="utf-8"), main.MSG_PDF_DAMAGED),
        ("locked.pdf", lambda p: _pdf_with_text(p, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="1", owner_pw="2"),
         main.MSG_PDF_ENCRYPTED),
        ("scan.pdf", lambda p: _pdf_with_text(p, text=""), main.MSG_EMPTY),
        ("empty.md", lambda p: p.write_bytes(b""), main.MSG_EMPTY),
        ("short.md", lambda p: p.write_text("  abc \n\n", encoding="utf-8"), main.MSG_EMPTY),
        ("binary.txt", lambda p: p.write_bytes(b"MZ\x90\x00\x03\x00" * 20), main.MSG_BINARY),
        ("bad.txt", lambda p: p.write_bytes(b"\xff\x98\x98 not utf-8 nor cp1251 " * 3), main.MSG_ENCODING),
    ],
)
def test_bad_documents_raise_readable_error(tmp_path, name, make, message):
    path = tmp_path / name
    make(path)
    with pytest.raises(main.DocumentError, match=re.escape(message)):
        main.load_document(path)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "cp1251"])
def test_text_documents_in_supported_encodings(tmp_path, encoding):
    path = tmp_path / "doc.txt"
    path.write_bytes(SAMPLE_DOC.encode(encoding) if encoding != "utf-16" else SAMPLE_DOC.encode("utf-16"))
    assert "Система должна" in main.load_document(path)


def test_pdf_with_owner_password_only_is_readable(tmp_path):
    path = _pdf_with_text(tmp_path / "owner.pdf", encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner",
                          permissions=pymupdf.PDF_PERM_ACCESSIBILITY)
    assert "Requirement 1" in main.load_document(path)


def test_cli_exits_with_code_1_before_any_api_call(tmp_path, monkeypatch, capsys):
    def no_api(_name):
        raise AssertionError("API не должен вызываться для повреждённого файла")

    monkeypatch.setattr(llm_providers, "create_provider", no_api)
    monkeypatch.setattr(main, "load_dotenv", lambda *a, **k: False)  # тест не зависит от локального .env
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"%PDF-broken")
    assert main.main(["--input", str(bad), "--output", str(tmp_path / "r.md")]) == 1
    assert main.MSG_PDF_DAMAGED in capsys.readouterr().out.replace("\n", "")


# ---------------------------------------------------------------------------
# Пайплайн на заглушке + отчёты
# ---------------------------------------------------------------------------


def test_pipeline_runs_offline_with_fintech_and_gherkin(pipeline):
    run, provider = pipeline
    assert provider.calls == 4  # нарезка + 2 батча (8 требований → 4 + 4) + кросс-аудит
    assert len(run.requirements) == 8
    rule = [i for i in run.set_issues if i.source == "rule"]
    assert rule and all(i.fintech_compliance and i.issue_type == SetIssueType.GAP for i in rule)
    needs = [d for r in run.requirements for d in r.defects
             if d.criterion == Criterion.VERIFIABILITY or d.severity in (Severity.CRITICAL, Severity.MAJOR)]
    assert needs and all("Given" in d.qa_scenario and "[тупик:" in d.qa_scenario for d in needs)


def test_fintech_issues_are_distributed_by_category(pipeline):
    run, _ = pipeline
    sections = {s.code: s for s in report_builder.distribute_set_issues(run)}
    assert any(i.fintech_compliance for i in sections["4.1"].issues)  # противоречие FinTech → 4.1
    assert all(i.issue_type == SetIssueType.GAP for i in sections["4.3"].issues)
    assert sum(i.source == "rule" for i in sections["4.3"].issues) == 4
    md = report_builder.build_report(run)
    block_41 = md.split("### 4.1.")[1].split("### 4.2.")[0]
    assert "Не выявлено" not in block_41 and "[FinTech Compliance]" in block_41
    assert "УПОМЯНУТО В ТЕКСТЕ" in md and "НЕ УПОМЯНУТО" in md


def test_related_requirements_use_arrows_only_for_pairwise_issues():
    from schemas import related_ids_text

    pair = AuditedSetIssue(issue_type=SetIssueType.CONTRADICTION, severity=Severity.CRITICAL, description="d",
                           risk="r", recommendation="x", related_req_ids=["REQ-003", "REQ-004"])
    gap = pair.model_copy(update={"issue_type": SetIssueType.GAP, "related_req_ids": ["REQ-001", "REQ-002"]})
    assert related_ids_text(pair) == "REQ-003 ↔ REQ-004"
    assert related_ids_text(gap) == "REQ-001, REQ-002"
    assert related_ids_text(gap.model_copy(update={"related_req_ids": []})) == "весь набор"


def test_pdf_report_has_cyrillic_sections_and_correct_quotes(pipeline, tmp_path):
    run, _ = pipeline
    try:
        report_builder.find_fonts()
    except report_builder.ReportFontError as exc:  # pragma: no cover — в CI шрифт ставится явно
        pytest.skip(str(exc))
    path = report_builder.build_pdf_report(run, tmp_path / "report.pdf")
    doc = pymupdf.open(path)
    texts = [re.sub(r"\s+", " ", p.get_text()) for p in doc]
    full = " ".join(texts)
    for title in SECTIONS:
        assert title in full, title
    assert all(f"Стр. {i + 1} из {doc.page_count}" in t for i, t in enumerate(texts))
    assert "Система должна" in full and "Спецификация REST API" in full
    assert "»»" not in full and "???" not in full and "�" not in full
    assert "„Спецификация REST API“" in full  # вложенные кавычки — «лапки»
    assert "УПОМЯНУТО В ТЕКСТЕ" in full and "[FinTech Compliance]" in full
    chart_page = next(i for i, t in enumerate(texts) if "Нарушения по критериям ISO/IEC/IEEE 29148" in t)
    assert chart_page <= 1
    fills = {tuple(round(c * 255) for c in d["fill"]) for d in doc[chart_page].get_drawings() if d.get("fill")}
    assert {(168, 36, 47), (229, 73, 6)} <= fills  # векторные полосы цветами критичности


def test_fix_output_starts_with_before_after_table(pipeline, tmp_path):
    run, _ = pipeline
    path = tmp_path / "fixed_requirements.md"
    stats = fix_exporter.write_fixed_draft(run, path)
    text = path.read_text(encoding="utf-8")
    table = text.split("## Сводка изменений: было → стало")[1].split("## 1. Требования")[0]
    assert "| ID | Исходная цитата | Исправленная формулировка по ISO 29148 |" in table
    failed = [r for r in run.requirements if r.verdict == Verdict.FAIL]
    assert len(re.findall(r"^\| REQ-\d{3} \|", table, re.M)) == len(failed) == stats.rewritten
    assert "REQ-003" not in table  # PASS-требования в таблицу изменений не попадают
    assert text.index("## Сводка изменений") < text.index("## 1. Требования")
    assert stats.markers > 0 and "быстро [ТРЕБУЕТСЯ УТОЧНЕНИЕ:" in text
