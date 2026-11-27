"""Регрессионные офлайн-тесты соответствия официальному ТЗ хакатона BCC-HUB
(https://github.com/BCC-HUB/ai-requirements-validator-task, README §1–7) и подтверждённых дефектов отчёта.

Сетевых вызовов нет: LLM подменяется детерминированной заглушкой из test_agent.FakeProvider.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from pathlib import Path

import pymupdf
import pytest

import fix_exporter
import linter
import llm_providers
import main
import report_builder
from analyzer import RequirementsAnalyzer
from llm_providers import LLMResponse, TokenUsage
from schemas import Criterion, SetIssueType, Verdict
from test_agent import SAMPLE_DOC, FakeProvider

ROOT = Path(__file__).resolve().parents[1]
MD_SECTIONS = ("## 1. Паспорт прогона", "## 2. Таблица нарезки требований", "## 3. Детальная проверка каждого требования",
               "## 4. Проверка всего набора требований", "## 5. Сводка и экономический эффект (ROI)",
               "## 6. Итог (Go / No-Go решение)")
PDF_SECTIONS = ("1. Паспорт прогона", "2. Таблица нарезки требований", "3. Детальная проверка каждого требования",
                "4. Кросс-аудит всего набора требований", "5. Сводка и расчёт ROI", "6. Итоговый вердикт")

# Фрагменты в стиле официального документа: curl с $BASE/$TOKEN, знак тенге, вложенные «…»
DOLLAR_DOC = """# Уведомление о расходах по карте

2.1. Клиент задаёт порог в поле «Порог, ₸» и сохраняет настройку.
2.2. Приложение вызывает curl -G "$BASE/alerts/saveLimit" -H "Authorization: Bearer $TOKEN" для сохранения порога.
2.3. Приложение читает настройки через документ «Уведомление о расходах по карте — REST API».
2.4. Стоимость обработки не превышает $0.01 за запрос, бюджет — $50 в месяц.
"""


def _code_free(markdown: str) -> str:
    """Markdown без блоков кода и инлайн-кода — там `$` экранировать не нужно."""
    no_fences = re.sub(r"```.*?```", "", markdown, flags=re.S)
    return re.sub(r"`[^`]*`", "", no_fences)


def _pdf_text(path: Path) -> tuple[list[str], str]:
    doc = pymupdf.open(path)
    texts = [re.sub(r"\s+", " ", p.get_text()) for p in doc]
    doc.close()
    return texts, " ".join(texts)


def _need_font():
    try:
        report_builder.find_fonts()
    except report_builder.ReportFontError as exc:  # pragma: no cover — в CI шрифт ставится явно
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def official_like_run():
    analyzer = RequirementsAnalyzer(FakeProvider(), main_model="gemini-2.5-flash")
    return asyncio.run(analyzer.run(document=SAMPLE_DOC.strip() + "\n" + DOLLAR_DOC.split("\n", 1)[1].replace("2.", "3."),
                                    document_name="requirements.md", agent_version="v1.0.0"))


@pytest.fixture()
def offline_cli(monkeypatch):
    """CLI без сети и без локального .env: провайдер — заглушка."""
    provider = FakeProvider()
    monkeypatch.setattr(llm_providers, "create_provider", lambda _name: provider)
    monkeypatch.setattr(main, "load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    return provider


# ---------------------------------------------------------------------------
# Подтверждённый дефект 1: FinTech-противоречия → 4.1 с бейджем
# ---------------------------------------------------------------------------


def test_defect1_fintech_contradiction_is_shown_in_section_4_1_markdown(official_like_run):
    md = report_builder.build_report(official_like_run)
    block = md.split("### 4.1.")[1].split("### 4.2.")[0]
    assert "Не выявлено" not in block
    assert "[FinTech Compliance]" in block and "Противоречие" in block


def test_defect1_fintech_contradiction_is_shown_in_section_4_1_pdf(official_like_run, tmp_path):
    _need_font()
    _, full = _pdf_text(report_builder.build_pdf_report(official_like_run, tmp_path / "r.pdf"))
    block = full.split("4.1. Противоречия между пунктами")[1].split("4.2. Дублирование")[0]
    assert "Не выявлено" not in block
    assert "FINTECH COMPLIANCE" in block and "[FinTech Compliance]" in block


# ---------------------------------------------------------------------------
# Подтверждённый дефект 2: кавычки «» и символ $
# ---------------------------------------------------------------------------


def test_defect2_nested_quotes_render_without_double_closing_guillemet(official_like_run, tmp_path):
    _need_font()
    _, full = _pdf_text(report_builder.build_pdf_report(official_like_run, tmp_path / "r.pdf"))
    assert "„Уведомление о расходах по карте — REST API“" in full
    assert "»»" not in full and ">>" not in full
    md = report_builder.build_report(official_like_run)
    assert "»»" not in md


MODEL_NESTED_QUOTES = ("Нужно разделить: «Приложение должно читать настройки через метод GET дочернего REST API "
                       "«Уведомление о расходах по карте — REST API»» и «Приложение должно сохранять настройки»")


def test_fix_nested_guillemets_is_typographically_correct_and_idempotent():
    fixed = linter.fix_nested_guillemets(MODEL_NESTED_QUOTES)
    assert "»»" not in fixed
    assert "«Приложение должно читать настройки через метод GET дочернего REST API „Уведомление о расходах по карте — " \
           "REST API“» и «Приложение должно сохранять настройки»" in fixed
    assert linter.fix_nested_guillemets(fixed) == fixed


def test_defect2_nested_quotes_written_by_the_model_are_fixed_in_pdf_md_and_draft(official_like_run, tmp_path):
    """Регрессия реального прогона по официальному документу: модель сама вложила «…«…»» в пояснение."""
    _need_font()
    run = official_like_run.model_copy(deep=True)
    item = next(r for r in run.requirements if r.defects)
    item.defects[0].explanation = MODEL_NESTED_QUOTES
    item.defects[0].recommendation = MODEL_NESTED_QUOTES
    item.improved_requirement = MODEL_NESTED_QUOTES
    _, pdf = _pdf_text(report_builder.build_pdf_report(run, tmp_path / "r.pdf"))
    md = report_builder.build_report(run)
    draft, _ = fix_exporter.build_fixed_draft(run)
    for text in (pdf, md, draft):
        assert "»»" not in text
        assert "„Уведомление о расходах по карте — REST API“" in text


def test_defect2_dollar_signs_are_escaped_in_markdown_outputs(official_like_run, tmp_path):
    md = report_builder.build_report(official_like_run)
    draft, _ = fix_exporter.build_fixed_draft(official_like_run)
    for text in (md, draft):
        assert not re.search(r"(?<!\\)\$", _code_free(text)), "неэкранированный $ вне кода"
    assert r"\$BASE" in md and r"\$TOKEN" in md and r"\$0.0" in md  # и цитаты, и суммы ROI


def test_defect2_escape_keeps_code_blocks_intact():
    src = "Сумма $5 и `$BASE` в коде\n```bash\ncurl $BASE\n```\nитог \\$3"
    out = linter.escape_md_dollars(src)
    assert out == "Сумма \\$5 и `$BASE` в коде\n```bash\ncurl $BASE\n```\nитог \\$3"


def test_defect2_pdf_shows_currency_literally(official_like_run, tmp_path):
    _need_font()
    _, full = _pdf_text(report_builder.build_pdf_report(official_like_run, tmp_path / "r.pdf"))
    assert "$BASE" in full and "$TOKEN" in full and "\\$" not in full
    assert "₸" in full or "тг" in full  # знак тенге — сам или безопасная замена, но не пропуск
    assert "Порог," in full


# ---------------------------------------------------------------------------
# Подтверждённый дефект 3: статусы FinTech-линтера
# ---------------------------------------------------------------------------


def test_defect3_fintech_status_labels(official_like_run, tmp_path):
    _need_font()
    md = report_builder.build_report(official_like_run)
    _, pdf = _pdf_text(report_builder.build_pdf_report(official_like_run, tmp_path / "r.pdf"))
    for text in (md, pdf):
        assert "УПОМЯНУТО В ТЕКСТЕ" in text and "НЕ УПОМЯНУТО" in text
        assert not re.search(r"(?<!НЕ )\bНАЙДЕНО\b|НЕ НАЙДЕНО", text)


# ---------------------------------------------------------------------------
# ТЗ §3, §6: нарезка, разделы отчёта, сводка, итог
# ---------------------------------------------------------------------------


def test_spec6_report_has_all_six_mandatory_sections_md_and_pdf(official_like_run, tmp_path):
    _need_font()
    md = report_builder.build_report(official_like_run)
    assert all(s in md for s in MD_SECTIONS)
    _, pdf = _pdf_text(report_builder.build_pdf_report(official_like_run, tmp_path / "r.pdf"))
    assert all(s in pdf for s in PDF_SECTIONS)


def test_spec6_passport_has_document_date_model_and_version(official_like_run):
    passport = report_builder.build_report(official_like_run).split("## 2.")[0]
    for value in ("requirements.md", official_like_run.started_at[:10], "gemini-2.5-flash", "v1.0.0",
                  "Версия агента (коммит / тег)"):
        assert value in passport


def test_spec6_slicing_assigns_own_ids_and_keeps_quote_when_document_has_no_numbers():
    class NoIdsProvider(FakeProvider):
        async def generate_json(self, *, model, system, turns, schema, max_tokens):
            if schema.__name__ == "ExtractionResult":
                data = {"requirements": [{"doc_id": "", "summary": "Порог", "quote": "Клиент задаёт порог расходов"}]}
                return LLMResponse(json.dumps(data, ensure_ascii=False), "stop", TokenUsage())
            return await super().generate_json(model=model, system=system, turns=turns, schema=schema,
                                               max_tokens=max_tokens)

    run = asyncio.run(RequirementsAnalyzer(NoIdsProvider(), main_model="m").run(
        document="Клиент задаёт порог расходов в приложении банка.", document_name="d.md", agent_version="v"))
    req = run.requirements[0].requirement
    assert (req.req_id, req.doc_id, req.quote) == ("REQ-001", "б/н", "Клиент задаёт порог расходов")
    table = report_builder.build_report(run).split("## 2.")[1].split("## 3.")[0]
    assert "| `REQ-001` | б/н |" in table


def test_spec6_summary_lists_unverifiable_contradictory_incomplete(official_like_run):
    cats = report_builder.key_defect_categories(official_like_run)
    titles = [c.title for c in cats]
    assert any("Непроверяемые" in t for t in titles) and any("Противоречивые" in t for t in titles)
    assert any("Неполные" in t for t in titles)
    unver = sum(1 for r in official_like_run.requirements for d in r.defects if d.criterion == Criterion.VERIFIABILITY)
    contr = sum(1 for i in official_like_run.set_issues if i.issue_type == SetIssueType.CONTRADICTION)
    assert cats[0].count == unver and cats[1].count == contr
    assert "REQ-003 ↔ REQ-004" in cats[1].where  # ссылка на конкретные места
    md = report_builder.build_report(official_like_run)
    assert "5.1. Критичные дефекты: непроверяемые, противоречивые, неполные формулировки" in md


def test_spec6_every_defect_references_a_concrete_place(official_like_run):
    for item in official_like_run.requirements:
        for d in item.defects:
            assert d.quote.strip() and item.requirement.quote.strip()
    for issue in official_like_run.set_issues:
        if issue.issue_type == SetIssueType.CONTRADICTION:
            assert len(issue.related_req_ids) >= 2


def test_spec6_verdict_answers_go_nogo_and_top_fixes(official_like_run):
    md = report_builder.build_report(official_like_run)
    verdict = md.split("## 6.")[1]
    assert "NO-GO" in verdict and "Что исправить в первую очередь" in verdict
    assert re.search(r"^1\. \*\*", verdict, re.M)


# ---------------------------------------------------------------------------
# ТЗ §7: запуск одной командой, ошибки входа, версия, гигиена репозитория
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".pdf", ".md"])
def test_spec7_single_command_cli_writes_report(offline_cli, tmp_path, suffix):
    if suffix == ".pdf":
        _need_font()
    doc = tmp_path / "requirements.md"
    doc.write_text(SAMPLE_DOC, encoding="utf-8")
    out = tmp_path / f"report{suffix}"
    assert main.main(["--input", str(doc), "--output", str(out)]) == 0
    assert out.is_file() and out.stat().st_size > 0
    if suffix == ".pdf":
        _, text = _pdf_text(out)
        assert all(s in text for s in PDF_SECTIONS)
    else:
        assert all(s in out.read_text(encoding="utf-8") for s in MD_SECTIONS)
    assert offline_cli.calls == 4  # нарезка + 2 батча + кросс-аудит


@pytest.mark.parametrize("content", [b"", b"   \n\t  ", b"\x00\x01binary\x00"])
def test_spec7_cli_rejects_empty_or_binary_input_without_api(offline_cli, tmp_path, capsys, content):
    doc = tmp_path / "requirements.md"
    doc.write_bytes(content)
    assert main.main(["--input", str(doc), "--output", str(tmp_path / "r.pdf")]) == 1
    assert offline_cli.calls == 0
    assert "Traceback" not in capsys.readouterr().out


def test_spec7_cli_rejects_corrupted_pdf_without_api(offline_cli, tmp_path, capsys):
    doc = tmp_path / "requirements.pdf"
    doc.write_bytes(b"%PDF-1.7 broken \x00\xff")
    assert main.main(["--input", str(doc), "--output", str(tmp_path / "r.pdf")]) == 1
    assert offline_cli.calls == 0
    assert main.MSG_PDF_DAMAGED in capsys.readouterr().out.replace("\n", "")


def test_spec6_agent_version_prefers_git_tag_then_env(monkeypatch):
    def fake_git(*_a, **_k):
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="v1.2.0-3-gabc1234\n", stderr="")

    monkeypatch.setattr(main.subprocess, "run", fake_git)
    assert main.agent_version() == "v1.2.0-3-gabc1234"

    def no_git(*_a, **_k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(main.subprocess, "run", no_git)
    monkeypatch.setenv("AGENT_VERSION", "v9.9.9")
    assert main.agent_version() == "v9.9.9"
    monkeypatch.delenv("AGENT_VERSION")
    assert main.agent_version() == main.DEFAULT_AGENT_VERSION


def test_spec2_paths_outside_repository_are_detected():
    assert main._inside_repo(ROOT / "report.pdf")
    assert not main._inside_repo(ROOT.parent / "report.pdf")


def test_spec7_env_example_has_no_secrets_and_gitignore_protects_outputs():
    env = (ROOT / ".env.example").read_text(encoding="utf-8")
    values = dict(line.split("=", 1) for line in env.splitlines() if "=" in line and not line.lstrip().startswith("#"))
    assert "GEMINI_API_KEY" in values and "DEEPSEEK_API_KEY" in values
    assert not values["GEMINI_API_KEY"].strip().startswith("AIza")  # пример без настоящего ключа
    assert values["DEEPSEEK_API_KEY"].strip() == ""
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for pattern in (".env", "*.pdf", "report*.md", "/requirements.md", "fixed_requirements*.md"):
        assert pattern in ignore, pattern


def test_spec2_no_sample_docs_or_reports_inside_repository():
    leftovers = [p for p in ROOT.rglob("*") if p.is_file() and ".venv" not in p.parts and ".git" not in p.parts
                 and (p.suffix == ".pdf" or p.name in ("requirements.md", "fixed_requirements.md")
                      or re.fullmatch(r"report.*\.(md|json)", p.name))]
    assert not leftovers, leftovers


def test_spec7_readme_documents_key_config_command_and_report_location():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for needle in ("aistudio.google.com", "GEMINI_API_KEY", ".env", "--input", "--output", "Куда ляжет отчёт"):
        assert needle in readme, needle


def test_spec4_default_model_is_consistent_in_code_env_example_and_readme():
    """ТЗ §4: модель указана в инструкции. gemini-2.5-flash больше не выдаётся новым пользователям —
    дефолт в коде, .env.example и README должен быть одним и тем же актуальным именем."""
    default = llm_providers.DEFAULT_MODELS["gemini"]
    assert default != "gemini-2.5-flash"
    assert f"GEMINI_MODEL={default}" in (ROOT / ".env.example").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"GEMINI_MODEL={default}" in readme and f"| `GEMINI_MODEL` | `{default}` |" in readme


def test_spec4_requirements_file_lists_llm_sdks():
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for pkg in ("google-genai", "openai", "pymupdf", "fpdf2", "pydantic"):
        assert pkg in reqs


@pytest.mark.parametrize("code, status, expected", [
    (503, "UNAVAILABLE", llm_providers.LLMOverloadedError),
    (504, "DEADLINE_EXCEEDED", llm_providers.LLMOverloadedError),
    (429, "RESOURCE_EXHAUSTED", llm_providers.LLMRateLimitError),
])
def test_spec4_gemini_overload_and_quota_are_reported_distinctly(monkeypatch, code, status, expected):
    from google.genai import errors

    from schemas import ExtractionResult

    attempts = []

    async def failing(**_kw):
        attempts.append(1)
        cls = errors.ServerError if code >= 500 else errors.ClientError
        raise cls(code, {"error": {"code": code, "status": status, "message": "high demand"}})

    async def no_sleep(*_a, **_k):
        return None

    monkeypatch.setattr(llm_providers.asyncio, "sleep", no_sleep)
    provider = llm_providers.GeminiProvider("AIza-offline", max_attempts=3)
    monkeypatch.setattr(provider._client.aio.models, "generate_content", failing)
    with pytest.raises(expected) as info:
        asyncio.run(provider.generate_json(model="gemini-x", system="s", turns=[("user", "u")],
                                           schema=ExtractionResult, max_tokens=10))
    assert len(attempts) == 3
    assert (type(info.value) is llm_providers.LLMOverloadedError) == (code in (503, 504))


def test_spec4_gemini_transport_timeout_is_retried_then_reported(monkeypatch):
    from schemas import ExtractionResult

    class ReadTimeout(Exception):
        pass

    attempts = []

    async def hanging(**_kw):
        attempts.append(1)
        raise ReadTimeout("read timed out")

    async def no_sleep(*_a, **_k):
        return None

    monkeypatch.setattr(llm_providers.asyncio, "sleep", no_sleep)
    provider = llm_providers.GeminiProvider("AIza-offline", max_attempts=2, timeout_s=1)
    monkeypatch.setattr(provider._client.aio.models, "generate_content", hanging)
    with pytest.raises(llm_providers.LLMConnectionError, match="таймаут запроса"):
        asyncio.run(provider.generate_json(model="gemini-x", system="s", turns=[("user", "u")],
                                           schema=ExtractionResult, max_tokens=10))
    assert len(attempts) == 2


def test_fix_output_table_is_failed_only(official_like_run):
    draft, stats = fix_exporter.build_fixed_draft(official_like_run)
    table = draft.split("## 1. Требования")[0]
    failed = [r for r in official_like_run.requirements if r.verdict == Verdict.FAIL]
    assert len(re.findall(r"^\| REQ-\d{3} \|", table, re.M)) == len(failed) == stats.rewritten
