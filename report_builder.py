"""Генератор итогового отчёта (строго на русском языке, 6 обязательных разделов).

Основной формат — PDF (fpdf2 + системный TTF-шрифт с кириллицей, без внешних бинарников):
A4, колонтитулы «Стр. X из Y», бейдж вердикта, крупный SRS Quality Score, таблицы с переносом
строк и повтором шапки на каждой странице, цветовая кодировка критичности, блоки цитат.
Markdown сохранён для совместимости (`--output report.md`).
"""

from __future__ import annotations

import logging
import math
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterator, Sequence

from fpdf import FPDF, FontFace
from fpdf.enums import MethodReturnValue, TableCellFillMode, XPos, YPos

from linter import (
    CATEGORY_RU,
    STATUS_NOTE,
    control_status_label,
    escape_md_dollars,
    fix_nested_guillemets,
    guillemets,
)
from roi_calculator import (
    MANUAL_MINUTES_PER_REQUIREMENT,
    REWORK_HOURS,
    RoiReport,
    billed_cost,
    calculate_roi,
    is_free,
    list_price,
)
from schemas import (
    CRITERIA_INFO,
    SET_ISSUE_INFO,
    SEVERITY_LABEL_RU,
    SEVERITY_ORDER,
    AuditedDefect,
    AuditedRequirement,
    AuditedSetIssue,
    AuditRun,
    Criterion,
    SetIssueType,
    Severity,
    Verdict,
    related_ids_text,
)

UNVERIFIED = " ⚠"


def cell(text: str, limit: int | None = None) -> str:
    """Безопасная ячейка Markdown-таблицы."""
    value = " ".join(str(text).split()).replace("|", "\\|")
    if limit and len(value) > limit:
        value = value[: limit - 1].rstrip() + "…"
    return value or "—"


def quote_block(text: str) -> str:
    return "\n".join("> " + line if line.strip() else ">" for line in text.strip().splitlines())


def fmt_hours(h: float) -> str:
    return f"{h:.1f} ч" if h >= 1 else f"{h * 60:.0f} мин"


def fmt_usd(v: float) -> str:
    if v == 0:
        return "$0.00"
    return f"${v:,.4f}" if v < 1 else f"${v:,.2f}"


def api_cost_text(roi: RoiReport) -> str:
    """Фактическая стоимость + пометка о бесплатном тарифе Google AI Studio."""
    if roi.free_tier and roi.api_cost_usd == 0:
        return f"**$0.00** — бесплатный тариф Google AI Studio (по платному тарифу: {fmt_usd(roi.list_price_usd)})"
    if roi.free_tier:
        return f"**{fmt_usd(roi.api_cost_usd)}** (часть вызовов — бесплатный тариф Google AI Studio)"
    return f"**{fmt_usd(roi.api_cost_usd)}**"


def stage_model_rows(run: AuditRun) -> list[tuple[str, str]]:
    """Строки паспорта о моделях этапов 2–3. Если этап 3 выполнила другая модель (гибрид / фолбэк) — две строки."""
    cross = (run.cross_model or "").strip()
    if not cross or cross.split(" ")[0] == run.main_model:
        return [("Модель аудита (этапы 2–3)", run.main_model)]
    return [("Модель аудита (этап 2)", run.main_model), ("Модель кросс-аудита (этап 3)", cross)]


def criterion_label(c: Criterion) -> str:
    code, name, _ = CRITERIA_INFO[c]
    return f"{code} {name}"


@dataclass
class KeyCategory:
    title: str
    count: int | str
    where: str  # перечень мест в документе (REQ-ID / пары противоречий)


def key_defect_categories(run: AuditRun) -> list[KeyCategory]:
    """Критичные дефекты в терминах ТЗ хакатона (п. 6): непроверяемые, противоречивые, неполные формулировки —
    независимо от уровня critical/major/minor, каждая категория со ссылками на конкретные места."""

    def reqs_with(criterion: Criterion) -> tuple[int, list[str]]:
        n, ids = 0, []
        for item in run.requirements:
            hits = [d for d in item.defects if d.criterion == criterion]
            if hits:
                n += len(hits)
                ids.append(item.requirement.req_id)
        return n, ids

    n_unver, unver_ids = reqs_with(Criterion.VERIFIABILITY)
    n_incomplete, incomplete_ids = reqs_with(Criterion.COMPLETENESS)
    contradictions = [i for i in run.set_issues if i.issue_type == SetIssueType.CONTRADICTION]
    gaps = [i for i in run.set_issues if i.issue_type == SetIssueType.GAP]
    incomplete_where = ", ".join(incomplete_ids) or "—"
    if gaps:
        incomplete_where += f"; пробелы набора (4.3): {len(gaps)}"
    cats = [
        KeyCategory("Непроверяемые формулировки (C2 Проверяемость)", n_unver, ", ".join(unver_ids) or "—"),
        KeyCategory("Противоречивые требования (4.1)", len(contradictions),
                    "; ".join(related_ids_text(i) for i in contradictions) or "—"),
        KeyCategory("Неполные формулировки (C4 Полнота) и пробелы набора (4.3)", n_incomplete + len(gaps),
                    incomplete_where),
    ]
    if getattr(run, "set_audit_error", None) and not contradictions:
        cats[1].count = "\u041d/\u0414"
        cats[1].where = "\u041d/\u0414 (\u043e\u0448\u0438\u0431\u043a\u0430 \u044d\u0442\u0430\u043f\u0430 3)"
    return cats


def criterion_counts(run: AuditRun) -> dict[Criterion, dict[Severity, int]]:
    """Число дефектов формулировок по каждому из 6 критериев и уровням критичности."""
    counts = {c: {s: 0 for s in Severity} for c in Criterion}
    for item in run.requirements:
        for d in item.defects:
            counts[d.criterion][d.severity] += 1
    return counts


# ---------------------------------------------------------------------------
# Решение Go / No-Go
# ---------------------------------------------------------------------------


@dataclass
class Decision:
    verdict: str  # для Markdown (с эмодзи)
    headline: str
    reasons: list[str]
    code: str = "GO"  # "GO" | "GO_CONDITIONAL" | "NO_GO"

    @property
    def label(self) -> str:
        return {"GO": "GO", "GO_CONDITIONAL": "GO С УСЛОВИЯМИ", "NO_GO": "NO-GO"}[self.code]


def make_decision(run: AuditRun, roi: RoiReport) -> Decision:
    d = roi.defects
    crit, major = d.by_severity[Severity.CRITICAL], d.by_severity[Severity.MAJOR]
    reasons: list[str] = []
    if crit:
        reasons.append(f"обнаружено {crit} critical-дефектов (блокеров)")
    if roi.quality_score < 50:
        reasons.append(f"индекс зрелости {roi.quality_score:.0f}% ниже порога 50%")
    if reasons:
        code = "NO_GO"
        verdict = "🛑 NO-GO"
        headline = "Документ НЕЛЬЗЯ передавать в разработку и тестирование до устранения блокеров."
    elif major or roi.quality_score < 80:
        code = "GO_CONDITIONAL"
        verdict = "⚠️ GO с условиями"
        headline = (
            "Документ можно передавать в разработку при условии исправления major-дефектов "
            "до начала проектирования тест-кейсов."
        )
        if major:
            reasons.append(f"остаются {major} major-дефектов")
        if roi.quality_score < 80:
            reasons.append(f"индекс зрелости {roi.quality_score:.0f}% ниже целевых 80%")
    else:
        code = "GO"
        verdict = "✅ GO"
        headline = "Документ готов к передаче в разработку и тестирование."
        reasons.append("блокеры и major-дефекты отсутствуют")
    if d.unchecked or run.set_audit_error:
        reasons.append("аудит выполнен не полностью (см. примечания) — вердикт предварительный")
    return Decision(verdict, headline, reasons, code)


@dataclass
class FixItem:
    severity: Severity
    is_set: bool
    order: int
    title: str
    action: str


def priority_fixes(run: AuditRun, limit: int = 5) -> list[FixItem]:
    items: list[FixItem] = []
    for idx, issue in enumerate(run.set_issues):
        name, _ = SET_ISSUE_INFO[issue.issue_type]
        where = related_ids_text(issue)
        items.append(FixItem(issue.severity, True, idx, f"{name} ({where}): {issue.description}", issue.recommendation))
    for idx, item in enumerate(run.requirements):
        for d in item.defects:
            req = item.requirement
            items.append(FixItem(
                d.severity, False, idx,
                f"{req.req_id} (п. {req.doc_id}) — {criterion_label(d.criterion)}: {d.explanation}",
                d.recommendation,
            ))
    items.sort(key=lambda f: (SEVERITY_ORDER[f.severity], 0 if f.is_set else 1, f.order))
    return items[:limit]


# ---------------------------------------------------------------------------
# Разделы
# ---------------------------------------------------------------------------


def section_passport(run: AuditRun, roi: RoiReport, decision: Decision) -> list[str]:
    d = roi.defects
    out = [
        "## 1. Паспорт прогона",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        f"| Документ | {cell(run.document_name)} |",
        f"| Дата и время прогона | {cell(run.started_at)} |",
        f"| LLM-провайдер | {cell(run.provider_label or run.provider)} (параллельных запросов: {run.concurrency}) |",
        f"| Модель нарезки (этап 1) | `{run.fast_model}` |",
        *[f"| {label} | `{model}` |" for label, model in stage_model_rows(run)],
        f"| Версия агента (коммит / тег) | `{run.agent_version}` |",
        f"| Время выполнения | **{run.elapsed_seconds:.1f} с** |",
        f"| Объём документа | {run.document_chars:,} символов |",
        f"| Расход токенов | вход {roi.tokens_input + roi.tokens_cache_read:,} "
        f"(из кэша {roi.tokens_cache_read:,} · {roi.cache_hit_pct:.0f}%) · выход {roi.tokens_output:,} |",
        f"| Стоимость API | {api_cost_text(roi)} |",
        f"| **Индекс зрелости спецификации (SRS Quality Score)** | **{roi.quality_score:.0f}%** |",
        f"| Требований / нарушений | {roi.requirements} / {d.total} "
        f"(Critical {d.by_severity[Severity.CRITICAL]} · Major {d.by_severity[Severity.MAJOR]} · "
        f"Minor {d.by_severity[Severity.MINOR]}) |",
        f"| FinTech-профиль | {cell(fintech_summary(run))} |",
        f"| Вердикт | **{decision.verdict}** |",
        "",
        "**Краткая сводка ROI:** ручной аудит по ISO/IEC/IEEE 29148 занял бы "
        f"≈ **{fmt_hours(roi.manual_hours)}** работы аналитика; агент выполнил его за "
        f"**{run.elapsed_seconds:.0f} с** за {fmt_usd(roi.api_cost_usd)}"
        f"{' (бесплатный тариф)' if roi.free_tier and roi.api_cost_usd == 0 else ''} "
        f"(экономия времени ревью **{roi.review_time_saved_pct:.1f}%**). "
        f"Раннее выявление дефектов предотвращает ≈ **{roi.rework_hours_prevented:.0f} ч** переделок команды; "
        f"итого сэкономлено ≈ **{roi.team_hours_saved:.1f} чел.-ч**.",
        "",
    ]
    if run.stage_seconds:
        timings = " · ".join(f"{k}: {v:.1f} с" for k, v in run.stage_seconds.items())
        out += [f"<sub>Тайминги: линтер {run.lint_ms:.1f} мс · {timings} (этапы 2 и 3 выполнялись параллельно).</sub>", ""]
    if run.usage:
        out += ["<details><summary>Расход токенов по моделям</summary>", "",
                "| Модель | Вызовов | Вход (cache miss) | Вход (cache hit) | Выход | По платному тарифу | К оплате |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for u in run.usage:
            billed = fmt_usd(billed_cost(u)) + (" (free tier)" if is_free(u) else "")
            out.append(f"| `{u.model}` | {u.calls} | {u.input_tokens:,} | {u.cache_read_input_tokens:,} | "
                       f"{u.output_tokens:,} | {fmt_usd(list_price(u))} | {billed} |")
        out += ["", f"Экономия за счёт кэша префикса: {fmt_usd(roi.cache_savings_usd)} (по платному тарифу).",
                "", "</details>", ""]
    if run.notes:
        out += ["**Примечания прогона:**", ""] + [f"- {n}" for n in run.notes] + [""]
    return out


def section_table(run: AuditRun) -> list[str]:
    out = [
        "## 2. Таблица нарезки требований",
        "",
        "| ID в отчёте | ID в документе | Краткая формулировка | Точная цитата |",
        "|---|---|---|---|",
    ]
    for item in run.requirements:
        r = item.requirement
        flag = UNVERIFIED if not r.quote_verified else ""
        out.append(f"| `{r.req_id}` | {cell(r.doc_id)} | {cell(r.summary)} | {cell(guillemets(r.quote))}{flag} |")
    if any(not i.requirement.quote_verified for i in run.requirements):
        out += ["", f"<sub>{UNVERIFIED.strip()} — цитата не найдена в тексте дословно (проверьте вручную).</sub>"]
    out.append("")
    return out


def _severity_counts(item: AuditedRequirement) -> str:
    parts = []
    for s in Severity:
        n = sum(1 for d in item.defects if d.severity == s)
        if n:
            parts.append(f"{n} {s.value}")
    return ", ".join(parts)


def section_details(run: AuditRun) -> list[str]:
    crits = list(Criterion)
    out = [
        "## 3. Детальная проверка каждого требования",
        "",
        "Критерии: " + " · ".join(f"**{CRITERIA_INFO[c][0]}** {CRITERIA_INFO[c][1]}" for c in crits) + ".",
        "",
        "### 3.1. Матрица соответствия критериям ISO/IEC/IEEE 29148",
        "",
        "| Требование | " + " | ".join(CRITERIA_INFO[c][0] for c in crits) + " | Итог |",
        "|---|" + "|".join(":-:" for _ in crits) + "|:-:|",
    ]
    for item in run.requirements:
        if item.verdict is None:
            out.append(f"| `{item.requirement.req_id}` | " + " | ".join("—" for _ in crits) + " | не проверено |")
            continue
        marks = []
        for c in crits:
            sev = [d.severity for d in item.defects if d.criterion == c]
            if not sev:
                marks.append("✅")
            else:
                worst = min(sev, key=lambda s: SEVERITY_ORDER[s])
                marks.append({Severity.CRITICAL: "🔴", Severity.MAJOR: "🟠", Severity.MINOR: "🟡"}[worst])
        verdict = "`PASS`" if item.verdict == Verdict.PASS else "**FAIL**"
        out.append(f"| `{item.requirement.req_id}` | " + " | ".join(marks) + f" | {verdict} |")
    out += ["", "### 3.2. Разбор дефектов", ""]

    passed: list[str] = []
    for item in run.requirements:
        r = item.requirement
        if item.verdict is None:
            out += [f"#### {r.req_id} · п. {r.doc_id} · ⚠ не проверено", "", f"Причина: {item.error}", ""]
            continue
        if item.verdict == Verdict.PASS:
            passed.append(f"`{r.req_id}` (п. {r.doc_id})")
            continue
        out += [f"#### {r.req_id} · п. {r.doc_id} · FAIL ({_severity_counts(item)})", "", quote_block(guillemets(r.quote)), ""]
        defects = sorted(item.defects, key=lambda d: SEVERITY_ORDER[d.severity])
        for n, d in enumerate(defects, 1):
            _, _, refs = CRITERIA_INFO[d.criterion]
            flag = UNVERIFIED if not d.quote_verified else ""
            out += [
                f"**{n}. {SEVERITY_LABEL_RU[d.severity]} · {criterion_label(d.criterion)}** — _{refs}_",
                f"- **Цитата:** {guillemets(d.quote)}{flag}",
                f"- **Риск:** {d.explanation.strip()}",
                f"- **Исправление:** {d.recommendation.strip()}",
                "",
            ]
            if d.qa_scenario.strip():
                out += ["  _QA-сценарий (Gherkin): где автотест упирается в тупик_", "",
                        "  ```gherkin", *[f"  {line.strip()}" for line in d.qa_scenario.strip().splitlines() if line.strip()],
                        "  ```", ""]
        if item.improved_requirement:
            out += ["**Итоговая исправленная формулировка:**", "", quote_block(item.improved_requirement), ""]
    if passed:
        out += ["#### Требования без дефектов", "", " · ".join(f"{p} — `PASS`" for p in passed), ""]
    return out


SET_SECTIONS: list[tuple[str, list[SetIssueType]]] = [
    ("4.1. Противоречия между пунктами", [SetIssueType.CONTRADICTION]),
    ("4.2. Дублирование", [SetIssueType.DUPLICATE]),
    ("4.3. Критические пробелы в сценариях", [SetIssueType.GAP]),
    ("4.4. Архитектурные перекосы и навязанные проектные решения", [SetIssueType.IMPOSED_DESIGN]),
    ("4.5. Терминология и выполнимость набора", [SetIssueType.TERMINOLOGY, SetIssueType.INFEASIBLE_SET]),
]


FINTECH_TAG = "[FinTech Compliance]"


def fintech_title(issue_description: str) -> str:
    """Описание без дублирующего префикса-тега (тег выводится отдельно)."""
    return issue_description.replace(FINTECH_TAG, "").strip()


def _md_issue(n: int, issue) -> list[str]:
    name, refs = SET_ISSUE_INFO[issue.issue_type]
    pair = related_ids_text(issue, "`")
    tag = f"`{FINTECH_TAG}` " if issue.fintech_compliance else ""
    source = " · _детерминированная проверка_" if getattr(issue, "source", "llm") == "rule" else ""
    out = [f"**{n}. {SEVERITY_LABEL_RU[issue.severity]} · {tag}{name}: {pair}** — _{refs}_{source}",
           f"- **Суть:** {fintech_title(issue.description)}"]
    if issue.quotes:
        flag = UNVERIFIED if not issue.quotes_verified else ""
        out.append("- **Цитаты:** " + "; ".join(guillemets(q) for q in issue.quotes) + flag)
    out += [f"- **Риск:** {issue.risk.strip()}", f"- **Рекомендация:** {issue.recommendation.strip()}", ""]
    return out


def fintech_summary(run: AuditRun) -> str:
    fp = run.fintech
    if fp is None or not fp.triggers:
        return "банковские триггеры не найдены"
    required = [c for c in fp.controls if c.required]
    kind = "транзакционный документ" if fp.is_fintech else "без финансовых операций"
    return (f"{kind}; контролей упомянуто в тексте {sum(c.found for c in required)} из {len(required)}, "
            f"не упомянуто: {len(fp.gaps)}")


def control_basis(c) -> str:
    if c.found and c.evidence:
        return f"упоминание: {guillemets(c.evidence)}"
    return f"обязателен: в документе есть {c.reason}" if c.required else "триггеры для контроля не найдены"


@dataclass
class SetSection:
    code: str  # «4.1»
    title: str
    issues: list[AuditedSetIssue]


def distribute_set_issues(run: AuditRun) -> list[SetSection]:
    """Все системные дефекты (включая FinTech) — по смысловым подразделам 4.1–4.5.

    FinTech-дефекты не вырезаются в отдельный список: противоречие с пометкой [FinTech Compliance]
    попадает в 4.1, пробел — в 4.3, навязанное решение — в 4.4. Раздел 4.6 ссылается на них.
    """
    sections = []
    for title, types in SET_SECTIONS:
        issues = sorted((i for i in run.set_issues if i.issue_type in types),
                        key=lambda i: (SEVERITY_ORDER[i.severity], not i.fintech_compliance))
        sections.append(SetSection(title.split(" ")[0].rstrip("."), title, issues))
    return sections


def fintech_references(sections: list[SetSection]) -> list[tuple[str, int, AuditedSetIssue]]:
    """(подраздел, номер в нём, дефект) для всех FinTech-дефектов — для перекрёстных ссылок в 4.6."""
    return [(s.code, n, issue) for s in sections for n, issue in enumerate(s.issues, 1) if issue.fintech_compliance]


def section_set(run: AuditRun) -> list[str]:
    out = ["## 4. Проверка всего набора требований", ""]
    if run.set_audit_error:
        out += [f"⚠ Кросс-аудит модели не выполнен: {run.set_audit_error}", ""]
    if run.set_overall_comment:
        out += [f"_{run.set_overall_comment}_", ""]
    sections = distribute_set_issues(run)
    for sec in sections:
        out += [f"### {sec.title}", ""]
        if not sec.issues:
            out += ["Не выявлено." if not run.set_audit_error else "Нет данных (кросс-аудит модели не выполнен).", ""]
            continue
        for n, issue in enumerate(sec.issues, 1):
            out += _md_issue(n, issue)

    out += ["### 4.6. FinTech & Banking Compliance", ""]
    fp = run.fintech
    if fp is None or not fp.triggers:
        out += ["Финансовые и банковские триггеры в документе не найдены — профиль не применялся.", ""]
        return out
    out += [f"Транзакционный документ: **{'да' if fp.is_fintech else 'нет'}** · триггеры: "
            + "; ".join(f"{t.label} ({t.count})" for t in fp.triggers) + ".", "",
            "| Контроль | Статус | Основание |", "|---|---|---|"]
    for c in fp.controls:
        out.append(f"| {cell(c.title)} | **{control_status_label(c)}** | {cell(control_basis(c), 140)} |")
    out += ["", f"_{STATUS_NOTE}_", ""]
    refs = fintech_references(sections)
    if not refs:
        out += ["Дефекты FinTech-комплаенса не выявлены.", ""]
    else:
        out += ["**Дефекты с пометкой `[FinTech Compliance]` (размещены по смысловым подразделам выше):**", ""]
        for code, n, issue in refs:
            out.append(f"- {code}, № {n} · {SEVERITY_LABEL_RU[issue.severity]} · "
                       f"{SET_ISSUE_INFO[issue.issue_type][0]}: {cell(fintech_title(issue.description), 160)}")
        out.append("")
    return out


def section_summary(run: AuditRun, roi: RoiReport) -> list[str]:
    d = roi.defects
    out = [
        "## 5. Сводка и экономический эффект (ROI)",
        "",
        f"Всего требований: **{roi.requirements}** · без дефектов (`PASS`): **{d.passed}** · "
        f"с дефектами (FAIL): **{d.failed}**" + (f" · не проверено: **{d.unchecked}**" if d.unchecked else "") + ".",
        "",
        "| Уровень | В формулировках | В наборе | Всего |",
        "|---|---:|---:|---:|",
    ]
    for s in Severity:
        out.append(f"| {SEVERITY_LABEL_RU[s]} | {d.req_level[s]} | {d.set_level[s]} | **{d.by_severity[s]}** |")
    out.append(f"| **Итого** | {sum(d.req_level.values())} | {sum(d.set_level.values())} | **{d.total}** |")
    out += ["", "**Нарушения по критериям ISO/IEC/IEEE 29148:**", "",
            "| Критерий | Critical | Major | Minor | Всего |", "|---|---:|---:|---:|---:|"]
    for crit, counts in criterion_counts(run).items():
        out.append(f"| {criterion_label(crit)} | {counts[Severity.CRITICAL]} | {counts[Severity.MAJOR]} | "
                   f"{counts[Severity.MINOR]} | **{sum(counts.values())}** |")

    out += ["", "### 5.1. Критичные дефекты: непроверяемые, противоречивые, неполные формулировки", "",
            "| Категория | Нарушений | Где в документе |", "|---|---:|---|"]
    for cat in key_defect_categories(run):
        out.append(f"| {cell(cat.title)} | **{cat.count}** | {cell(cat.where)} |")
    out += ["", "### 5.2. Дефекты-блокеры (уровень critical)", ""]
    blockers: list[str] = []
    for item in run.requirements:
        for x in item.defects:
            if x.severity == Severity.CRITICAL:
                blockers.append(f"- `{item.requirement.req_id}` (п. {item.requirement.doc_id}) · "
                                f"{criterion_label(x.criterion)}: {x.explanation.strip()}")
    for issue in run.set_issues:
        if issue.severity == Severity.CRITICAL:
            name, _ = SET_ISSUE_INFO[issue.issue_type]
            where = related_ids_text(issue, "`")
            blockers.append(f"- {name} ({where}): {issue.description.strip()}")
    out += (blockers or ["Блокеров не обнаружено."]) + [""]

    speed = f"в {roi.speedup:,.0f} раз быстрее" if roi.speedup else "—"
    if roi.roi_multiple:
        roi_mult = f"×{roi.roi_multiple:,.0f}"
    elif roi.free_tier and roi.api_cost_usd == 0:
        roi_mult = "∞ (затраты на API $0.00 — бесплатный тариф Google AI Studio)"
    else:
        roi_mult = "—"
    if roi.free_tier and roi.api_cost_usd == 0:
        agent_cost = f"**$0.00** (бесплатный тариф Google AI Studio; по платному тарифу — {fmt_usd(roi.list_price_usd)})"
    else:
        agent_cost = f"**{fmt_usd(roi.api_cost_usd)}** (токены API)"
    out += [
        "### 5.3. Ручной аудит vs ИИ-агент",
        "",
        "| Показатель | Ручной аудит (системный аналитик) | ИИ-агент |",
        "|---|---|---|",
        f"| Время статического аудита | {fmt_hours(roi.manual_hours)} "
        f"({MANUAL_MINUTES_PER_REQUIREMENT:.0f} мин × {roi.requirements} треб.) | "
        f"**{roi.agent_seconds:.1f} с** ({speed}) |",
        f"| Стоимость аудита | {fmt_usd(roi.manual_cost_usd)} (ставка ${roi.analyst_rate:.0f}/ч) | {agent_cost} |",
        f"| Экономия времени ревью | — | **{fmt_hours(roi.review_hours_saved)} ({roi.review_time_saved_pct:.1f}%)** |",
        f"| Предотвращённые переделки (Cost of Defect Escalation) | — | "
        f"**{roi.rework_hours_prevented:.0f} ч** ≈ {fmt_usd(roi.rework_cost_prevented_usd)} "
        f"(ставка команды ${roi.team_rate:.0f}/ч) |",
        f"| **Итого сэкономлено команде** | — | **{roi.team_hours_saved:.1f} чел.-ч** · ≈ {fmt_usd(roi.total_value_usd)} |",
        f"| Окупаемость затрат на API | — | **{roi_mult}** |",
        "",
        "<sub>Допущения: ручной аудит — "
        f"{MANUAL_MINUTES_PER_REQUIREMENT:.0f} мин на требование (~15 треб./ч, включая кросс-проверку противоречий); "
        f"каждый critical-дефект, пропущенный в разработку/тестирование, стоит {REWORK_HOURS[Severity.CRITICAL]:.0f} ч "
        f"работы разработчика и QA, major — {REWORK_HOURS[Severity.MAJOR]:.0f} ч; "
        "стоимость токенов — по платному тарифу провайдера с раздельной ценой cache hit / cache miss "
        "(Gemini: thinking-токены считаются выходом); при бесплатном тарифе Google AI Studio "
        "фактические затраты — $0.00 (GEMINI_FREE_TIER=true). "
        "Ставки задаются переменными ANALYST_HOURLY_RATE_USD и TEAM_HOURLY_RATE_USD.</sub>",
        "",
    ]
    if roi.unknown_pricing_models:
        out += [f"<sub>⚠ Тариф не известен для: {', '.join(roi.unknown_pricing_models)} — использован базовый "
                "тариф провайдера (gemini-2.5-flash / deepseek-chat).</sub>", ""]
    return out


def section_decision(run: AuditRun, roi: RoiReport, decision: Decision) -> list[str]:
    out = [
        "## 6. Итог (Go / No-Go решение)",
        "",
        f"### Вердикт: {decision.verdict}",
        "",
        f"**{decision.headline}**",
        "",
        "Основания: " + "; ".join(decision.reasons) + ".",
        "",
        "### Что исправить в первую очередь (Топ-5)",
        "",
    ]
    fixes = priority_fixes(run)
    if not fixes:
        out += ["Исправления не требуются.", ""]
    for n, fix in enumerate(fixes, 1):
        out += [f"{n}. **{SEVERITY_LABEL_RU[fix.severity]}** — {fix.title.strip()}",
                f"   - ✏️ Исправление: {fix.action.strip()}"]
    out.append("")
    return out


def section_appendix(run: AuditRun) -> list[str]:
    out = ["---", "", "### Приложение. Детерминированный пре-анализ (линтер)", ""]
    if not run.lint_counts:
        return out + ["Маркеры неоднозначности не найдены.", ""]
    out += [f"Линтер обработал документ за {run.lint_ms:.1f} мс; флаги переданы модели как предварительные подсказки.", "",
            "| Категория маркеров | Найдено |", "|---|---:|"]
    for cat, n in run.lint_counts.items():
        out.append(f"| {CATEGORY_RU.get(cat, cat)} | {n} |")
    out.append("")
    return out


def build_report(run: AuditRun) -> str:
    roi = calculate_roi(run)
    decision = make_decision(run, roi)
    lines: list[str] = [
        f"# Отчёт статического аудита требований: {run.document_name}",
        "",
        "_Аудит по ISO/IEC/IEEE 29148:2018 (п. 5.2.5, 5.2.6) и IEEE Std 830-1998 (п. 4.3). "
        "Сформирован ИИ-агентом; рекомендации требуют подтверждения ответственным аналитиком._",
        "",
    ]
    for part in (
        section_passport(run, roi, decision),
        section_table(run),
        section_details(run),
        section_set(run),
        section_summary(run, roi),
        section_decision(run, roi, decision),
        section_appendix(run),
    ):
        lines.extend(part)
    text = "\n".join(fix_nested_guillemets(line) for line in lines).rstrip()
    return escape_md_dollars(text) + "\n"


# ===========================================================================
# PDF-отчёт
# ===========================================================================


class ReportFontError(RuntimeError):
    """Не найден TTF-шрифт с поддержкой кириллицы."""


# (имя, regular, bold, italic) — в порядке предпочтения
FONT_FAMILIES: tuple[tuple[str, str, str, str], ...] = (
    ("Arial", "arial.ttf", "arialbd.ttf", "ariali.ttf"),
    ("Segoe UI", "segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf"),
    ("DejaVu Sans", "dejavusans.ttf", "dejavusans-bold.ttf", "dejavusans-oblique.ttf"),
    ("Liberation Sans", "liberationsans-regular.ttf", "liberationsans-bold.ttf", "liberationsans-italic.ttf"),
    ("Noto Sans", "notosans-regular.ttf", "notosans-bold.ttf", "notosans-italic.ttf"),
    ("Arial (macOS)", "arial.ttf", "arial bold.ttf", "arial italic.ttf"),
)
# Шрифт-донор для символов, которых нет в основном (стрелки, ✓, ⚠ …)
SYMBOL_FONTS = ("seguisym.ttf", "dejavusans.ttf", "notosanssymbols2-regular.ttf", "notosanssymbols-regular.ttf")


@dataclass(frozen=True)
class FontSet:
    name: str
    regular: Path
    bold: Path
    italic: Path
    symbol: Path | None
    codepoints: frozenset[int]


def _font_dirs() -> list[Path]:
    home = Path.home()
    if sys.platform == "win32":
        dirs = [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
                Path(os.environ.get("LOCALAPPDATA", str(home / "AppData/Local"))) / "Microsoft/Windows/Fonts"]
    elif sys.platform == "darwin":
        dirs = [Path("/System/Library/Fonts/Supplemental"), Path("/Library/Fonts"), home / "Library/Fonts",
                Path("/System/Library/Fonts")]
    else:
        dirs = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), home / ".local/share/fonts", home / ".fonts"]
    return [d for d in dirs if d.is_dir()]


def _font_index() -> dict[str, Path]:
    index: dict[str, Path] = {}
    for d in _font_dirs():
        files = d.glob("*.ttf") if sys.platform == "win32" else d.rglob("*.ttf")
        for p in files:
            index.setdefault(p.name.lower(), p)
    return index


def _cmap(path: Path) -> set[int]:
    from fontTools.ttLib import TTFont  # зависимость fpdf2

    with TTFont(str(path), lazy=True) as font:
        return set(font.getBestCmap() or {})


@lru_cache(maxsize=1)
def find_fonts() -> FontSet:
    """Автопоиск системного TTF-шрифта с кириллицей (Windows: Arial / Segoe UI; Linux/macOS: DejaVu Sans …).

    Переопределение: REPORT_FONT=/path/regular.ttf (и опционально REPORT_FONT_BOLD / REPORT_FONT_ITALIC).
    """
    candidates: list[tuple[str, Path, Path, Path]] = []
    override = os.getenv("REPORT_FONT", "").strip()
    if override:
        reg = Path(override)
        candidates.append(("REPORT_FONT", reg, Path(os.getenv("REPORT_FONT_BOLD") or reg),
                           Path(os.getenv("REPORT_FONT_ITALIC") or reg)))
    index = _font_index()
    for name, reg, bold, italic in FONT_FAMILIES:
        if reg in index:
            r = index[reg]
            candidates.append((name, r, index.get(bold, r), index.get(italic, r)))

    for name, reg, bold, italic in candidates:
        try:
            cps = _cmap(reg)
        except Exception:  # noqa: BLE001 — битый/неподдерживаемый файл шрифта
            continue
        if {ord("Ж"), ord("я"), ord("№")} <= cps:
            symbol = next((index[s] for s in SYMBOL_FONTS if s in index and index[s] != reg), None)
            if symbol is not None:
                try:
                    cps |= _cmap(symbol)
                except Exception:  # noqa: BLE001
                    symbol = None
            return FontSet(name, reg, bold if bold.is_file() else reg, italic if italic.is_file() else reg,
                           symbol, frozenset(cps))
    raise ReportFontError(
        "Не найден TTF-шрифт с кириллицей для PDF. Установите шрифт DejaVu Sans "
        "(Debian/Ubuntu: sudo apt install fonts-dejavu-core) или укажите путь: REPORT_FONT=/path/to/font.ttf. "
        "Также можно сохранить отчёт в Markdown: --output report.md"
    )


# Замены для символов, отсутствующих в шрифте (эмодзи и типографика)
CHAR_FALLBACKS: dict[str, str] = {
    "→": "->", "←": "<-", "↔": "<->", "⇒": "=>", "≤": "<=", "≥": ">=", "≈": "~", "≠": "!=", "…": "...",
    "✓": "+", "✔": "+", "✅": "", "❌": "", "✗": "x", "⚠": "(!)", "🔴": "", "🟠": "", "🟡": "", "🟢": "",
    # валюты — только если знака нет в шрифте (иначе рисуется сам знак)
    "₸": " тг", "₽": " руб.", "€": " EUR",
    "🛑": "", "✏": "", "•": "-", "\u00a0": " ", "\u2009": " ", "\u202f": " ",
}
DROP_CHARS = {"\u200b", "\u200c", "\u200d", "\ufe0f", "\ufe0e"}


def sanitize_text(text: str, codepoints: frozenset[int]) -> str:
    """Оставляет только символы, которые есть в подключённых шрифтах, — без «квадратиков» и «???»."""
    out: list[str] = []
    for ch in str(text):
        if ch == "\n":
            out.append(ch)
        elif ch == "\t":
            out.append(" ")
        elif ch in DROP_CHARS or (ord(ch) < 32):
            continue
        elif _is_pictograph(ord(ch)):
            out.append(CHAR_FALLBACKS.get(ch, ""))
        elif ord(ch) in codepoints:
            out.append(ch)
        else:
            out.append(CHAR_FALLBACKS.get(ch, ""))
    return "".join(out)


# Пиктограммы/эмодзи в деловом PDF не рисуем (символьный шрифт дал бы монохромные «значки»)
PICTOGRAPH_RANGES = ((0x1F000, 0x1FAFF), (0x2600, 0x27BF), (0x2B00, 0x2BFF))


def _is_pictograph(cp: int) -> bool:
    return any(lo <= cp <= hi for lo, hi in PICTOGRAPH_RANGES)


# --- Палитра ---------------------------------------------------------------
RGB = tuple[int, int, int]
NAVY: RGB = (22, 49, 94)
ACCENT: RGB = (40, 98, 179)
TEXT: RGB = (33, 37, 41)
MUTED: RGB = (110, 117, 126)
LINE: RGB = (220, 225, 232)
ZEBRA: RGB = (246, 248, 251)
WHITE: RGB = (255, 255, 255)
QUOTE_BG: RGB = (241, 245, 251)
FIX_BAR: RGB = (46, 125, 50)
FIX_BG: RGB = (237, 247, 238)
BAND_BG: RGB = (234, 239, 246)

# Палитра критичности проверена dataviz-валидатором (validate_palette.py, light, all pairs):
# #A8242F / #E54906 / #C69C10 — lightness band, chroma, CVD ΔE 8.4, normal ΔE 15.2 — PASS;
# контраст #C69C10 < 3:1 компенсирован подписями (легенда + числа) и табличным представлением.
# (заливка плашки, цвет текста плашки, светлый фон ячейки, насыщенный цвет текста)
SEV_STYLE: dict[str, tuple[RGB, RGB, RGB, RGB]] = {
    "CRITICAL": ((168, 36, 47), WHITE, (251, 234, 235), (150, 30, 40)),
    "MAJOR": ((229, 73, 6), WHITE, (253, 236, 226), (178, 56, 4)),
    "MINOR": ((198, 156, 16), (45, 34, 0), (252, 245, 220), (122, 94, 0)),
    "PASS": ((46, 125, 50), WHITE, (232, 245, 233), (35, 110, 40)),
    "FAIL": ((168, 36, 47), WHITE, (251, 234, 235), (150, 30, 40)),
    "N/A": ((134, 142, 150), WHITE, (241, 243, 245), (90, 98, 106)),
}
GHERKIN_BAR: RGB = (94, 53, 177)
GHERKIN_BG: RGB = (244, 241, 251)
FINTECH_FILL: RGB = (13, 92, 99)
GRID: RGB = (229, 232, 237)
VERDICT_COLOR: dict[str, RGB] = {"GO": (46, 125, 50), "GO_CONDITIONAL": (230, 120, 0), "NO_GO": (198, 40, 40)}
VERDICT_CAPTION: dict[str, str] = {
    "GO": "можно передавать в разработку и тестирование",
    "GO_CONDITIONAL": "исправить major-дефекты до старта тест-дизайна",
    "NO_GO": "не передавать в разработку до устранения блокеров",
}


def _sev_key(s: Severity) -> str:
    return s.value.upper()


def _score_color(score: float) -> RGB:
    return VERDICT_COLOR["NO_GO"] if score < 50 else VERDICT_COLOR["GO_CONDITIONAL"] if score < 80 else VERDICT_COLOR["GO"]


F = "Report"  # имя семейства шрифтов внутри PDF


class AuditPDF(FPDF):
    def __init__(self, fonts: FontSet, document_name: str, generated_at: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.font_set = fonts
        self.document_name = document_name
        self.generated_at = generated_at
        self.set_margins(16, 18, 16)
        self.set_auto_page_break(True, margin=17)
        self.add_font(F, "", str(fonts.regular))
        self.add_font(F, "B", str(fonts.bold))
        self.add_font(F, "I", str(fonts.italic))
        self.add_font(F, "BI", str(fonts.bold))
        if fonts.symbol is not None:
            self.add_font("ReportSymbols", "", str(fonts.symbol))
            self.set_fallback_fonts(["ReportSymbols"], exact_match=False)
        self.set_title(f"Аудит требований: {document_name}")
        self.set_author("ИИ-агент статического аудита требований")
        self.set_creator("ИИ-агент аудита требований (ISO/IEC/IEEE 29148)")
        self.set_font(F, "", 9.5)

    # Все текстовые методы fpdf2 проходят через normalize_text — фильтруем здесь.
    def normalize_text(self, text: str) -> str:
        return super().normalize_text(sanitize_text(fix_nested_guillemets(text), self.font_set.codepoints))

    def get_string_width(self, s: str, normalized: bool = False, markdown: bool = False) -> float:
        return super().get_string_width(sanitize_text(s, self.font_set.codepoints), normalized, markdown)

    # ----------------------------- колонтитулы -----------------------------

    def header(self) -> None:
        self.set_font(F, "", 7.5)
        self.set_text_color(*MUTED)
        self.set_xy(self.l_margin, 8)
        left_w = self.epw * 0.62
        self.cell(left_w, 4, self._fit(f"Аудит требований · {self.document_name}", left_w), align="L")
        self.cell(self.epw - left_w, 4, "ISO/IEC/IEEE 29148:2018 · IEEE Std 830-1998", align="R")
        self.set_draw_color(*LINE)
        self.set_line_width(0.2)
        self.line(self.l_margin, 13, self.w - self.r_margin, 13)
        self.set_text_color(*TEXT)
        self.set_y(self.t_margin)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_draw_color(*LINE)
        self.set_line_width(0.2)
        self.line(self.l_margin, self.get_y() - 1, self.w - self.r_margin, self.get_y() - 1)
        self.set_font(F, "", 7.5)
        self.set_text_color(*MUTED)
        self.cell(self.epw / 2, 5, f"Сформировано ИИ-агентом · {self.generated_at}", align="L")
        self.cell(self.epw / 2, 5, f"Стр. {self.page_no()} из {{nb}}", align="R")
        self.set_text_color(*TEXT)

    # ----------------------------- примитивы -----------------------------

    def _fit(self, text: str, width: float) -> str:
        if self.get_string_width(text) <= width:
            return text
        while text and self.get_string_width(text + "…") > width:
            text = text[:-1]
        return text.rstrip() + "…"

    def ensure(self, height: float) -> None:
        """Не разрывать блок высотой `height`: при нехватке места — новая страница."""
        if self.get_y() + height > self.page_break_trigger:
            self.add_page()

    @contextmanager
    def indent(self, dx: float) -> Iterator[None]:
        old = self.l_margin
        self.set_left_margin(old + dx)
        self.set_x(old + dx)
        try:
            yield
        finally:
            self.set_left_margin(old)
            self.set_x(old)

    def section(self, number: int, title: str, new_page: bool = True) -> None:
        if new_page:
            self.add_page()
        else:
            self.ensure(30)
        self.set_font(F, "B", 15)
        self.set_text_color(*NAVY)
        self.set_x(self.l_margin)
        self.cell(0, 9, f"{number}. {title}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        y = self.get_y()
        self.set_draw_color(*ACCENT)
        self.set_line_width(0.9)
        self.line(self.l_margin, y, self.l_margin + 22, y)
        self.set_line_width(0.2)
        self.set_text_color(*TEXT)
        self.ln(4)

    def subheading(self, title: str) -> None:
        self.ensure(18)
        self.ln(2)
        self.set_font(F, "B", 11.5)
        self.set_text_color(*NAVY)
        self.multi_cell(0, 6, title, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(*TEXT)
        self.ln(1.5)

    def para(self, text: str, size: float = 9.5, style: str = "", color: RGB = TEXT, align: str = "L") -> None:
        self.set_font(F, style, size)
        self.set_text_color(*color)
        self.set_x(self.l_margin)
        self.multi_cell(0, size * 0.47, text, align=align, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(*TEXT)

    def labeled(self, label: str, text: str, size: float = 9.2, label_color: RGB = TEXT) -> None:
        lh = size * 0.47
        self.ensure(lh * 2)
        self.set_x(self.l_margin)
        self.set_font(F, "B", size)
        self.set_text_color(*label_color)
        self.write(lh, label + " ")
        self.set_font(F, "", size)
        self.set_text_color(*TEXT)
        self.write(lh, text.strip())
        self.ln(lh + 1.2)

    def small_label(self, text: str, color: RGB) -> None:
        self.ensure(12)
        self.set_font(F, "B", 7.2)
        self.set_text_color(*color)
        self.set_x(self.l_margin)
        self.set_char_spacing(0.4)
        self.cell(0, 4, text.upper(), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_char_spacing(0)
        self.set_text_color(*TEXT)

    def chip(self, text: str, key: str, size: float = 7.0, h: float = 4.6) -> float:
        fill, fg, _, _ = SEV_STYLE[key]
        return self.badge(text, fill, fg, size=size, h=h)

    def badge(self, text: str, fill: RGB, fg: RGB = WHITE, size: float = 7.0, h: float = 4.6) -> float:
        self.set_font(F, "B", size)
        w = self.get_string_width(text) + 3.4
        x, y = self.get_x(), self.get_y()
        if x + w > self.w - self.r_margin:
            self.ln(h + 1)
            x, y = self.l_margin, self.get_y()
        self.set_fill_color(*fill)
        self.rect(x, y, w, h, style="F", round_corners=True, corner_radius=1.2)
        self.set_text_color(*fg)
        self.set_xy(x, y)
        self.cell(w, h, text, align="C")
        self.set_xy(x + w + 1.6, y)
        self.set_text_color(*TEXT)
        return w

    def block(self, text: str, bar: RGB = ACCENT, bg: RGB = QUOTE_BG, size: float = 9.0, style: str = "",
              color: RGB = TEXT) -> None:
        """Блок с левой акцентной полосой и лёгким фоном; длинный текст корректно переносится на следующую страницу."""
        lh, pad, bar_w = size * 0.47, 2.0, 1.3
        x0 = self.l_margin
        inner_x = x0 + bar_w + 3.0
        inner_w = self.w - self.r_margin - inner_x - 2.0
        self.set_font(F, style, size)
        lines = self.multi_cell(inner_w, lh, text.strip() or "—", dry_run=True, output=MethodReturnValue.LINES)
        i = 0
        while i < len(lines):
            avail = self.page_break_trigger - self.get_y() - 2 * pad
            if avail < lh * min(2, len(lines) - i):
                self.add_page()
                continue
            chunk = lines[i: i + max(1, int(avail // lh))]
            i += len(chunk)
            y0 = self.get_y()
            h = len(chunk) * lh + 2 * pad
            self.set_fill_color(*bg)
            self.rect(x0, y0, self.w - self.r_margin - x0, h, style="F")
            self.set_fill_color(*bar)
            self.rect(x0, y0, bar_w, h, style="F")
            self.set_font(F, style, size)
            self.set_text_color(*color)
            self.set_y(y0 + pad)
            for line in chunk:
                self.set_x(inner_x)
                self.cell(inner_w, lh, line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.set_y(y0 + h)
        self.set_text_color(*TEXT)
        self.ln(1.8)

    GHERKIN_KW = re.compile(r"^\s*(Given|When|Then|And|But|Дано|Когда|Тогда|И|Но)\b\s*(.*)$", re.IGNORECASE)
    DEAD_END = re.compile(r"(\[тупик:[^\]]*\])", re.IGNORECASE)

    def gherkin(self, scenario: str, size: float = 8.6) -> None:
        """Gherkin-сценарий: ключевые слова выделены, «[тупик: …]» — красным."""
        lines = [ln.strip() for ln in scenario.strip().splitlines() if ln.strip()]
        if not lines:
            return
        lh, pad, bar_w = size * 0.48, 2.0, 1.3
        x0 = self.l_margin
        inner_x = x0 + bar_w + 3.0
        inner_w = self.w - self.r_margin - inner_x - 2.0
        self.set_font(F, "", size)
        n_lines = sum(len(self.multi_cell(inner_w, lh, ln, dry_run=True, output=MethodReturnValue.LINES)) for ln in lines)
        h = n_lines * lh + 2 * pad
        self.small_label("QA-сценарий (Gherkin): где автотест упирается в тупик", GHERKIN_BAR)
        self.ensure(h + 2)
        y0 = self.get_y()
        self.set_fill_color(*GHERKIN_BG)
        self.rect(x0, y0, self.w - self.r_margin - x0, h, style="F")
        self.set_fill_color(*GHERKIN_BAR)
        self.rect(x0, y0, bar_w, h, style="F")
        old_l, old_r = self.l_margin, self.r_margin
        self.set_left_margin(inner_x)
        self.set_right_margin(old_r + 2.0)
        self.set_xy(inner_x, y0 + pad)
        for ln in lines:
            m = self.GHERKIN_KW.match(ln)
            keyword, rest = (m.group(1), m.group(2)) if m else ("", ln)
            if keyword:
                self.set_font(F, "B", size)
                self.set_text_color(*GHERKIN_BAR)
                self.write(lh, keyword + " ")
            for part in self.DEAD_END.split(rest):
                if not part:
                    continue
                dead = bool(self.DEAD_END.fullmatch(part))
                self.set_font(F, "B" if dead else "", size)
                self.set_text_color(*(SEV_STYLE["CRITICAL"][3] if dead else TEXT))
                self.write(lh, part)
            self.ln(lh)
        self.set_left_margin(old_l)
        self.set_right_margin(old_r)
        self.set_text_color(*TEXT)
        self.set_xy(old_l, max(self.get_y(), y0 + h) + 1.8)

    def data_table(
        self,
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        widths: Sequence[float],
        *,
        aligns: Sequence[str] | str = "LEFT",
        size: float = 8.4,
        style_for: Callable[[int, int], FontFace | None] | None = None,
        header_fill: RGB = NAVY,
        padding: tuple[float, float] = (1.5, 1.8),
    ) -> None:
        """Таблица с переносом текста в ячейках и повтором шапки на каждой странице."""
        self.ensure(18)
        self.set_font(F, "", size)
        self.set_text_color(*TEXT)
        self.set_draw_color(*LINE)
        self.set_line_width(0.2)
        # Заливку задаём явно для каждой ячейки: автоматический режим fpdf2 берёт «текущий» цвет заливки
        # PDF, который мог остаться от плашек/карточек.
        self.set_fill_color(*ZEBRA)
        with self.table(
            col_widths=tuple(widths),
            width=self.epw,
            align="LEFT",
            text_align=tuple(aligns) if not isinstance(aligns, str) else aligns,
            v_align="TOP",
            line_height=size * 0.47,
            padding=padding,
            headings_style=FontFace(emphasis="BOLD", color=WHITE, fill_color=header_fill, size_pt=size),
            cell_fill_mode=TableCellFillMode.NONE,
            borders_layout="HORIZONTAL_LINES",
            repeat_headings=1,
            first_row_as_headings=True,
        ) as table:
            head = table.row()
            for h in headers:
                head.cell(h)
            for ri, values in enumerate(rows):
                row = table.row()
                zebra = WHITE if ri % 2 == 0 else ZEBRA
                for ci, value in enumerate(values):
                    custom = style_for(ri, ci) if style_for else None
                    style = FontFace(
                        emphasis=custom.emphasis if custom else None,
                        color=custom.color if custom and custom.color is not None else TEXT,
                        fill_color=custom.fill_color if custom and custom.fill_color is not None else zebra,
                    )
                    row.cell(str(value) if value not in (None, "") else "—", style=style)
        self.ln(3)


# ----------------------------- разделы PDF -----------------------------


def _pdf_title(pdf: AuditPDF, run: AuditRun) -> None:
    pdf.set_font(F, "B", 8)
    pdf.set_text_color(*ACCENT)
    pdf.set_char_spacing(0.8)
    pdf.cell(0, 5, "ОТЧЁТ СТАТИЧЕСКОГО АУДИТА ТРЕБОВАНИЙ", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_char_spacing(0)
    pdf.set_font(F, "B", 20)
    pdf.set_text_color(*NAVY)
    pdf.multi_cell(0, 9, run.document_name, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.para(
        f"ISO/IEC/IEEE 29148:2018 (п. 5.2.5, 5.2.6) · IEEE Std 830-1998 (п. 4.3) · {run.started_at}",
        size=8.5, color=MUTED,
    )
    pdf.ln(3)


def _pdf_cards(pdf: AuditPDF, roi: RoiReport, decision: Decision) -> None:
    gap, h = 4.0, 36.0
    w = (pdf.epw - 2 * gap) / 3
    pdf.ensure(h + 4)
    x, y = pdf.l_margin, pdf.get_y()

    # 1. Бейдж вердикта
    color = VERDICT_COLOR[decision.code]
    pdf.set_fill_color(*color)
    pdf.rect(x, y, w, h, style="F", round_corners=True, corner_radius=2.5)
    pdf.set_text_color(*WHITE)
    pdf.set_font(F, "B", 7.5)
    pdf.set_xy(x, y + 4)
    pdf.cell(w, 4, "ВЕРДИКТ", align="C")
    pdf.set_font(F, "B", 15 if decision.code == "GO_CONDITIONAL" else 26)
    pdf.set_xy(x, y + 10)
    pdf.cell(w, 13, decision.label, align="C")
    pdf.set_font(F, "", 7.6)
    pdf.set_xy(x + 3, y + 25)
    pdf.multi_cell(w - 6, 3.6, VERDICT_CAPTION[decision.code], align="C")

    # 2. SRS Quality Score
    x2 = x + w + gap
    pdf.set_draw_color(*LINE)
    pdf.set_fill_color(*WHITE)
    pdf.rect(x2, y, w, h, style="DF", round_corners=True, corner_radius=2.5)
    pdf.set_text_color(*MUTED)
    pdf.set_font(F, "B", 7.5)
    pdf.set_xy(x2, y + 4)
    pdf.cell(w, 4, "SRS QUALITY SCORE", align="C")
    score_color = _score_color(roi.quality_score)
    pdf.set_text_color(*score_color)
    pdf.set_font(F, "B", 28)
    pdf.set_xy(x2, y + 10)
    pdf.cell(w, 13, f"{roi.quality_score:.0f}%", align="C")
    bar_x, bar_y, bar_w = x2 + 7, y + 27, w - 14
    pdf.set_fill_color(*LINE)
    pdf.rect(bar_x, bar_y, bar_w, 2.6, style="F", round_corners=True, corner_radius=1.3)
    filled = max(2.6, bar_w * min(100.0, roi.quality_score) / 100)
    pdf.set_fill_color(*score_color)
    pdf.rect(bar_x, bar_y, filled, 2.6, style="F", round_corners=True, corner_radius=1.3)
    pdf.set_text_color(*MUTED)
    pdf.set_font(F, "", 6.8)
    pdf.set_xy(x2, y + 30.5)
    pdf.cell(w, 3.5, "индекс зрелости спецификации", align="C")

    # 3. Нарушения
    x3 = x2 + w + gap
    d = roi.defects
    pdf.set_fill_color(*WHITE)
    pdf.rect(x3, y, w, h, style="DF", round_corners=True, corner_radius=2.5)
    pdf.set_text_color(*MUTED)
    pdf.set_font(F, "B", 7.5)
    pdf.set_xy(x3, y + 4)
    pdf.cell(w, 4, f"НАРУШЕНИЯ: {d.total}", align="C")
    row_y = y + 10.5
    for sev in (Severity.CRITICAL, Severity.MAJOR, Severity.MINOR):
        key = _sev_key(sev)
        fill, _, _, strong = SEV_STYLE[key]
        pdf.set_fill_color(*fill)
        pdf.rect(x3 + 7, row_y + 0.9, 3.2, 3.2, style="F", round_corners=True, corner_radius=0.8)
        pdf.set_font(F, "B", 8.5)
        pdf.set_text_color(*strong)
        pdf.set_xy(x3 + 12, row_y)
        pdf.cell(w - 30, 5, key)
        pdf.set_text_color(*TEXT)
        pdf.cell(11, 5, str(d.by_severity[sev]), align="R")
        row_y += 6
    pdf.set_font(F, "", 7.2)
    pdf.set_text_color(*MUTED)
    pdf.set_xy(x3, y + 30.5)
    pdf.cell(w, 3.5, f"требований: {roi.requirements} · PASS: {d.passed}", align="C")

    pdf.set_text_color(*TEXT)
    pdf.set_xy(pdf.l_margin, y + h + 4)
    pdf.para(decision.headline, size=10, style="B", color=color)
    pdf.ln(2)


def _pdf_kpis(pdf: AuditPDF, items: Sequence[tuple[str, str]]) -> None:
    gap, h = 3.0, 17.0
    w = (pdf.epw - gap * (len(items) - 1)) / len(items)
    pdf.ensure(h + 3)
    y = pdf.get_y()
    for i, (label, value) in enumerate(items):
        x = pdf.l_margin + i * (w + gap)
        pdf.set_fill_color(*QUOTE_BG)
        pdf.rect(x, y, w, h, style="F", round_corners=True, corner_radius=2)
        # Подпись плитки — в обычном регистре («Стоимость API»), а не ВЕРХНИМ: капслок с «Ь» и латиницей
        # читается как опечатка («стоимостЬ АРІ») и хуже распознаётся при копировании текста из PDF.
        pdf.set_font(F, "", 7.4)
        pdf.set_text_color(*MUTED)
        pdf.set_xy(x + 2.5, y + 2.5)
        pdf.cell(w - 5, 3.5, pdf._fit(label, w - 5))
        pdf.set_font(F, "B", 12)
        pdf.set_text_color(*NAVY)
        pdf.set_xy(x + 2.5, y + 8)
        pdf.cell(w - 5, 6, pdf._fit(value, w - 5))
    pdf.set_text_color(*TEXT)
    pdf.set_xy(pdf.l_margin, y + h + 3)


CHART_SEVERITIES = (Severity.CRITICAL, Severity.MAJOR, Severity.MINOR)
SEGMENT_GAP = 0.55  # ≈2px «зазор цвета подложки» между соприкасающимися сегментами
CHART_BOTTOM_PAD = 5.0  # мм — нижний отступ под диаграммой


def _nice_axis(max_value: int) -> tuple[int, int]:
    """Шаг и максимум оси: ≤ 5 делений, «круглые» значения."""
    for step in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000):
        if math.ceil(max(1, max_value) / step) <= 5:
            return step, step * math.ceil(max(1, max_value) / step)
    return 1000, 1000 * math.ceil(max_value / 1000)


def _bar_end(pdf: AuditPDF, x: float, y: float, w: float, h: float, fill: RGB) -> None:
    """Сегмент со скруглённым концом данных и прямым углом со стороны базовой линии."""
    pdf.set_fill_color(*fill)
    r = min(0.9, h / 2, w / 2)
    if w <= 2 * r + 0.05:
        pdf.rect(x, y, w, h, style="F")
        return
    pdf.rect(x, y, w - r, h, style="F")
    pdf.rect(x + w - 2 * r, y, 2 * r, h, style="F", round_corners=True, corner_radius=r)


def _pdf_chart(pdf: AuditPDF, run: AuditRun, roi: RoiReport) -> None:
    """Горизонтальная столбчатая диаграмма (векторная, средствами fpdf2): нарушения по 6 критериям
    ISO 29148 с разбивкой по критичности + сегментная полоса распределения всех нарушений."""
    counts = criterion_counts(run)
    totals = {c: sum(v.values()) for c, v in counts.items()}
    row_h, bar_h, label_w, value_w = 6.6, 4.0, 50.0, 10.0
    plot_x = pdf.l_margin + label_w + 2
    plot_w = pdf.epw - label_w - 2 - value_w
    # Точная высота блока: заголовок + легенда + полосы + ось + сегментная полоса + подпись (до 2 строк)
    # + нижний отступ — весь блок, включая нижнюю подпись, гарантированно помещается на одну страницу.
    chart_h = 10 + 7 + len(totals) * row_h + 7 + 5.5 + 7 + 2 * 3.8 + CHART_BOTTOM_PAD
    pdf.ensure(chart_h)
    pdf.subheading("Нарушения по критериям ISO/IEC/IEEE 29148")

    # Легенда (подписи — текстовым цветом, цвет несёт только образец)
    y = pdf.get_y()
    x = pdf.l_margin
    pdf.set_font(F, "", 7.8)
    for sev in CHART_SEVERITIES:
        fill = SEV_STYLE[_sev_key(sev)][0]
        pdf.set_fill_color(*fill)
        pdf.rect(x, y + 1.0, 3.0, 3.0, style="F", round_corners=True, corner_radius=0.6)
        label = f"{sev.value.capitalize()} — {roi.defects.req_level[sev]}"
        pdf.set_text_color(*TEXT)
        pdf.set_xy(x + 4.2, y)
        w = pdf.get_string_width(label) + 2
        pdf.cell(w, 5, label)
        x += 4.2 + w + 5
    pdf.set_text_color(*MUTED)
    pdf.set_font(F, "", 7.2)
    pdf.set_xy(x, y)
    pdf.cell(0, 5, "· дефекты формулировок требований", align="L")

    # Сетка и ось
    top = y + 7
    bottom = top + len(totals) * row_h
    step, axis_max = _nice_axis(max(totals.values()))
    pdf.set_line_width(0.15)
    pdf.set_draw_color(*GRID)
    pdf.set_font(F, "", 6.6)
    pdf.set_text_color(*MUTED)
    for t in range(0, axis_max + 1, step):
        gx = plot_x + plot_w * t / axis_max
        pdf.line(gx, top, gx, bottom)
        pdf.set_xy(gx - 5, bottom + 0.6)
        pdf.cell(10, 3.5, str(t), align="C")
    pdf.set_draw_color(*MUTED)
    pdf.set_line_width(0.25)
    pdf.line(plot_x, top, plot_x, bottom)  # базовая линия

    # Полосы
    for i, crit in enumerate(Criterion):
        ry = top + i * row_h
        by = ry + (row_h - bar_h) / 2
        code, name, _ = CRITERIA_INFO[crit]
        pdf.set_font(F, "", 8)
        pdf.set_text_color(*TEXT)
        pdf.set_xy(pdf.l_margin, ry)
        pdf.cell(label_w, row_h, pdf._fit(f"{code} {name}", label_w), align="R")
        x = plot_x
        segs = [(s, counts[crit][s]) for s in CHART_SEVERITIES if counts[crit][s] > 0]
        for j, (sev, n) in enumerate(segs):
            w = plot_w * n / axis_max
            fill = SEV_STYLE[_sev_key(sev)][0]
            if j == len(segs) - 1:
                _bar_end(pdf, x, by, w, bar_h, fill)
            else:
                pdf.set_fill_color(*fill)
                pdf.rect(x, by, max(0.2, w - SEGMENT_GAP), bar_h, style="F")
            x += w
        pdf.set_font(F, "B", 8)
        pdf.set_text_color(*(TEXT if totals[crit] else MUTED))
        pdf.set_xy(x + 1.2, ry)
        pdf.cell(value_w, row_h, str(totals[crit]))

    # Сегментная полоса: распределение ВСЕХ нарушений (включая кросс-аудит набора) по критичности
    d = roi.defects
    y = bottom + 7
    pdf.set_xy(pdf.l_margin, y)
    pdf.set_font(F, "B", 8.2)
    pdf.set_text_color(*TEXT)
    pdf.cell(0, 4.5, f"Распределение всех нарушений по критичности (включая кросс-аудит набора): {d.total}")
    bar_y = y + 5.5
    total = max(1, d.total)
    x = pdf.l_margin
    unlabeled: list[str] = []
    present = [s for s in CHART_SEVERITIES if d.by_severity[s] > 0]
    for j, sev in enumerate(present):
        n = d.by_severity[sev]
        w = pdf.epw * n / total
        draw_w = w if j == len(present) - 1 else max(0.2, w - SEGMENT_GAP)
        fill, fg, _, _ = SEV_STYLE[_sev_key(sev)]
        pdf.set_fill_color(*fill)
        pdf.rect(x, bar_y, draw_w, 6.0, style="F")
        text = f"{sev.value.capitalize()} {n} · {n / total * 100:.0f}%"
        pdf.set_font(F, "B", 7.6)
        if pdf.get_string_width(text) + 4 <= draw_w:
            pdf.set_text_color(*fg)
            pdf.set_xy(x + 2, bar_y)
            pdf.cell(draw_w - 4, 6.0, text, align="L")
        else:
            unlabeled.append(text)
        x += w
    pdf.set_text_color(*MUTED)
    pdf.set_font(F, "", 7.2)
    pdf.set_xy(pdf.l_margin, bar_y + 7)
    note = "Точные значения — в таблицах разделов 3 и 5."
    if unlabeled:
        note = "Не поместилось в полосу: " + "; ".join(unlabeled) + ". " + note
    # multi_cell: длинная подпись переносится, а не уходит за поле
    pdf.multi_cell(0, 3.8, note, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(*TEXT)
    pdf.ln(CHART_BOTTOM_PAD)  # нижний отступ: подпись не прилипает к следующему блоку и не обрезается


def _cost_short(roi: RoiReport) -> str:
    if roi.free_tier and roi.api_cost_usd == 0:
        return "$0.00 (free tier)"
    return fmt_usd(roi.api_cost_usd)


def _cost_long(roi: RoiReport) -> str:
    if roi.free_tier and roi.api_cost_usd == 0:
        return f"$0.00 — бесплатный тариф Google AI Studio (по платному тарифу: {fmt_usd(roi.list_price_usd)})"
    if roi.free_tier:
        return f"{fmt_usd(roi.api_cost_usd)} (часть вызовов — бесплатный тариф Google AI Studio)"
    return fmt_usd(roi.api_cost_usd)


def _pdf_passport(pdf: AuditPDF, run: AuditRun, roi: RoiReport, decision: Decision) -> None:
    pdf.section(1, "Паспорт прогона", new_page=False)
    _pdf_cards(pdf, roi, decision)
    d = roi.defects
    rows = [
        ("Документ", run.document_name),
        ("Дата и время прогона", run.started_at),
        ("LLM-провайдер", f"{run.provider_label or run.provider} (параллельных запросов: {run.concurrency})"),
        ("Модель нарезки (этап 1)", run.fast_model),
        *stage_model_rows(run),
        ("Версия агента (коммит / тег)", run.agent_version),
        ("Время выполнения", f"{run.elapsed_seconds:.1f} с"),
        ("Объём документа", f"{run.document_chars:,} символов".replace(",", " ")),
        ("Расход токенов", f"вход {roi.tokens_input + roi.tokens_cache_read:,} (из кэша {roi.tokens_cache_read:,} · "
                           f"{roi.cache_hit_pct:.0f}%) · выход {roi.tokens_output:,}".replace(",", " ")),
        ("Стоимость API", _cost_long(roi)),
        ("SRS Quality Score", f"{roi.quality_score:.0f}%"),
        ("Требований / нарушений", f"{roi.requirements} / {d.total} (Critical {d.by_severity[Severity.CRITICAL]} · "
                                   f"Major {d.by_severity[Severity.MAJOR]} · Minor {d.by_severity[Severity.MINOR]})"),
        ("FinTech-профиль", fintech_summary(run)),
        ("Вердикт", decision.label),
    ]

    def style(ri: int, ci: int) -> FontFace | None:
        if ci == 0:
            return FontFace(emphasis="BOLD", color=MUTED)
        if rows[ri][0] == "Вердикт":
            return FontFace(emphasis="BOLD", color=VERDICT_COLOR[decision.code])
        if rows[ri][0] == "SRS Quality Score":
            return FontFace(emphasis="BOLD", color=_score_color(roi.quality_score))
        return None

    pdf.data_table(("Параметр", "Значение"), rows, (52, 126), size=8.6, style_for=style)

    pdf.subheading("Краткая сводка ROI")
    _pdf_kpis(pdf, (
        ("Ручной аудит", f"≈ {fmt_hours(roi.manual_hours)}"),
        ("ИИ-агент", f"{run.elapsed_seconds:.0f} с"),
        ("Стоимость API", _cost_short(roi)),
        ("Сэкономлено", f"{roi.team_hours_saved:.1f} чел.-ч"),
    ))
    pdf.para(
        f"Ручной аудит по ISO/IEC/IEEE 29148 занял бы ≈ {fmt_hours(roi.manual_hours)} работы аналитика; агент выполнил его "
        f"за {run.elapsed_seconds:.0f} с (экономия времени ревью {roi.review_time_saved_pct:.1f}%). Раннее выявление "
        f"дефектов предотвращает ≈ {roi.rework_hours_prevented:.0f} ч переделок команды; итого сэкономлено "
        f"≈ {roi.team_hours_saved:.1f} чел.-ч.",
        size=9,
    )
    if run.stage_seconds:
        timings = " · ".join(f"{k}: {v:.1f} с" for k, v in run.stage_seconds.items())
        pdf.ln(1)
        pdf.para(f"Тайминги: линтер {run.lint_ms:.1f} мс · {timings} (этапы 2 и 3 выполнялись параллельно).",
                 size=7.6, color=MUTED)
    _pdf_chart(pdf, run, roi)
    if run.usage:
        pdf.subheading("Расход токенов по моделям")
        rows_u = [
            (u.model, str(u.calls), f"{u.input_tokens:,}", f"{u.cache_read_input_tokens:,}", f"{u.output_tokens:,}",
             fmt_usd(list_price(u)), fmt_usd(billed_cost(u)) + (" (free tier)" if is_free(u) else ""))
            for u in run.usage
        ]
        pdf.data_table(("Модель", "Вызовов", "Вход (miss)", "Вход (hit)", "Выход", "Платный тариф", "К оплате"),
                       [[c.replace(",", " ") for c in r] for r in rows_u], (36, 18, 22, 22, 18, 25, 37),
                       aligns=("LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"), size=7.8)
        pdf.para(f"Экономия за счёт кэша префикса: {fmt_usd(roi.cache_savings_usd)} (по платному тарифу).",
                 size=7.6, color=MUTED)
    if run.notes:
        pdf.subheading("Примечания прогона")
        for note in run.notes:
            pdf.para(f"- {note}", size=8.4, color=MUTED)


def _pdf_requirements_table(pdf: AuditPDF, run: AuditRun) -> None:
    pdf.section(2, "Таблица нарезки требований")
    rows = []
    for item in run.requirements:
        r = item.requirement
        rows.append((r.req_id, r.doc_id, r.summary, guillemets(r.quote) + ("  (!) не найдено дословно" if not r.quote_verified else "")))

    def style(ri: int, ci: int) -> FontFace | None:
        if ci == 0:
            return FontFace(emphasis="BOLD", color=NAVY)
        if ci == 3 and not run.requirements[ri].requirement.quote_verified:
            return FontFace(color=SEV_STYLE["MAJOR"][3])
        return None

    pdf.data_table(("ID в отчёте", "ID в документе", "Краткая формулировка", "Точная цитата"), rows,
                   (19, 19, 52, 88), size=8.2, style_for=style)
    if any(not i.requirement.quote_verified for i in run.requirements):
        pdf.para("(!) — цитата не найдена в тексте документа дословно (возможна разница в форматировании PDF); проверьте вручную.",
                 size=7.6, color=MUTED)


MATRIX_LABEL = {Severity.CRITICAL: "CRIT", Severity.MAJOR: "MAJOR", Severity.MINOR: "MINOR"}
MATRIX_FONT_SIZE = 7.8
MATRIX_PADDING = (1.4, 1.0)  # (вертикальный, горизонтальный) отступ ячеек матрицы, мм
MATRIX_SAFETY_MM = 2.0  # запас на округления и разницу шрифтов (Arial / DejaVu Sans Bold шире)


def matrix_column_widths(pdf: AuditPDF, n_criteria: int) -> tuple[list[float], float, tuple[float, float]]:
    """Ширины колонок матрицы C1–C6 по ФАКТИЧЕСКОЙ ширине самого длинного значения в текущем шрифте,
    чтобы «MAJOR» / «MINOR» никогда не переносились («MAJO / R»). Остаток ширины отдаётся колонке «Итог»."""
    pdf.set_font(F, "B", MATRIX_FONT_SIZE)
    longest = max(pdf.get_string_width(t) for t in (*MATRIX_LABEL.values(), "OK", "—"))
    crit_w = max(20.0, longest + 2 * MATRIX_PADDING[1] + MATRIX_SAFETY_MM)
    req_w = max(22.0, pdf.get_string_width("REQ-0000") + 2 * MATRIX_PADDING[1] + MATRIX_SAFETY_MM)
    total_w = pdf.get_string_width("НЕ ПРОВЕРЕНО") + 2 * MATRIX_PADDING[1] + MATRIX_SAFETY_MM
    last_w = max(total_w, pdf.epw - req_w - crit_w * n_criteria)
    return [req_w] + [crit_w] * n_criteria + [last_w], MATRIX_FONT_SIZE, MATRIX_PADDING


def _pdf_details(pdf: AuditPDF, run: AuditRun) -> None:
    pdf.section(3, "Детальная проверка каждого требования")
    crits = list(Criterion)
    pdf.para("Критерии: " + " · ".join(f"{CRITERIA_INFO[c][0]} — {CRITERIA_INFO[c][1]}" for c in crits) + ".",
             size=8.2, color=MUTED)
    pdf.ln(1)
    pdf.subheading("3.1. Матрица соответствия критериям ISO/IEC/IEEE 29148")

    rows: list[list[str]] = []
    cell_keys: list[list[str | None]] = []
    for item in run.requirements:
        row, keys = [item.requirement.req_id], [None]
        for c in crits:
            if item.verdict is None:
                row.append("—")
                keys.append("N/A")
                continue
            sev = [x.severity for x in item.defects if x.criterion == c]
            if sev:
                worst = min(sev, key=lambda s: SEVERITY_ORDER[s])
                row.append(MATRIX_LABEL[worst])
                keys.append(_sev_key(worst))
            else:
                row.append("OK")
                keys.append("PASS")
        if item.verdict is None:
            row.append("НЕ ПРОВЕРЕНО")
            keys.append("N/A")
        else:
            row.append(item.verdict.value)
            keys.append(item.verdict.value)
        rows.append(row)
        cell_keys.append(keys)

    def style(ri: int, ci: int) -> FontFace | None:
        key = cell_keys[ri][ci]
        if key is None:
            return FontFace(emphasis="BOLD", color=NAVY)
        _, _, light, strong = SEV_STYLE[key]
        last = ci == len(crits) + 1
        if key == "PASS" and not last:
            return FontFace(color=strong, fill_color=light)
        return FontFace(emphasis="BOLD", color=strong, fill_color=light)

    widths, size, padding = matrix_column_widths(pdf, len(crits))
    pdf.data_table(["Требование"] + [CRITERIA_INFO[c][0] for c in crits] + ["Итог"], rows,
                   widths, aligns=["LEFT"] + ["CENTER"] * (len(crits) + 1),
                   size=size, style_for=style, padding=padding)

    pdf.subheading("3.2. Разбор дефектов")
    passed: list[str] = []
    for item in run.requirements:
        r = item.requirement
        if item.verdict == Verdict.PASS:
            passed.append(f"{r.req_id} (п. {r.doc_id})")
            continue
        _pdf_requirement_band(pdf, item)
        if item.verdict is None:
            pdf.labeled("Причина:", item.error or "ошибка API")
            pdf.ln(2)
            continue
        pdf.block(guillemets(r.quote), size=8.8, style="I")
        for n, d in enumerate(sorted(item.defects, key=lambda x: SEVERITY_ORDER[x.severity]), 1):
            _pdf_defect(pdf, n, d)
        if item.improved_requirement:
            pdf.small_label("Итоговая исправленная формулировка", FIX_BAR)
            pdf.block(item.improved_requirement, bar=FIX_BAR, bg=FIX_BG, size=9, style="B")
        pdf.ln(3)

    if passed:
        pdf.subheading("Требования без дефектов")
        pdf.set_x(pdf.l_margin)
        for label in passed:
            pdf.ensure(7)
            pdf.chip("PASS", "PASS")
            pdf.set_font(F, "", 8.6)
            w = pdf.get_string_width(label) + 4
            if pdf.get_x() + w > pdf.w - pdf.r_margin:
                pdf.ln(6)
            pdf.cell(w, 4.6, label)
        pdf.ln(8)


def _pdf_requirement_band(pdf: AuditPDF, item: AuditedRequirement) -> None:
    r = item.requirement
    pdf.ensure(70)  # заголовок + цитата + начало первого дефекта — на одной странице
    y = pdf.get_y()
    pdf.set_fill_color(*BAND_BG)
    pdf.rect(pdf.l_margin, y, pdf.epw, 8, style="F", round_corners=True, corner_radius=1.5)
    pdf.set_xy(pdf.l_margin + 3, y + 1.7)
    pdf.set_font(F, "B", 10)
    pdf.set_text_color(*NAVY)
    title = f"{r.req_id} · п. {r.doc_id}"
    pdf.cell(pdf.get_string_width(title) + 3, 4.6, title)
    if item.verdict is None:
        pdf.chip("НЕ ПРОВЕРЕНО", "N/A")
    else:
        pdf.chip("FAIL", "FAIL")
        for sev in Severity:
            n = sum(1 for x in item.defects if x.severity == sev)
            if n:
                pdf.chip(f"{n} {sev.value.upper()}", _sev_key(sev))
    pdf.set_text_color(*TEXT)
    pdf.set_xy(pdf.l_margin, y + 10)
    if r.summary:
        pdf.para(r.summary, size=8.4, color=MUTED)
        pdf.ln(0.8)


def _pdf_defect(pdf: AuditPDF, n: int, d: AuditedDefect) -> None:
    code, name, refs = CRITERIA_INFO[d.criterion]
    pdf.ensure(34)
    pdf.set_x(pdf.l_margin)
    pdf.set_font(F, "B", 9.4)
    pdf.set_text_color(*NAVY)
    pdf.cell(6, 4.6, f"{n}.")
    pdf.chip(d.severity.value.upper(), _sev_key(d.severity))
    pdf.set_font(F, "B", 9.4)
    pdf.set_text_color(*TEXT)
    pdf.multi_cell(0, 4.6, f"{code} · {name}", align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    with pdf.indent(6):
        pdf.para(refs, size=7.4, color=MUTED)
        pdf.ln(1)
        pdf.small_label("Цитата" + ("  (!) не найдена дословно" if not d.quote_verified else ""), ACCENT)
        pdf.block(guillemets(d.quote), size=8.6, style="I")
        pdf.labeled("Риск:", d.explanation, size=8.8, label_color=SEV_STYLE[_sev_key(d.severity)][3])
        if d.qa_scenario.strip():
            pdf.gherkin(d.qa_scenario)
        pdf.small_label("Исправление", FIX_BAR)
        pdf.block(d.recommendation, bar=FIX_BAR, bg=FIX_BG, size=8.8)
    pdf.ln(1)


def _pdf_issue(pdf: AuditPDF, n: int, issue: AuditedSetIssue) -> None:
    name, refs = SET_ISSUE_INFO[issue.issue_type]
    where = related_ids_text(issue)
    pdf.ensure(36)
    pdf.set_x(pdf.l_margin)
    pdf.set_font(F, "B", 9.4)
    pdf.set_text_color(*NAVY)
    pdf.cell(6, 4.6, f"{n}.")
    pdf.chip(issue.severity.value.upper(), _sev_key(issue.severity))
    if issue.fintech_compliance:
        pdf.badge("FINTECH COMPLIANCE", FINTECH_FILL)
    pdf.set_font(F, "B", 9.4)
    pdf.set_text_color(*TEXT)
    pdf.multi_cell(0, 4.6, f"{name}: {where}", align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    with pdf.indent(6):
        source = " · детерминированная проверка FinTech-профиля" if issue.source == "rule" else ""
        pdf.para(refs + source, size=7.4, color=MUTED)
        pdf.ln(1)
        label = f"{FINTECH_TAG} Суть:" if issue.fintech_compliance else "Суть:"
        pdf.labeled(label, fintech_title(issue.description), size=8.8,
                    label_color=FINTECH_FILL if issue.fintech_compliance else TEXT)
        if issue.quotes:
            pdf.small_label("Цитаты" + ("  (!) не все найдены дословно" if not issue.quotes_verified else ""), ACCENT)
            for q in issue.quotes:
                pdf.block(guillemets(q), size=8.6, style="I")
        pdf.labeled("Риск:", issue.risk, size=8.8, label_color=SEV_STYLE[_sev_key(issue.severity)][3])
        pdf.small_label("Рекомендация", FIX_BAR)
        pdf.block(issue.recommendation, bar=FIX_BAR, bg=FIX_BG, size=8.8)
    pdf.ln(1.5)


def _pdf_set(pdf: AuditPDF, run: AuditRun) -> None:
    pdf.section(4, "Кросс-аудит всего набора требований")
    if run.set_audit_error:
        pdf.block(f"Кросс-аудит модели не выполнен: {run.set_audit_error}", bar=SEV_STYLE["MAJOR"][0],
                  bg=SEV_STYLE["MAJOR"][2])
    if run.set_overall_comment:
        pdf.block(run.set_overall_comment, size=9.2, style="I")
    sections = distribute_set_issues(run)
    for sec in sections:
        pdf.subheading(sec.title)
        if not sec.issues:
            pdf.para("Не выявлено." if not run.set_audit_error else "Нет данных (кросс-аудит модели не выполнен).",
                     size=9, color=MUTED)
            continue
        for n, issue in enumerate(sec.issues, 1):
            _pdf_issue(pdf, n, issue)
    _pdf_fintech(pdf, run, sections)


def _pdf_fintech(pdf: AuditPDF, run: AuditRun, sections: list[SetSection]) -> None:
    pdf.subheading("4.6. FinTech & Banking Compliance")
    fp = run.fintech
    if fp is None or not fp.triggers:
        pdf.para("Финансовые и банковские триггеры в документе не найдены — профиль не применялся.", size=9, color=MUTED)
        return
    pdf.set_x(pdf.l_margin)
    pdf.badge("ТРАНЗАКЦИОННЫЙ ДОКУМЕНТ" if fp.is_fintech else "НЕТРАНЗАКЦИОННЫЙ ДОКУМЕНТ",
              FINTECH_FILL if fp.is_fintech else SEV_STYLE["N/A"][0])
    pdf.ln(6.5)
    pdf.labeled("Найденные триггеры:",
                "; ".join(f"{t.label} — {t.count} ({', '.join(t.examples[:3])})" for t in fp.triggers) + ".", size=8.6)
    pdf.ln(1)
    rows, keys = [], []
    for c in fp.controls:
        rows.append((c.title, control_status_label(c), control_basis(c)))
        keys.append("N/A" if not c.required else "PASS" if c.found else "CRITICAL")

    def style(ri: int, ci: int) -> FontFace | None:
        if ci == 0:
            return FontFace(emphasis="BOLD")
        if ci == 1:
            _, _, light, strong = SEV_STYLE[keys[ri]]
            return FontFace(emphasis="BOLD", color=strong, fill_color=light)
        return None

    pdf.data_table(("Банковский контроль", "Статус", "Основание"), rows, (52, 32, 94), size=8.2, style_for=style)
    pdf.para(STATUS_NOTE, size=7.6, color=MUTED)
    pdf.ln(1.5)
    refs = fintech_references(sections)
    if not refs:
        pdf.para("Дефекты FinTech-комплаенса не выявлены.", size=9, color=SEV_STYLE["PASS"][3], style="B")
        return
    pdf.small_label("Дефекты [FinTech Compliance] — размещены по смысловым подразделам выше", FINTECH_FILL)
    ref_rows = [(f"{code}, № {n}", issue.severity.value.upper(), SET_ISSUE_INFO[issue.issue_type][0],
                 fintech_title(issue.description)) for code, n, issue in refs]

    def ref_style(ri: int, ci: int) -> FontFace | None:
        if ci == 0:
            return FontFace(emphasis="BOLD", color=NAVY)
        if ci == 1:
            _, _, light, strong = SEV_STYLE[ref_rows[ri][1]]
            return FontFace(emphasis="BOLD", color=strong, fill_color=light)
        return None

    pdf.data_table(("Где в отчёте", "Критичность", "Тип", "Суть"), ref_rows, (24, 24, 36, 94), size=8.0,
                   style_for=ref_style)


def _pdf_summary(pdf: AuditPDF, run: AuditRun, roi: RoiReport) -> None:
    pdf.section(5, "Сводка и расчёт ROI")
    d = roi.defects
    pdf.para(f"Всего требований: {roi.requirements} · без дефектов (PASS): {d.passed} · с дефектами (FAIL): {d.failed}"
             + (f" · не проверено: {d.unchecked}" if d.unchecked else "") + ".", size=9.5, style="B")
    pdf.ln(2)
    sevs = (Severity.CRITICAL, Severity.MAJOR, Severity.MINOR)
    rows = [(s.value.upper(), str(d.req_level[s]), str(d.set_level[s]), str(d.by_severity[s])) for s in sevs]
    rows.append(("ИТОГО", str(sum(d.req_level.values())), str(sum(d.set_level.values())), str(d.total)))

    def style_counts(ri: int, ci: int) -> FontFace | None:
        if ri < len(sevs):
            _, _, light, strong = SEV_STYLE[_sev_key(sevs[ri])]
            if ci == 0:
                return FontFace(emphasis="BOLD", color=strong, fill_color=light)
            return FontFace(emphasis="BOLD") if ci == 3 else None
        return FontFace(emphasis="BOLD")

    pdf.data_table(("Уровень", "В формулировках", "В наборе", "Всего"), rows, (50, 45, 45, 38),
                   aligns=("LEFT", "RIGHT", "RIGHT", "RIGHT"), size=8.8, style_for=style_counts)

    pdf.subheading("5.1. Критичные дефекты: непроверяемые, противоречивые, неполные формулировки")
    cats = key_defect_categories(run)

    def cat_style(ri: int, ci: int) -> FontFace | None:
        if ci == 0:
            return FontFace(emphasis="BOLD")
        if ci == 1:
            key = "CRITICAL" if cats[ri].count else "PASS"
            _, _, light, strong = SEV_STYLE[key]
            return FontFace(emphasis="BOLD", color=strong, fill_color=light)
        return None

    pdf.data_table(("Категория", "Нарушений", "Где в документе"),
                   [(c.title, str(c.count), c.where) for c in cats], (62, 22, 94),
                   aligns=("LEFT", "CENTER", "LEFT"), size=8.4, style_for=cat_style)

    pdf.subheading("5.2. Дефекты-блокеры (уровень critical)")
    blockers: list[str] = []
    for item in run.requirements:
        for x in item.defects:
            if x.severity == Severity.CRITICAL:
                blockers.append(f"{item.requirement.req_id} (п. {item.requirement.doc_id}) · "
                                f"{criterion_label(x.criterion)}: {x.explanation.strip()}")
    for issue in run.set_issues:
        if issue.severity == Severity.CRITICAL:
            name, _ = SET_ISSUE_INFO[issue.issue_type]
            where = related_ids_text(issue)
            blockers.append(f"{name} ({where}): {issue.description.strip()}")
    if not blockers:
        pdf.para("Блокеров не обнаружено.", size=9, color=SEV_STYLE["PASS"][3], style="B")
    for b in blockers:
        pdf.ensure(10)
        pdf.set_x(pdf.l_margin)
        pdf.chip("CRITICAL", "CRITICAL")
        pdf.set_font(F, "", 8.8)
        pdf.multi_cell(0, 4.6, b, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1.2)

    pdf.subheading("5.3. Ручной аудит vs ИИ-агент")
    speed = f" (в {roi.speedup:,.0f} раз быстрее)".replace(",", " ") if roi.speedup else ""
    if roi.roi_multiple:
        roi_mult = f"×{roi.roi_multiple:,.0f}".replace(",", " ")
    elif roi.free_tier and roi.api_cost_usd == 0:
        roi_mult = "∞ — затраты на API $0.00 (бесплатный тариф Google AI Studio)"
    else:
        roi_mult = "—"
    if roi.free_tier and roi.api_cost_usd == 0:
        agent_cost = f"$0.00 (бесплатный тариф Google AI Studio; по платному тарифу — {fmt_usd(roi.list_price_usd)})"
    else:
        agent_cost = f"{fmt_usd(roi.api_cost_usd)} (токены API)"
    rows_cmp = [
        ("Время статического аудита",
         f"{fmt_hours(roi.manual_hours)} ({MANUAL_MINUTES_PER_REQUIREMENT:.0f} мин × {roi.requirements} треб.)",
         f"{roi.agent_seconds:.1f} с{speed}"),
        ("Стоимость аудита", f"{fmt_usd(roi.manual_cost_usd)} (ставка ${roi.analyst_rate:.0f}/ч)", agent_cost),
        ("Экономия времени ревью", "—", f"{fmt_hours(roi.review_hours_saved)} ({roi.review_time_saved_pct:.1f}%)"),
        ("Предотвращённые переделки (Cost of Defect Escalation)", "—",
         f"{roi.rework_hours_prevented:.0f} ч ≈ {fmt_usd(roi.rework_cost_prevented_usd)} (ставка команды ${roi.team_rate:.0f}/ч)"),
        ("Итого сэкономлено команде", "—", f"{roi.team_hours_saved:.1f} чел.-ч · ≈ {fmt_usd(roi.total_value_usd)}"),
        ("Окупаемость затрат на API", "—", roi_mult),
    ]

    def style_cmp(ri: int, ci: int) -> FontFace | None:
        if ci == 0:
            return FontFace(emphasis="BOLD", color=MUTED)
        if ci == 2:
            return FontFace(emphasis="BOLD", color=SEV_STYLE["PASS"][3])
        return None

    pdf.data_table(("Показатель", "Ручной аудит (системный аналитик)", "ИИ-агент"), rows_cmp, (52, 58, 68),
                   size=8.5, style_for=style_cmp)
    pdf.para(
        f"Допущения: ручной аудит — {MANUAL_MINUTES_PER_REQUIREMENT:.0f} мин на требование (~15 треб./ч, включая "
        f"кросс-проверку противоречий); каждый critical-дефект, пропущенный в разработку/тестирование, стоит "
        f"{REWORK_HOURS[Severity.CRITICAL]:.0f} ч работы разработчика и QA, major — {REWORK_HOURS[Severity.MAJOR]:.0f} ч; "
        "стоимость токенов — по платному тарифу провайдера с раздельной ценой cache hit / cache miss (Gemini: "
        "thinking-токены считаются выходом); при бесплатном тарифе Google AI Studio фактические затраты — $0.00. "
        "Ставки задаются переменными ANALYST_HOURLY_RATE_USD и TEAM_HOURLY_RATE_USD.",
        size=7.6, color=MUTED,
    )
    if roi.unknown_pricing_models:
        pdf.para(f"(!) Тариф не известен для: {', '.join(roi.unknown_pricing_models)} — использован базовый тариф провайдера.",
                 size=7.6, color=SEV_STYLE["MAJOR"][3])


def _pdf_decision(pdf: AuditPDF, run: AuditRun, decision: Decision) -> None:
    pdf.section(6, "Итоговый вердикт (Go / No-Go)")
    color = VERDICT_COLOR[decision.code]
    pdf.set_font(F, "", 9.5)
    head_lines = pdf.multi_cell(pdf.epw - 70, 4.8, decision.headline, dry_run=True, output=MethodReturnValue.LINES)
    h = max(24.0, 10 + len(head_lines) * 4.8)
    pdf.ensure(h + 4)
    y = pdf.get_y()
    pdf.set_fill_color(*color)
    pdf.rect(pdf.l_margin, y, pdf.epw, h, style="F", round_corners=True, corner_radius=2.5)
    pdf.set_text_color(*WHITE)
    pdf.set_font(F, "B", 7.5)
    pdf.set_xy(pdf.l_margin, y + 4)
    pdf.cell(62, 4, "ВЕРДИКТ", align="C")
    pdf.set_font(F, "B", 14 if decision.code == "GO_CONDITIONAL" else 22)
    pdf.set_xy(pdf.l_margin, y + 9)
    pdf.cell(62, 10, decision.label, align="C")
    pdf.set_draw_color(*WHITE)
    pdf.line(pdf.l_margin + 64, y + 4, pdf.l_margin + 64, y + h - 4)
    pdf.set_font(F, "B", 9.5)
    pdf.set_xy(pdf.l_margin + 68, y + (h - len(head_lines) * 4.8) / 2)
    pdf.multi_cell(pdf.epw - 72, 4.8, decision.headline, align="L")
    pdf.set_text_color(*TEXT)
    pdf.set_xy(pdf.l_margin, y + h + 4)
    pdf.labeled("Основания:", "; ".join(decision.reasons) + ".", size=9.2)

    pdf.subheading("Что исправить в первую очередь (Топ-5)")
    fixes = priority_fixes(run)
    if not fixes:
        pdf.para("Исправления не требуются.", size=9, color=SEV_STYLE["PASS"][3], style="B")
    for n, fix in enumerate(fixes, 1):
        pdf.ensure(26)
        pdf.set_x(pdf.l_margin)
        pdf.badge(str(n), NAVY, size=8, h=5)
        pdf.chip(fix.severity.value.upper(), _sev_key(fix.severity), h=5)
        pdf.set_font(F, "B", 9)
        pdf.multi_cell(0, 5, fix.title.strip(), align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        with pdf.indent(8):
            pdf.ln(0.8)
            pdf.small_label("Исправление", FIX_BAR)
            pdf.block(fix.action, bar=FIX_BAR, bg=FIX_BG, size=8.8)
        pdf.ln(1.5)

    if run.lint_counts:
        pdf.subheading("Приложение. Детерминированный пре-анализ (линтер)")
        pdf.para(f"Линтер обработал документ за {run.lint_ms:.1f} мс; флаги переданы модели как предварительные подсказки.",
                 size=8.4, color=MUTED)
        pdf.ln(1)
        pdf.data_table(("Категория маркеров", "Найдено"),
                       [(CATEGORY_RU.get(cat, cat), str(n)) for cat, n in run.lint_counts.items()], (150, 28),
                       aligns=("LEFT", "RIGHT"), size=8.4)


def build_pdf_report(run: AuditRun, path: Path) -> Path:
    """Строит PDF-отчёт из 6 разделов и сохраняет его в `path`."""
    fonts = find_fonts()
    logging.getLogger("fontTools").setLevel(logging.ERROR)  # служебные сообщения сабсеттера шрифтов
    roi = calculate_roi(run)
    decision = make_decision(run, roi)
    pdf = AuditPDF(fonts, run.document_name, run.started_at)
    pdf.add_page()
    _pdf_title(pdf, run)
    _pdf_passport(pdf, run, roi, decision)
    _pdf_requirements_table(pdf, run)
    _pdf_details(pdf, run)
    _pdf_set(pdf, run)
    _pdf_summary(pdf, run, roi)
    _pdf_decision(pdf, run, decision)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))
    return path


MARKDOWN_SUFFIXES = {".md", ".markdown"}


def write_report(run: AuditRun, path: Path) -> str:
    """Сохраняет отчёт в формате по расширению: .md/.markdown — Markdown, иначе PDF. Возвращает формат."""
    if path.suffix.lower() in MARKDOWN_SUFFIXES:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(build_report(run), encoding="utf-8")
        return "markdown"
    build_pdf_report(run, path)
    return "pdf"
