"""Экспорт исправленного черновика ТЗ (`--fix-output fixed_requirements.md`).

Строится ТОЛЬКО из данных основного прогона (нарезанные требования + improved_requirement / recommendation
из дефектов + рекомендации кросс-аудита) — без повторного анализа и без вызовов LLM.

Неизвестные метрики, сроки и пороги помечаются маркером `[ТРЕБУЕТСЯ УТОЧНЕНИЕ: …]`:
  1) маркеры, которые модель уже вставила в рекомендации (правило промпта);
  2) детерминированная дострахова: линтер проверяет новую формулировку и вставляет маркер сразу после
     оставшихся размытых слов («быстро», «при необходимости», «и т.д.», нет числовой метрики …).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from linter import escape_md_dollars, fix_nested_guillemets, lint_text
from schemas import (
    CRITERIA_INFO,
    SET_ISSUE_INFO,
    SEVERITY_ORDER,
    AuditedRequirement,
    AuditRun,
    SetIssueType,
    Verdict,
    related_ids_text,
)

MARKER = "ТРЕБУЕТСЯ УТОЧНЕНИЕ"
MARKER_RE = re.compile(r"\[(?:ТРЕБУЕТСЯ УТОЧНЕНИЕ|согласовать с заказчиком)[^\]]*\]", re.IGNORECASE)
LEGACY_RE = re.compile(r"\[согласовать с заказчиком\]", re.IGNORECASE)

# Категории линтера, которые означают «метрика/условие всё ещё не определены»
UNRESOLVED: dict[str, str] = {
    "vague": "заменить «{m}» измеримым критерием (число, единица, условие измерения)",
    "no_metric": "числовая метрика / SLA для «{m}»",
    "vague_condition": "явный триггер вместо «{m}»",
    "open_list": "исчерпывающий перечень вместо «{m}»",
    "hedge": "исключения из правила «{m}»",
    "weak_modal": "обязательность требования («{m}»)",
    "and_or": "логика «{m}» (И или ИЛИ)",
}

NEW_REQUIREMENT_TYPES = {SetIssueType.GAP}


@dataclass
class FixStats:
    total: int = 0
    rewritten: int = 0
    unchanged: int = 0
    unchecked: int = 0
    new_requirements: int = 0
    decisions: int = 0
    markers: int = 0


def _marker_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in MARKER_RE.finditer(text)]


def _find_outside_markers(text: str, needle: str) -> int:
    spans = _marker_spans(text)
    start = 0
    while True:
        pos = text.find(needle, start)
        if pos < 0:
            return -1
        if not any(a <= pos < b for a, b in spans):
            return pos
        start = pos + 1


def clarify(text: str) -> str:
    """Нормализует маркеры и вставляет `[ТРЕБУЕТСЯ УТОЧНЕНИЕ: …]` после оставшихся размытых формулировок."""
    text = LEGACY_RE.sub(f"[{MARKER}: согласовать значение с заказчиком]", " ".join(text.split()))
    flags = [f for f in lint_text(MARKER_RE.sub(" ", text)) if f.category in UNRESOLVED]
    seen: set[str] = set()
    for f in flags:
        key = f.marker.lower()
        if key in seen:
            continue
        seen.add(key)
        pos = _find_outside_markers(text, f.marker)
        if pos < 0:
            continue
        end = pos + len(f.marker)
        tag = f" [{MARKER}: {UNRESOLVED[f.category].format(m=f.marker)}]"
        text = text[:end] + tag + text[end:]
    return text


def _heading(item: AuditedRequirement) -> str:
    r = item.requirement
    return f"{r.doc_id} · {r.req_id}" if r.doc_id and r.doc_id != "б/н" else f"{r.req_id} (б/н)"


def _criteria_codes(item: AuditedRequirement) -> str:
    codes = sorted({CRITERIA_INFO[d.criterion][0] for d in item.defects})
    return ", ".join(codes)


def _rewrite(item: AuditedRequirement) -> str:
    r = item.requirement
    if item.verdict is None:
        return f"{r.quote} [{MARKER}: требование не проверено агентом ({item.error or 'ошибка API'}) — повторите аудит]"
    if item.verdict == Verdict.PASS:
        return r.quote
    if item.improved_requirement.strip():
        return clarify(item.improved_requirement)
    if len(item.defects) == 1:
        return clarify(item.defects[0].recommendation)
    notes = " ".join(f"[{MARKER}: {CRITERIA_INFO[d.criterion][1]} — {d.recommendation.strip()}]" for d in item.defects)
    return f"{r.quote} {notes}"


def build_fixed_draft(run: AuditRun) -> tuple[str, FixStats]:
    stats = FixStats(total=len(run.requirements))
    contradicted: dict[str, list[str]] = {}
    decisions = sorted((i for i in run.set_issues if i.issue_type not in NEW_REQUIREMENT_TYPES),
                       key=lambda i: SEVERITY_ORDER[i.severity])
    for n, issue in enumerate(decisions, 1):
        for rid in issue.related_req_ids:
            contradicted.setdefault(rid, []).append(f"D-{n:02d}")

    body: list[str] = ["## 1. Требования", ""]
    changes: list[str] = []
    for item in run.requirements:
        r = item.requirement
        text = _rewrite(item)
        if item.verdict is None:
            stats.unchecked += 1
            status = "не проверено агентом"
        elif item.verdict == Verdict.PASS:
            stats.unchanged += 1
            status = "без изменений (PASS)"
        else:
            stats.rewritten += 1
            status = f"переформулировано по ISO 29148 (нарушенные критерии: {_criteria_codes(item)})"
        body += [f"### {_heading(item)}", "", text, ""]
        meta = f"_Статус: {status}._"
        if r.req_id in contradicted:
            meta += f" _Затронуто решениями {', '.join(contradicted[r.req_id])} — см. раздел 3._"
        body += [meta, ""]
        if item.verdict == Verdict.FAIL:
            changes.append(f"| {r.req_id} | {_cell(r.quote)} | {_cell(text)} |")

    new_reqs = sorted((i for i in run.set_issues if i.issue_type in NEW_REQUIREMENT_TYPES),
                      key=lambda i: (not i.fintech_compliance, SEVERITY_ORDER[i.severity]))
    body += ["## 2. Новые требования по результатам кросс-аудита", ""]
    if not new_reqs:
        body += ["Новых требований не предложено.", ""]
    for n, issue in enumerate(new_reqs, 1):
        stats.new_requirements += 1
        tag = "[FinTech Compliance] " if issue.fintech_compliance else ""
        title = " ".join(issue.description.replace("[FinTech Compliance]", "").split())
        title = title.split(". ")[0].rstrip(".")
        basis = f"{SET_ISSUE_INFO[issue.issue_type][0]}, {issue.severity.value}"
        if issue.related_req_ids:
            basis += f", связано с {', '.join(issue.related_req_ids)}"
        body += [f"### NEW-{n:02d} · {tag}{title}", "", clarify(issue.recommendation), "",
                 f"_Основание: {basis}._", ""]

    body += ["## 3. Решения, требующие подтверждения заказчиком", ""]
    if not decisions:
        body += ["Противоречий, дублей и архитектурных перекосов не выявлено.", ""]
    for n, issue in enumerate(decisions, 1):
        stats.decisions += 1
        name = SET_ISSUE_INFO[issue.issue_type][0]
        where = related_ids_text(issue)
        body += [f"### D-{n:02d} · {name}: {where}", "", f"**Проблема:** {' '.join(issue.description.split())}", "",
                 f"**Предлагаемое решение:** {clarify(issue.recommendation)} "
                 f"[{MARKER}: подтвердить решение с заказчиком]", ""]

    # Сводная таблица «Было → Стало» по всем FAIL-требованиям — в начале документа
    summary = ["## Сводка изменений: было → стало", ""]
    if changes:
        summary += ["| ID | Исходная цитата | Исправленная формулировка по ISO 29148 |", "|---|---|---|", *changes, ""]
    else:
        summary += ["Требований со статусом FAIL нет — исправления не требуются.", ""]

    stats.markers = len(MARKER_RE.findall("\n".join(body)))
    header = [
        f"# Исправленный черновик ТЗ: {run.document_name}",
        "",
        f"> Сформирован ИИ-агентом аудита требований (версия {run.agent_version}, {run.started_at}) "
        "по ISO/IEC/IEEE 29148:2018 из результатов основного прогона, без повторного анализа.",
        f"> Маркеры `[{MARKER}: …]` отмечают места, где нужны решения заказчика: метрики, сроки, пороги, выбор "
        "между противоречащими пунктами. Черновик требует проверки ответственным аналитиком.",
        "",
        f"**Сводка:** требований — {stats.total} · переформулировано — {stats.rewritten} · без изменений — "
        f"{stats.unchanged} · не проверено — {stats.unchecked} · новых требований — {stats.new_requirements} · "
        f"решений к подтверждению — {stats.decisions} · маркеров уточнения — {stats.markers}.",
        "",
    ]
    text = "\n".join(fix_nested_guillemets(line) for line in header + summary + body).rstrip()
    return escape_md_dollars(text) + "\n", stats


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|") or "—"


def write_fixed_draft(run: AuditRun, path: Path) -> FixStats:
    content, stats = build_fixed_draft(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return stats
