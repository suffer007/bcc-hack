"""Строгие Pydantic-схемы агента.

Два слоя:
1. Схемы ответа LLM (Structured Output) — то, что модель обязана вернуть строгим JSON.
   Gemini получает их нативно (`response_schema`), DeepSeek — как JSON Schema в системном промпте.
2. Доменные модели прогона — то, что собирает анализатор и читает генератор отчёта.

Ссылки на пункты стандартов хранятся здесь, детерминированно, а не генерируются
моделью: так в отчёт не попадут «галлюцинированные» номера пунктов.
"""

from __future__ import annotations

import copy
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Справочники
# ---------------------------------------------------------------------------


class Severity(str, Enum):
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"


SEVERITY_ORDER: dict[Severity, int] = {Severity.CRITICAL: 0, Severity.MAJOR: 1, Severity.MINOR: 2}

SEVERITY_LABEL_RU: dict[Severity, str] = {
    Severity.CRITICAL: "🔴 Critical",
    Severity.MAJOR: "🟠 Major",
    Severity.MINOR: "🟡 Minor",
}


class Criterion(str, Enum):
    """6 критериев качества отдельного требования."""

    UNAMBIGUITY = "UNAMBIGUITY"
    VERIFIABILITY = "VERIFIABILITY"
    SINGULARITY = "SINGULARITY"
    COMPLETENESS = "COMPLETENESS"
    FEASIBILITY = "FEASIBILITY"
    IMPLEMENTATION_FREE = "IMPLEMENTATION_FREE"


# code -> (короткий код в отчёте, русское название, ссылки на стандарты)
CRITERIA_INFO: dict[Criterion, tuple[str, str, str]] = {
    Criterion.UNAMBIGUITY: (
        "C1",
        "Однозначность",
        "ISO/IEC/IEEE 29148:2018 §5.2.5 (Unambiguous); IEEE 830-1998 §4.3.2",
    ),
    Criterion.VERIFIABILITY: (
        "C2",
        "Проверяемость / тестируемость",
        "ISO/IEC/IEEE 29148:2018 §5.2.5 (Verifiable); IEEE 830-1998 §4.3.6",
    ),
    Criterion.SINGULARITY: (
        "C3",
        "Атомарность / единичность",
        "ISO/IEC/IEEE 29148:2018 §5.2.5 (Singular); IEEE 830-1998 §4.3.7",
    ),
    Criterion.COMPLETENESS: (
        "C4",
        "Полнота",
        "ISO/IEC/IEEE 29148:2018 §5.2.5 (Complete); IEEE 830-1998 §4.3.3",
    ),
    Criterion.FEASIBILITY: (
        "C5",
        "Выполнимость",
        "ISO/IEC/IEEE 29148:2018 §5.2.5 (Feasible)",
    ),
    Criterion.IMPLEMENTATION_FREE: (
        "C6",
        "Независимость от реализации",
        "ISO/IEC/IEEE 29148:2018 §5.2.5 (Appropriate / implementation-free); IEEE 830-1998 §4.7",
    ),
}


class SetIssueType(str, Enum):
    """Системные дефекты набора требований."""

    CONTRADICTION = "CONTRADICTION"
    DUPLICATE = "DUPLICATE"
    GAP = "GAP"
    IMPOSED_DESIGN = "IMPOSED_DESIGN"
    TERMINOLOGY = "TERMINOLOGY"
    INFEASIBLE_SET = "INFEASIBLE_SET"


SET_ISSUE_INFO: dict[SetIssueType, tuple[str, str]] = {
    SetIssueType.CONTRADICTION: (
        "Противоречие",
        "ISO/IEC/IEEE 29148:2018 §5.2.6 (Consistent); IEEE 830-1998 §4.3.4",
    ),
    SetIssueType.DUPLICATE: (
        "Дублирование",
        "ISO/IEC/IEEE 29148:2018 §5.2.6 (Consistent); IEEE 830-1998 §4.3.7",
    ),
    SetIssueType.GAP: (
        "Пробел в сценариях",
        "ISO/IEC/IEEE 29148:2018 §5.2.6 (Complete); IEEE 830-1998 §4.3.3",
    ),
    SetIssueType.IMPOSED_DESIGN: (
        "Навязанное проектное решение",
        "ISO/IEC/IEEE 29148:2018 §5.2.5 (Appropriate); IEEE 830-1998 §4.7",
    ),
    SetIssueType.TERMINOLOGY: (
        "Несогласованная терминология",
        "ISO/IEC/IEEE 29148:2018 §5.2.6 (Comprehensible); IEEE 830-1998 §4.3.2",
    ),
    SetIssueType.INFEASIBLE_SET: (
        "Невыполнимость набора",
        "ISO/IEC/IEEE 29148:2018 §5.2.6 (Feasible)",
    ),
}


PAIRWISE_ISSUES = {SetIssueType.CONTRADICTION, SetIssueType.DUPLICATE}


def related_ids_text(issue, wrap: str = "") -> str:
    """«REQ-003 ↔ REQ-004» — для противоречий и дублей; «REQ-001, REQ-002» — для пробелов и прочего."""
    if not issue.related_req_ids:
        return "весь набор"
    sep = " ↔ " if issue.issue_type in PAIRWISE_ISSUES else ", "
    return sep.join(f"{wrap}{i}{wrap}" for i in issue.related_req_ids)


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


# ---------------------------------------------------------------------------
# Схемы ответа LLM (LLM -> агент)
# ---------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="ignore", use_enum_values=False)


class ExtractedRequirement(_Strict):
    doc_id: str = Field(
        description="Оригинальный идентификатор требования из документа (например «3.1.2», «FR-07»). "
        "Если идентификатора нет — строго «б/н»."
    )
    summary: str = Field(description="Краткая суть требования на русском, до 15 слов.")
    quote: str = Field(
        description="Точная дословная цитата требования из документа, без перефразирования и сокращений."
    )


class ExtractionResult(_Strict):
    requirements: list[ExtractedRequirement] = Field(
        description="Все требования документа в порядке их следования."
    )


class Defect(_Strict):
    criterion: Criterion = Field(description="Код нарушенного критерия.")
    severity: Severity = Field(
        description="critical — блокирует разработку/тестирование или ведёт к неверной реализации; "
        "major — высокий риск переделок/споров при приёмке; minor — стилистика, низкий риск."
    )
    quote: str = Field(description="Точный дословный фрагмент текста требования, в котором найден дефект.")
    explanation: str = Field(
        description="Конкретный риск: что именно пойдёт не так в разработке/тестировании/приёмке. Без общих фраз."
    )
    recommendation: str = Field(
        description="Готовая исправленная формулировка требования (или фрагмента), которую можно вставить в документ. "
        "Неизвестные значения — маркером [ТРЕБУЕТСЯ УТОЧНЕНИЕ: что уточнить, предлагаемое значение]."
    )
    qa_scenario: str = Field(
        default="",
        description="Обязательно для VERIFIABILITY и для всех critical/major: Gherkin-сценарий из 3–5 строк "
        "(Given / When / Then, каждая с новой строки), показывающий, на каком шаге тестировщик упрётся в тупик "
        "при написании автотеста по ИСХОДНОЙ формулировке; тупик пометь «[тупик: причина]». Для minor — пусто.",
    )


class RequirementAudit(_Strict):
    req_id: str = Field(description="ID требования в отчёте, например «REQ-003».")
    verdict: Verdict = Field(description="PASS — дефектов нет; FAIL — есть хотя бы один дефект.")
    defects: list[Defect] = Field(default_factory=list, description="Список дефектов (пустой при PASS).")
    improved_requirement: str = Field(
        default="",
        description="Полная исправленная формулировка требования с учётом всех дефектов. Пусто при PASS.",
    )


class BatchAuditResult(_Strict):
    audits: list[RequirementAudit] = Field(description="Ровно по одной записи на каждое требование батча.")


class SetIssue(_Strict):
    issue_type: SetIssueType = Field(description="Тип системного дефекта набора требований.")
    severity: Severity
    related_req_ids: list[str] = Field(
        default_factory=list,
        description="ID затронутых требований (REQ-xxx). Для противоречий и дублей — минимум два ID. "
        "Для пробелов — ближайшие по смыслу требования или пустой список.",
    )
    quotes: list[str] = Field(
        default_factory=list, description="Точные цитаты из документа, подтверждающие дефект."
    )
    description: str = Field(description="Суть дефекта: что именно противоречит / дублируется / отсутствует.")
    risk: str = Field(description="Конкретный риск для разработки, тестирования, безопасности или бизнеса.")
    recommendation: str = Field(description="Готовая формулировка нового или исправленного требования.")
    fintech_compliance: bool = Field(
        default=False,
        description="true — дефект банковского/FinTech-комплаенса (платежи, ПДн, PCI DSS, идемпотентность, "
        "округление, маскирование, аудит-лог, таймауты/откаты).",
    )


class CrossAuditResult(_Strict):
    issues: list[SetIssue] = Field(default_factory=list)
    overall_comment: str = Field(
        default="", description="2–4 предложения: общая оценка зрелости спецификации как набора."
    )


# ---------------------------------------------------------------------------
# Компактная JSON Schema (для провайдеров без нативного Structured Output)
# ---------------------------------------------------------------------------


def _inline_refs(node: Any, defs: dict[str, Any]) -> Any:
    """Раскрывает $ref и убирает служебные `title`, не трогая имена свойств."""
    if isinstance(node, list):
        return [_inline_refs(item, defs) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        name = node["$ref"].split("/")[-1]
        resolved = _inline_refs(copy.deepcopy(defs[name]), defs)
        extra = {k: v for k, v in node.items() if k != "$ref"}
        if extra:
            resolved = {**resolved, **_inline_refs(extra, defs)}
        return resolved
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in ("title", "$defs"):
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {prop: _inline_refs(schema, defs) for prop, schema in value.items()}
        else:
            out[key] = _inline_refs(value, defs)
    return out


def tool_input_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    raw = model_cls.model_json_schema()
    return _inline_refs(raw, raw.get("$defs", {}))


# ---------------------------------------------------------------------------
# Доменные модели прогона
# ---------------------------------------------------------------------------


class LintFlag(BaseModel):
    marker: str
    category: str
    criterion: Criterion
    fragment: str
    hint: str


class Requirement(BaseModel):
    req_id: str
    doc_id: str
    summary: str
    quote: str
    quote_verified: bool = True
    lint_flags: list[LintFlag] = Field(default_factory=list)


class AuditedDefect(Defect):
    quote_verified: bool = True


class AuditedRequirement(BaseModel):
    requirement: Requirement
    verdict: Verdict | None = None  # None — не удалось проверить (ошибка API)
    defects: list[AuditedDefect] = Field(default_factory=list)
    improved_requirement: str = ""
    error: str | None = None


class AuditedSetIssue(SetIssue):
    quotes_verified: bool = True
    source: str = "llm"  # "llm" — кросс-аудит модели; "rule" — детерминированная проверка FinTech-профиля


class FintechTrigger(BaseModel):
    category: str  # payments | transfers | balance | fees | cards | pdn | auth | api
    label: str
    count: int
    examples: list[str] = Field(default_factory=list)


class FintechControl(BaseModel):
    key: str  # idempotency | rounding | masking | audit_log | timeout_rollback
    title: str
    required: bool  # нужен ли контроль при найденных триггерах
    found: bool  # найдены ли требования к контролю в документе
    evidence: str = ""  # фрагмент документа, подтверждающий наличие
    reason: str = ""  # почему контроль обязателен (какие триггеры)
    related_req_ids: list[str] = Field(default_factory=list)


class FintechProfile(BaseModel):
    is_fintech: bool = False
    triggers: list[FintechTrigger] = Field(default_factory=list)
    controls: list[FintechControl] = Field(default_factory=list)

    @property
    def gaps(self) -> list[FintechControl]:
        return [c for c in self.controls if c.required and not c.found]


class ModelUsage(BaseModel):
    model: str
    provider: str = ""
    calls: int = 0
    input_tokens: int = 0  # вход без кэша (cache miss)
    output_tokens: int = 0  # выход, включая токены рассуждений
    cache_read_input_tokens: int = 0  # вход из кэша (cache hit)

    @property
    def total_input(self) -> int:
        return self.input_tokens + self.cache_read_input_tokens


class AuditRun(BaseModel):
    document_name: str
    document_chars: int
    started_at: str
    provider: str = ""
    provider_label: str = ""
    main_model: str
    fast_model: str
    cross_model: str = ""  # модель, фактически выполнившая этап 3 (с учётом фолбэка), «модель (провайдер)»
    agent_version: str
    concurrency: int = 0
    elapsed_seconds: float = 0.0
    stage_seconds: dict[str, float] = Field(default_factory=dict)
    lint_ms: float = 0.0
    lint_counts: dict[str, int] = Field(default_factory=dict)
    requirements: list[AuditedRequirement] = Field(default_factory=list)
    set_issues: list[AuditedSetIssue] = Field(default_factory=list)
    set_overall_comment: str = ""
    set_audit_error: str | None = None
    fintech: FintechProfile | None = None
    usage: list[ModelUsage] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
