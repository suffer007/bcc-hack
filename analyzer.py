"""Асинхронный 3-этапный движок аудита требований (провайдеры: Google Gemini, DeepSeek).

Пайплайн:
    0. (DeepSeek, параллельно с этапом 1) прогрев дискового кэша префикса «system + документ».
    1. Быстрая нарезка документа на требования (строгий JSON по Pydantic-схеме).
       Большие документы режутся на фрагменты по границам абзацев и обрабатываются параллельно.
    2. Параллельный батч-аудит требований по 6 критериям (asyncio.gather + Semaphore:
       2 для бесплатного тарифа Gemini, 5 для DeepSeek).
    3. Кросс-аудит всего набора (противоречия, дубли, пробелы, навязанный дизайн) — стартует
       первым и выполняется одновременно с батчами этапа 2.

Этапы 2 и 3 используют одинаковый системный префикс (промпт + документ), поэтому провайдер
кэширует его автоматически: неявный кэш Gemini 2.5+ и дисковый кэш DeepSeek.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from linter import CONTROL_BY_KEY, fintech_profile, format_flags_for_prompt, guillemets, lint_document, lint_text
from llm_providers import LLMAuthError, LLMError, LLMProvider, Role, TokenUsage, schema_prompt
from schemas import (
    CRITERIA_INFO,
    AuditedDefect,
    Criterion,
    FintechProfile,
    SetIssueType,
    Severity,
    AuditedRequirement,
    AuditedSetIssue,
    AuditRun,
    BatchAuditResult,
    CrossAuditResult,
    ExtractionResult,
    ModelUsage,
    Requirement,
    Verdict,
)

MAX_DOCUMENT_CHARS = 450_000  # ~150K токенов: больше — делите документ по разделам


def _short(exc: BaseException, limit: int = 160) -> str:
    text = " ".join(str(exc).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"

T = TypeVar("T", bound=BaseModel)


class AnalyzerError(RuntimeError):
    pass


class TruncatedResponseError(AnalyzerError):
    """Ответ модели обрезан по лимиту выходных токенов."""


class ProgressSink(Protocol):
    def start(self, key: str, description: str, total: int | None = None) -> None: ...
    def advance(self, key: str, step: int = 1) -> None: ...
    def finish(self, key: str, description: str | None = None) -> None: ...


class NullProgress:
    def start(self, key: str, description: str, total: int | None = None) -> None:
        pass

    def advance(self, key: str, step: int = 1) -> None:
        pass

    def finish(self, key: str, description: str | None = None) -> None:
        pass


# ---------------------------------------------------------------------------
# Промпты (статичны — это важно для кэша префикса)
# ---------------------------------------------------------------------------

EXTRACT_SYSTEM = """Ты — системный аналитик. Твоя задача — точная нарезка документа-спецификации на требования.

Правила:
1. Извлеки ВСЕ требования: функциональные, нефункциональные (производительность, безопасность, доступность), ограничения, бизнес-правила, требования к интеграциям и данным.
2. Не извлекай заголовки, оглавление, глоссарий, вводный текст, цели проекта и пояснения, если они не формулируют обязательство системы/участника.
3. Одна запись = одно требование в том виде, как его сформулировал автор (пункт списка или отдельное предложение-обязательство). Если в одном абзаце несколько самостоятельных пронумерованных требований — раздели их. НЕ дроби одно предложение по союзу «и»: проверка атомарности выполняется отдельно.
4. doc_id — оригинальный номер пункта/идентификатор из документа (например «4.2.1», «FR-12», «НФТ-3»). Если номера нет — строго «б/н».
5. quote — ДОСЛОВНАЯ цитата из документа: те же слова, тот же порядок, без исправления опечаток и без сокращений.
6. summary — краткая суть на русском языке, до 15 слов.
7. Сохраняй порядок следования требований в документе.

Формат ответа: один JSON-объект ExtractionResult вида {"requirements": [{"doc_id": ..., "summary": ..., "quote": ...}]} — без markdown и без пояснений."""

CRITERIA_BLOCK = "\n".join(
    f"- {crit.value} ({code}, «{name}», {refs})" for crit, (code, name, refs) in CRITERIA_INFO.items()
)

AUDIT_SYSTEM = f"""Ты — ведущий системный аналитик и аудитор требований банковских и финтех-систем. Ты проводишь статический аудит спецификации требований строго по ISO/IEC/IEEE 29148:2018 (п. 5.2.5 — характеристики отдельного требования, п. 5.2.6 — характеристики набора) и IEEE Std 830-1998 (п. 4.3 — характеристики качественной SRS).

## Критерии проверки отдельного требования
{CRITERIA_BLOCK}

Пояснения к критериям:
- UNAMBIGUITY — у требования ровно одна трактовка. Нарушения: субъективные слова («быстро», «удобно», «оптимально», «корректно»), «и/или», неопределённые местоимения, оговорки «как правило», неопределённые термины.
- VERIFIABILITY — существует конечный объективный тест с критерием прохождения. Нарушения: нет числовой метрики/SLA/порога, «по возможности», «при необходимости», слабая модальность.
- SINGULARITY — требование выражает одну потребность/одну возможность. Нарушения: несколько обязательств через «и», «а также», перечисление разнородных функций, смешение функционального и нефункционального.
- COMPLETENESS — требование самодостаточно: указан субъект действия, условия/триггер, входные данные, ожидаемый результат, обработка ошибочных/граничных ситуаций, открытые перечисления («и т.д.») отсутствуют.
- FEASIBILITY — реализуемо в разумных технических, временных и регуляторных рамках. Нарушения: «100% доступность», «любые объёмы», «мгновенно», противоречие законам физики/регуляторике.
- IMPLEMENTATION_FREE — описывает ЧТО нужно бизнесу, а не КАК реализовать. Нарушения: навязанные технологии, СУБД, фреймворки, вендоры, конкретные UI-элементы/архитектура без обоснования ограничением.

## Шкала критичности
- critical — дефект делает требование нереализуемым или непроверяемым, ведёт к неверной реализации, уязвимости безопасности, нарушению регуляторики или блокирует приёмку.
- major — высокий риск переделок, споров при приёмке, разной трактовки командой разработки и QA.
- minor — стилистика и мелкие неточности с низким риском.

## Железные правила (нарушение = брак отчёта)
1. Никаких общих фраз вида «требование следует уточнить» или «нужно больше деталей». Каждый дефект — конкретный.
2. quote — ДОСЛОВНЫЙ фрагмент текста требования, в котором найден дефект (копируй символ в символ из документа).
3. explanation — конкретный риск: что именно пойдёт не так (кто ошибётся, какой тест невозможно написать, какой инцидент возможен).
4. recommendation и improved_requirement — готовая исправленная формулировка по ISO 29148 («<Субъект> должен <действие> <объект> <условие/метрика>»), которую аналитик может вставить в документ без доработки. Если точное значение метрики неизвестно, вставь на его место маркер «[ТРЕБУЕТСЯ УТОЧНЕНИЕ: что уточнить, предлагается <разумное значение для банковской системы>]».
5. Один дефект — один критерий. Если фрагмент нарушает два критерия, создай два дефекта.
6. Не выдумывай дефекты: если требование соответствует всем 6 критериям — verdict PASS и пустой список дефектов.
7. Подсказки детерминированного линтера — предварительные флаги, а не истина: подтверди их дефектом или проигнорируй, если в контексте они не являются нарушением.
8. Все тексты — строго на русском языке (ключевые слова Gherkin — Given / When / Then / And — на английском).
9. Ответ — строго один JSON-объект по указанной в задаче схеме, без markdown-обёртки и пояснений.
10. qa_scenario — доказательство непроверяемости: для каждого дефекта VERIFIABILITY и для всех critical/major дефектов напиши Gherkin-сценарий из 3–5 строк (каждая с новой строки) по ИСХОДНОЙ формулировке и покажи шаг, на котором тестировщик упирается в тупик, пометкой «[тупик: причина]». Пример:
Given клиент инициирует перевод между картами
When система обрабатывает перевод
Then перевод выполнен «быстро» [тупик: нет порога времени — ожидаемый результат assert не задать]"""

BATCH_INSTRUCTION = """Проведи детальный аудит каждого требования из батча ниже по всем 6 критериям (UNAMBIGUITY, VERIFIABILITY, SINGULARITY, COMPLETENESS, FEASIBILITY, IMPLEMENTATION_FREE). Учитывай контекст всего документа (определения терминов, соседние разделы), но дефекты фиксируй только для требований этого батча.

<requirements_batch>
{items}
</requirements_batch>

Верни JSON-объект по схеме BatchAuditResult: ровно {count} записей audits с req_id: {ids}."""

CROSS_INSTRUCTION = """Проведи кросс-аудит ВСЕГО набора требований как системы по ISO/IEC/IEEE 29148:2018 п. 5.2.6 и IEEE Std 830-1998 п. 4.3. Отдельные формулировки НЕ проверяй — это делается параллельно. Ищи только системные дефекты набора:

1. CONTRADICTION — два и более требования не могут быть выполнены одновременно (разные значения одного параметра, взаимоисключающие правила, конфликт ролей/прав). Обязательно укажи пару (или группу) REQ-ID.
2. DUPLICATE — одно и то же требование изложено повторно (полностью или частично) — укажи все REQ-ID.
3. GAP — критические пробелы: нет обработки ошибок и отказов внешних систем, нет граничных условий и лимитов, нет ролевой модели и разграничения доступа, нет требований к аутентификации/аудиту действий/защите персональных и платёжных данных, нет сценариев отмены/повтора/таймаутов, нет требований к логированию и мониторингу, не определены нефункциональные требования, если они очевидно необходимы для банковской системы.
4. IMPOSED_DESIGN — архитектурные перекосы: набор диктует конкретные технологии/вендоров/архитектуру вместо бизнес-потребностей, или проектные решения противоречат друг другу.
5. TERMINOLOGY — один и тот же объект назван по-разному или термин используется в разных значениях, что ведёт к разной трактовке.
6. INFEASIBLE_SET — набор в целом невыполним (суммарные ограничения несовместимы).

Если в документе есть API, обязательно проверь согласованность API-контракта с бизнес-частью — такие дефекты относятся к CONTRADICTION или GAP уровня critical/major:
- для каждой операции, которую требуют бизнес-часть или UI (чтение, сохранение, отображение данных), описан метод API; если метода нет (например, нечем прочитать данные, которые показывает экран) — это GAP;
- HTTP-метод соответствует семантике: GET не изменяет состояние;
- коды ответа согласованы с телом: ошибка не возвращается с кодом успеха, один и тот же случай не описан разными кодами;
- тип и единица измерения одного поля совпадают в запросе, ответе и хранилище.

Пиши сжато, каждое поле — 1–2 конкретных предложения:
- description — суть дефекта со ссылкой на REQ-ID (что именно противоречит / отсутствует);
- risk — что конкретно сломается в разработке, тестировании или эксплуатации;
- recommendation — готовая формулировка исправленного или нового требования.
Не переписывай цитаты документа в эти поля — место дефекта задаётся через related_req_ids. Не дублируй дефекты отдельных формулировок (размытые слова в одном пункте — не системный дефект).

Перечень извлечённых требований (используй эти REQ-ID в related_req_ids):
<requirements>
{items}
</requirements>

ОГРАНИЧЕНИЕ ОБЪЁМА: верни 10–12 самых критичных системных дефектов, не больше 12. Порядок отбора: сначала все CONTRADICTION уровня critical и major, затем GAP и остальные типы по убыванию критичности; minor — только если остаётся место. quotes=[] всегда, когда указаны related_req_ids (цитаты подставляются автоматически по ID); quotes заполняй только для дефекта, который нельзя привязать к конкретному REQ-ID.

FinTech & Banking Compliance (результат детерминированного профиля документа):
{fintech}
Для банковских/комплаенс-дефектов (платежи, ПДн, PCI DSS, идемпотентность, округление, маскирование, аудит-лог, таймауты/откаты, лимиты, антифрод) ставь fintech_compliance=true. Пробелы, уже зафиксированные детерминированной проверкой, НЕ дублируй.

Верни JSON-объект по схеме CrossAuditResult."""


def fintech_prompt_block(profile: FintechProfile | None) -> str:
    if profile is None or not profile.triggers:
        return "финансовые/банковские триггеры в документе не найдены."
    triggers = "; ".join(f"{t.label} ({t.count})" for t in profile.triggers)
    gaps = [c.title for c in profile.gaps]
    found = [c.title for c in profile.controls if c.required and c.found]
    lines = [f"- найденные триггеры: {triggers}",
             f"- документ транзакционный: {'да' if profile.is_fintech else 'нет'}"]
    if found:
        lines.append(f"- ключевые слова упомянуты в тексте (проверь корректность и полноту самих требований): "
                     f"{'; '.join(found)}")
    if gaps:
        lines.append(f"- уже зафиксированные пробелы (не дублировать): {'; '.join(gaps)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

_WS = re.compile(r"\s+")
_QUOTES = str.maketrans({"«": '"', "»": '"', "“": '"', "”": '"', "„": '"', "’": "'", "‘": "'", "—": "-", "–": "-", "ё": "е", "Ё": "Е"})
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _norm(text: str) -> str:
    return _WS.sub(" ", text.translate(_QUOTES)).strip().lower()


def quote_in(quote: str, haystack_norm: str) -> bool:
    q = _norm(quote).strip(" .…\"'")
    if not q:
        return False
    if q in haystack_norm:
        return True
    # допускаем сокращение цитаты моделью через «…»
    parts = [p.strip(" .\"'") for p in re.split(r"…|\.\.\.", q) if len(p.strip()) >= 8]
    return bool(parts) and all(p in haystack_norm for p in parts)


def parse_json(text: str) -> Any:
    return json.loads(_FENCE.sub("", text.strip()))


def split_into_chunks(text: str, limit: int) -> list[str]:
    """Режет текст по границам абзацев, не разрывая абзац."""
    if len(text) <= limit:
        return [text]
    paragraphs = re.split(r"\n\s*\n", text)
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for para in paragraphs:
        if size + len(para) > limit and current:
            chunks.append("\n\n".join(current))
            current, size = [], 0
        current.append(para)
        size += len(para) + 2
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def make_batches(items: list[Any], target: int) -> list[list[Any]]:
    """Сбалансированные батчи не больше target+1 (по умолчанию 6 → батчи по 5–7)."""
    if not items:
        return []
    n_batches = max(1, math.ceil(len(items) / (target + 1)))
    size = math.ceil(len(items) / n_batches)
    return [items[i: i + size] for i in range(0, len(items), size)]


def needs_qa_scenario(criterion: Criterion, severity: Severity) -> bool:
    return criterion == Criterion.VERIFIABILITY or severity in (Severity.CRITICAL, Severity.MAJOR)


def fallback_qa_scenario(req: Requirement, quote: str, explanation: str) -> str:
    """Детерминированный Gherkin-сценарий, если модель его не вернула (без лишних вызовов LLM)."""
    reason = " ".join(explanation.split())
    if len(reason) > 160:
        reason = reason[:157].rstrip() + "…"
    return (
        f"Given требование {req.req_id} (п. {req.doc_id}) взято в работу QA\n"
        f"When тестировщик пишет автотест на фрагмент {guillemets(quote)}\n"
        f"Then ожидаемый результат не формализуется [тупик: {reason}]"
    )


def fintech_gap_issues(profile: FintechProfile, quotes_by_id: dict[str, str]) -> list[AuditedSetIssue]:
    """Пробелы FinTech-профиля -> системные дефекты набора с пометкой [FinTech Compliance]."""
    issues: list[AuditedSetIssue] = []
    for ctrl in profile.gaps:
        spec = CONTROL_BY_KEY[ctrl.key]
        issues.append(AuditedSetIssue(
            issue_type=SetIssueType.GAP,
            severity=Severity(spec.severity),
            related_req_ids=ctrl.related_req_ids[:6],
            quotes=[quotes_by_id[r] for r in ctrl.related_req_ids[:2] if r in quotes_by_id],
            description=f"[FinTech Compliance] {spec.description} Основание: в документе есть {ctrl.reason}, "
                        f"но требования к контролю «{ctrl.title}» в тексте не упомянуты.",
            risk=spec.risk,
            recommendation=spec.recommendation,
            fintech_compliance=True,
            source="rule",
        ))
    return issues


def _now_with_offset() -> str:
    now = datetime.now().astimezone()
    offset = now.strftime("%z")  # +0500
    return now.strftime("%Y-%m-%d %H:%M:%S") + (f" (UTC{offset[:3]}:{offset[3:]})" if offset else "")


@dataclass
class UsageTracker:
    provider: str
    by_model: dict[str, ModelUsage] = field(default_factory=dict)

    def record(self, model: str, usage: TokenUsage | None, provider_name: str | None = None) -> None:
        if usage is None:
            return
        prov = provider_name or self.provider
        entry = self.by_model.setdefault(model, ModelUsage(model=model, provider=prov))
        entry.calls += 1
        entry.input_tokens += usage.input_tokens
        entry.output_tokens += usage.output_tokens
        entry.cache_read_input_tokens += usage.cache_read_tokens


# ---------------------------------------------------------------------------
# Движок
# ---------------------------------------------------------------------------


class RequirementsAnalyzer:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        main_model: str,
        fast_model: str | None = None,
        cross_provider: LLMProvider | None = None,
        cross_model: str | None = None,
        batch_size: int = 6,
        concurrency: int | None = None,
        prewarm_cache: bool = True,
        progress: ProgressSink | None = None,
    ) -> None:
        self.provider = provider
        self.main_model = main_model
        self.fast_model = fast_model or main_model
        self.cross_provider = cross_provider or provider
        self.cross_model = cross_model or main_model
        self.batch_size = max(1, batch_size)
        self.concurrency = max(1, concurrency or provider.default_concurrency)
        self.semaphore = asyncio.Semaphore(self.concurrency)
        self.cross_semaphore = (
            self.semaphore
            if self.cross_provider is provider
            else asyncio.Semaphore(self.cross_provider.default_concurrency)
        )
        self.prewarm_cache = prewarm_cache
        self.progress = progress or NullProgress()
        self.usage = UsageTracker(provider=provider.name)
        self.notes: list[str] = []
        self.self_corrections = 0
        self.batch_splits = 0
        self.qa_fallbacks = 0
        self.cross_model_used = ""
        self.fintech: FintechProfile | None = None

    # ----------------------------- низкий уровень -----------------------------

    async def _call_json(
        self,
        *,
        model: str,
        system: str,
        user_content: str,
        output_model: type[T],
        max_tokens: int,
        check: Callable[[T], str | None] | None = None,
        attempts: int = 3,
        provider: LLMProvider | None = None,
        semaphore: asyncio.Semaphore | None = None,
    ) -> T:
        """Строгий JSON по Pydantic-схеме + самокоррекция при ошибке валидации/неполноте."""
        prov = provider or self.provider
        sem = semaphore or self.semaphore
        turns: list[tuple[Role, str]] = [("user", user_content)]
        schema_name = output_model.__name__
        last_error = "нет ответа"
        for attempt in range(attempts):
            async with sem:
                resp = await prov.generate_json(
                    model=model, system=system, turns=turns, schema=output_model,
                    max_tokens=min(max_tokens, prov.max_output_tokens),
                )
            self.usage.record(model, resp.usage, provider_name=prov.name)

            if resp.finish_reason == "length":
                raise TruncatedResponseError(f"Ответ {model} обрезан по лимиту выходных токенов.")
            if resp.finish_reason == "blocked":
                raise AnalyzerError(f"Ответ {model} заблокирован фильтром провайдера ({resp.detail}).")

            try:
                result = output_model.model_validate(parse_json(resp.text))
                problem = check(result) if check else None
                if problem is None:
                    return result
                last_error = problem
                feedback = f"Результат неполный: {problem}. Верни исправленный JSON-объект {schema_name} целиком."
            except json.JSONDecodeError as exc:
                last_error = f"невалидный JSON ({exc.msg})"
                feedback = f"Ответ не является валидным JSON ({exc}). Верни только JSON-объект {schema_name}."
            except ValidationError as exc:
                last_error = f"ошибка валидации схемы: {exc.error_count()} ошибок"
                feedback = f"JSON не соответствует схеме {schema_name}: {exc}. Верни исправленный JSON-объект целиком."

            if attempt < attempts - 1:
                self.self_corrections += 1
                turns = turns + [("assistant", resp.text or "{}"), ("user", feedback)]
        raise AnalyzerError(f"Не удалось получить валидный ответ от {model}: {last_error}.")

    def _audit_system(self, document_name: str, document: str, *, for_cross: bool = False,
                      provider: LLMProvider | None = None) -> str:
        """Системный промпт этапа 2 (for_cross=False) или этапа 3 (for_cross=True) + документ.

        `provider` — под какой провайдер собирать: для провайдеров без нативного Structured Output
        (DeepSeek) в промпт вставляется JSON-схема ответа именно этого этапа. По умолчанию —
        cross_provider для этапа 3 и основной провайдер для этапа 2.
        """
        prov = provider or (self.cross_provider if for_cross else self.provider)
        parts = [AUDIT_SYSTEM]
        if prov.schema_in_prompt:
            parts += [
                "## Схемы ответа",
                schema_prompt("CrossAuditResult" if for_cross else "BatchAuditResult", CrossAuditResult if for_cross else BatchAuditResult),
            ]
        parts.append("Документ-спецификация, по которому проводится аудит (опирайся только на его текст):")
        parts.append(f'<document name="{document_name}">\n{document}\n</document>')
        return "\n\n".join(parts)

    def _extract_system(self) -> str:
        if self.provider.schema_in_prompt:
            return EXTRACT_SYSTEM + "\n\n" + schema_prompt("ExtractionResult", ExtractionResult)
        return EXTRACT_SYSTEM

    async def _prewarm(self, system: str) -> None:
        try:
            usage = await self.provider.prewarm(model=self.main_model, system=system)
            self.usage.record(self.main_model, usage)
        except LLMAuthError:
            pass  # ошибка всплывёт на этапе 1
        except Exception as exc:  # noqa: BLE001 — прогрев best-effort
            self.notes.append(f"Прогрев кэша пропущен: {type(exc).__name__}.")

    # ----------------------------- этап 1 -----------------------------

    async def extract(self, document: str) -> list[Requirement]:
        chunks = split_into_chunks(document, self.provider.extraction_chunk_chars)
        self.progress.start("extract", f"Этап 1 · нарезка требований ({self.fast_model})", total=len(chunks))
        system = self._extract_system()

        async def one(idx: int, chunk: str) -> ExtractionResult:
            header = f"Фрагмент {idx + 1} из {len(chunks)} документа.\n" if len(chunks) > 1 else ""
            content = f"{header}<document>\n{chunk}\n</document>\n\nИзвлеки все требования и верни JSON-объект ExtractionResult."
            try:
                return await self._call_json(
                    model=self.fast_model, system=system, user_content=content,
                    output_model=ExtractionResult, max_tokens=12_000,
                )
            finally:
                self.progress.advance("extract")

        results = await asyncio.gather(*(one(i, c) for i, c in enumerate(chunks)))
        doc_norm = _norm(document)
        requirements: list[Requirement] = []
        seen: set[str] = set()
        for res in results:
            for item in res.requirements:
                key = _norm(item.quote)
                if not key or key in seen:
                    continue
                seen.add(key)
                requirements.append(
                    Requirement(
                        req_id=f"REQ-{len(requirements) + 1:03d}",
                        doc_id=(item.doc_id or "").strip() or "б/н",
                        summary=item.summary.strip(),
                        quote=item.quote.strip(),
                        quote_verified=quote_in(item.quote, doc_norm),
                        lint_flags=lint_text(item.quote),
                    )
                )
        self.progress.finish("extract", f"Этап 1 · извлечено требований: {len(requirements)}")
        return requirements

    # ----------------------------- этап 2 -----------------------------

    async def audit_batch(self, system: str, batch: list[Requirement], doc_norm: str) -> list[AuditedRequirement]:
        items = "\n\n".join(
            f"{r.req_id} | ID в документе: {r.doc_id}\n"
            f"Суть: {r.summary}\n"
            f"Цитата: «{r.quote}»\n"
            f"Флаги линтера: {format_flags_for_prompt(r.lint_flags)}"
            for r in batch
        )
        ids = [r.req_id for r in batch]

        def check(res: BatchAuditResult) -> str | None:
            got = {a.req_id.strip() for a in res.audits}
            missing = [i for i in ids if i not in got]
            return f"нет записей для {', '.join(missing)}" if missing else None

        try:
            result = await self._call_json(
                model=self.main_model,
                system=system,
                user_content=BATCH_INSTRUCTION.format(items=items, count=len(batch), ids=", ".join(ids)),
                output_model=BatchAuditResult,
                max_tokens=32_000,
                check=check,
            )
        except TruncatedResponseError:
            if len(batch) == 1:
                raise
            # Ответ не влез в лимит выхода — делим батч пополам и проверяем параллельно.
            self.batch_splits += 1
            mid = len(batch) // 2
            halves = await asyncio.gather(
                self.audit_batch(system, batch[:mid], doc_norm), self.audit_batch(system, batch[mid:], doc_norm)
            )
            return halves[0] + halves[1]

        by_id = {a.req_id.strip(): a for a in result.audits}
        audited: list[AuditedRequirement] = []
        for req in batch:
            audit = by_id[req.req_id]
            req_norm = _norm(req.quote)
            defects: list[AuditedDefect] = []
            for d in audit.defects:
                data = d.model_dump()
                scenario = (data.get("qa_scenario") or "").strip()
                if not scenario and needs_qa_scenario(d.criterion, d.severity):
                    data["qa_scenario"] = fallback_qa_scenario(req, d.quote, d.explanation)
                    self.qa_fallbacks += 1
                defects.append(AuditedDefect(
                    **data, quote_verified=quote_in(d.quote, req_norm) or quote_in(d.quote, doc_norm)))
            audited.append(
                AuditedRequirement(
                    requirement=req,
                    verdict=Verdict.FAIL if defects else Verdict.PASS,
                    defects=defects,
                    improved_requirement=audit.improved_requirement.strip() if defects else "",
                )
            )
        return audited

    # ----------------------------- этап 3 -----------------------------

    def _cross_candidates(self) -> list[tuple[LLMProvider, str, asyncio.Semaphore]]:
        """Цепочка моделей этапа 3: cross_model (например, gemini-3.8-flash) → сразу основной провайдер
        и его модель (например, deepseek-chat). Промежуточной Gemini-модели нет: квота AI Studio общая
        на проект, и при 503/429 вторая Gemini-модель обычно тоже недоступна — это лишь лишнее ожидание.
        Без гибрида — одна модель."""
        candidates = [(self.cross_provider, self.cross_model, self.cross_semaphore)]
        if self.cross_provider is not self.provider:
            candidates.append((self.provider, self.main_model, self.semaphore))
        return candidates

    async def cross_audit(self, document_name: str, document: str, requirements: list[Requirement]) -> CrossAuditResult:
        """Этап 3 с фолбэком: при LLMError / AnalyzerError пробуется следующая модель цепочки.
        Системный промпт собирается под провайдер каждого кандидата (for_cross=True)."""
        items = "\n".join(f"{r.req_id} (п. {r.doc_id}): «{r.quote}»" for r in requirements)
        user_content = CROSS_INSTRUCTION.format(items=items, fintech=fintech_prompt_block(self.fintech))
        candidates = self._cross_candidates()
        failures: list[str] = []
        for i, (prov, model, sem) in enumerate(candidates):
            system = self._audit_system(document_name, document, for_cross=True, provider=prov)
            try:
                result = await self._call_json(
                    model=model,
                    system=system,
                    user_content=user_content,
                    output_model=CrossAuditResult,
                    max_tokens=32_000,
                    provider=prov,
                    semaphore=sem,
                )
            except (LLMError, AnalyzerError) as exc:
                # Неверный ключ ОСНОВНОГО провайдера — фатальная ошибка всего прогона, не повод для фолбэка
                if isinstance(exc, LLMAuthError) and prov is self.provider:
                    raise
                failures.append(f"{model} ({prov.label}) — {type(exc).__name__}: {_short(exc)}")
                if i == len(candidates) - 1:
                    self.notes.append("Этап 3: все модели цепочки недоступны: " + "; ".join(failures) + ".")
                    raise
                continue
            self.cross_model_used = f"{model} ({prov.label})"
            if failures:
                self.notes.append(f"Этап 3 выполнен фолбэк-моделью {self.cross_model_used}; "
                                  "недоступны: " + "; ".join(failures) + ".")
            return result
        raise AnalyzerError("Этап 3: пустая цепочка моделей")  # pragma: no cover

    # ----------------------------- оркестрация -----------------------------

    async def run(self, *, document: str, document_name: str, agent_version: str) -> AuditRun:
        if len(document) > MAX_DOCUMENT_CHARS:
            raise AnalyzerError(
                f"Документ слишком большой ({len(document):,} символов > {MAX_DOCUMENT_CHARS:,}). "
                "Разделите его на части (по разделам) и запустите аудит для каждой."
            )
        t_start = time.perf_counter()
        run = AuditRun(
            document_name=document_name,
            document_chars=len(document),
            started_at=_now_with_offset(),
            provider=self.provider.name,
            provider_label=self.provider.label,
            main_model=self.main_model,
            fast_model=self.fast_model,
            agent_version=agent_version,
            concurrency=self.concurrency,
        )

        lint = lint_document(document)
        run.lint_ms = lint.elapsed_ms
        run.lint_counts = lint.counts

        system = self._audit_system(document_name, document)
        doc_norm = _norm(document)

        # Этап 1 + прогрев кэша префикса (если провайдер его поддерживает) — одновременно.
        t1 = time.perf_counter()
        prewarm = asyncio.create_task(self._prewarm(system)) if self.prewarm_cache else None
        try:
            requirements = await self.extract(document)
            if not requirements:
                raise AnalyzerError("В документе не найдено ни одного требования.")
        except BaseException:
            if prewarm:
                prewarm.cancel()
                await asyncio.gather(prewarm, return_exceptions=True)
            raise
        run.stage_seconds["Этап 1 — нарезка"] = time.perf_counter() - t1
        if prewarm:
            await prewarm

        # FinTech & Banking Compliance — детерминированно, за миллисекунды, без вызовов LLM.
        quotes_by_id = {r.req_id: r.quote for r in requirements}
        self.fintech = run.fintech = fintech_profile(document, quotes_by_id)

        unverified = sum(not r.quote_verified for r in requirements)
        if unverified:
            run.notes.append(
                f"{unverified} цитат(ы) этапа 1 не найдены в тексте дословно (возможна разница в форматировании PDF) — помечены ⚠."
            )

        # Этапы 2 и 3 — параллельно. Кросс-аудит создаётся первым и первым занимает слот семафора.
        batches = make_batches(requirements, self.batch_size)
        self.progress.start("cross", "Этап 3 · кросс-аудит набора", total=1)
        self.progress.start("audit", f"Этап 2 · батч-аудит ({len(batches)} батчей, {self.main_model})", total=len(batches))

        async def cross_task() -> CrossAuditResult:
            try:
                return await self.cross_audit(document_name, document, requirements)
            finally:
                self.progress.advance("cross")

        async def batch_task(batch: list[Requirement]) -> list[AuditedRequirement]:
            try:
                return await self.audit_batch(system, batch, doc_norm)
            finally:
                self.progress.advance("audit")

        t2 = time.perf_counter()
        cross_future = asyncio.ensure_future(cross_task())
        await asyncio.sleep(0)  # даём кросс-аудиту стартовать раньше батчей
        batch_results = await asyncio.gather(*(batch_task(b) for b in batches), return_exceptions=True)
        run.stage_seconds["Этап 2 — батч-аудит"] = time.perf_counter() - t2
        self.progress.finish("audit")

        for batch, res in zip(batches, batch_results):
            if isinstance(res, BaseException):
                if isinstance(res, LLMAuthError):
                    cross_future.cancel()
                    await asyncio.gather(cross_future, return_exceptions=True)
                    raise res
                msg = f"{type(res).__name__}: {res}"
                run.notes.append(f"Батч {batch[0].req_id}–{batch[-1].req_id} не проверен: {msg}")
                run.requirements.extend(AuditedRequirement(requirement=r, error=msg) for r in batch)
            else:
                run.requirements.extend(res)

        try:
            cross = await cross_future
            known = {r.req_id for r in requirements}
            for issue in cross.issues:
                ids = [i.strip() for i in issue.related_req_ids if i.strip() in known]
                quotes = issue.quotes or [quotes_by_id[rid] for rid in ids[:2] if rid in quotes_by_id]
                verified = all(quote_in(q, doc_norm) for q in quotes) if quotes else True
                run.set_issues.append(
                    AuditedSetIssue(**{**issue.model_dump(), "related_req_ids": ids, "quotes": quotes}, quotes_verified=verified)
                )
            run.set_overall_comment = cross.overall_comment.strip()
        except LLMAuthError:
            raise
        except Exception as exc:  # noqa: BLE001 — отчёт строится и без этапа 3
            run.set_audit_error = f"{type(exc).__name__}: {exc}"
            run.notes.append(f"Кросс-аудит набора не выполнен: {run.set_audit_error}")
        run.stage_seconds["Этап 3 — кросс-аудит"] = time.perf_counter() - t2
        run.cross_model = self.cross_model_used
        self.progress.finish("cross")
        # Детерминированные пробелы FinTech-профиля добавляются всегда — даже если LLM-кросс-аудит упал.
        run.set_issues.extend(fintech_gap_issues(run.fintech, quotes_by_id))

        if self.self_corrections:
            self.notes.append(f"Самокоррекция ответов модели: {self.self_corrections} раз(а).")
        if self.batch_splits:
            self.notes.append(f"Батчи, разделённые из-за лимита выходных токенов: {self.batch_splits}.")
        if self.qa_fallbacks:
            self.notes.append(f"Gherkin-сценарии, сформированные детерминированно (модель их не вернула): {self.qa_fallbacks}.")
        run.usage = list(self.usage.by_model.values())
        run.notes.extend(self.notes)
        run.elapsed_seconds = time.perf_counter() - t_start
        return run
