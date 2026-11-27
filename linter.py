"""Детерминированный пре-анализатор требований (выполняется за миллисекунды, до LLM).

Ищет маркеры неоднозначности, открытые перечисления, неопределённые условия,
пассивный залог без субъекта действия и отсутствие числовых метрик там,
где они обязательны. Результаты передаются в LLM как предварительные флаги:
модель обязана подтвердить или отклонить каждый из них, а не искать «с нуля».
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field

from schemas import Criterion, LintFlag

# ---------------------------------------------------------------------------
# Правила
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    category: str
    criterion: Criterion
    pattern: re.Pattern[str]
    hint: str
    needs_no_number_nearby: bool = False  # срабатывает, только если рядом нет числа


def _r(rx: str) -> re.Pattern[str]:
    return re.compile(rx, re.IGNORECASE | re.UNICODE)


VAGUE_HINT = "Субъективный термин: замените измеримым критерием (число, единица, условие измерения)."

RULES: tuple[Rule, ...] = (
    # --- Размытые оценочные слова (однозначность) ---
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bбыстр\w*"),
         "«Быстро» не измеримо: укажите время отклика, перцентиль и нагрузку (напр. «p95 ≤ 2 с при 100 RPS»)."),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bоперативн\w*"),
         "«Оперативно» не измеримо: задайте максимальный срок (минуты/часы) от события до результата."),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bудобн\w*"),
         "«Удобно» субъективно: опишите сценарий и метрику юзабилити (число шагов, время выполнения задачи, SUS)."),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bинтуитивн\w*"),
         "«Интуитивно» не проверяемо: задайте критерий (напр. 90% новых пользователей выполняют сценарий без подсказки)."),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bоптимальн\w*"), VAGUE_HINT),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bкорректн\w*"),
         "«Корректно» без эталона: перечислите правила валидации / ожидаемый результат."),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bэффективн\w*"), VAGUE_HINT),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bнад[её]жн\w*"),
         "«Надёжно» не измеримо: укажите доступность (%), RPO/RTO, MTBF."),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bпонятн\w*"), VAGUE_HINT),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bпрост(?:ой|ая|ое|ые|о|ого|ым|ыми)\b"), VAGUE_HINT),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bсовременн\w*"), VAGUE_HINT),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bгибк\w*"), VAGUE_HINT),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bдостаточн\w*"),
         "«Достаточно» без порога: задайте конкретное значение."),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bсвоевременн\w*"),
         "«Своевременно» без срока: укажите дедлайн относительно события."),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bмгновенн\w*"),
         "«Мгновенно» не измеримо: укажите предельное время в мс/с."),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\bдружелюбн\w*"), VAGUE_HINT),
    Rule("vague", Criterion.UNAMBIGUITY,
         _r(r"\bвысок(?:ая|ой|ую|ий|ие|ое|ого)\s+(?:производительн|скорост|над[её]жн|доступн|качеств|безопасн)\w*"),
         "«Высокая …» без числа: задайте целевое значение метрики."),
    Rule("vague", Criterion.UNAMBIGUITY, _r(r"\b(?:минимальн|максимальн)\w*"),
         "Экстремум без числа: укажите конкретную границу.", needs_no_number_nearby=True),
    Rule("vague", Criterion.UNAMBIGUITY,
         _r(r"\b(?:fast|quickly|user[- ]friendly|intuitive|optimal|easy|efficient|robust|seamless|flexible)\b"),
         VAGUE_HINT),
    # --- Открытые перечисления (полнота) ---
    Rule("open_list", Criterion.COMPLETENESS, _r(r"\bи\s+т\.\s?[дп]\.?"),
         "Открытое перечисление «и т.д./и т.п.»: перечислите исчерпывающий список значений."),
    Rule("open_list", Criterion.COMPLETENESS, _r(r"\bи\s+(?:др|пр)\.(?!\w)"),
         "Открытое перечисление «и др.»: перечислите исчерпывающий список."),
    Rule("open_list", Criterion.COMPLETENESS, _r(r"\bи\s+(?:прочее|так\s+далее|тому\s+подобное)\b"),
         "Открытое перечисление: перечислите исчерпывающий список."),
    Rule("open_list", Criterion.COMPLETENESS, _r(r"\b(?:etc\.?|and\s+so\s+on)(?!\w)"),
         "Open-ended list: enumerate all values."),
    # --- Неопределённые условия (проверяемость) ---
    Rule("vague_condition", Criterion.VERIFIABILITY,
         _r(r"\b(?:в\s+случае|при|по\s+мере)\s+необходимости\b"),
         "Неопределённое условие: кто и по какому критерию решает, что «необходимость» наступила?"),
    Rule("vague_condition", Criterion.VERIFIABILITY, _r(r"\bпо\s+возможности\b"),
         "«По возможности» делает требование необязательным: либо обязательно, либо удалить."),
    Rule("vague_condition", Criterion.VERIFIABILITY, _r(r"\bесли\s+потребуется\b"),
         "Неопределённое условие: задайте триггер явно."),
    Rule("vague_condition", Criterion.VERIFIABILITY,
         _r(r"\b(?:as\s+(?:appropriate|needed|required)|if\s+necessary|where\s+possible)\b"),
         "Undefined condition: define the trigger explicitly."),
    # --- Неопределённая частотность (однозначность) ---
    Rule("hedge", Criterion.UNAMBIGUITY,
         _r(r"\b(?:как\s+правило|обычно|в\s+основном|преимущественно|чаще\s+всего|в\s+большинстве\s+случаев)\b"),
         "Оговорка о частотности: исключения не определены — опишите, когда правило не действует."),
    Rule("hedge", Criterion.UNAMBIGUITY, _r(r"\b(?:usually|normally|typically|generally)\b"),
         "Hedge word: specify exceptions explicitly."),
    # --- Слабая модальность (проверяемость) ---
    Rule("weak_modal", Criterion.VERIFIABILITY,
         _r(r"\b(?:желательно|рекомендуется|по\s+желанию|возможно|опционально)\b"),
         "Слабая модальность: неясно, обязательно ли требование. Используйте «должен» или вынесите в «желательные» с приоритетом."),
    # --- Логические неоднозначности ---
    Rule("and_or", Criterion.UNAMBIGUITY, _r(r"\bи/или\b|\band/or\b"),
         "«и/или» допускает две трактовки: разделите на отдельные требования или уточните логику."),
    Rule("universal", Criterion.FEASIBILITY, _r(r"\bлюб(?:ой|ая|ое|ые|ых|ым|ому|ую)\b"),
         "Квантор «любой» часто невыполним и непроверяем: ограничьте множество явно."),
    Rule("absolute", Criterion.FEASIBILITY, _r(r"\b100\s?%\s*(?:доступн|надёжн|надежн|безотказн|uptime|availability)\w*"),
         "Абсолютный показатель (100%) недостижим: задайте реалистичный SLA (напр. 99,9% в месяц) и окно обслуживания."),
    # --- Неатомарность ---
    Rule("compound", Criterion.SINGULARITY, _r(r"\bа\s+также\b|\bкак\s+\w+,?\s+так\s+и\b|\bas\s+well\s+as\b"),
         "Связка нескольких обязательств: разделите на отдельные требования с собственными ID."),
    # --- Навязанная реализация ---
    Rule("tech", Criterion.IMPLEMENTATION_FREE,
         _r(r"\b(?:java|kotlin|python|golang|\.net|c#|php|node\.?js|react|angular|vue|spring|django|oracle|postgres(?:ql)?|"
            r"mysql|ms\s?sql|mongodb|redis|kafka|rabbitmq|docker|kubernetes|k8s|microservice\w*|микросервис\w*|1с)\b"),
         "Названа конкретная технология: если это не обоснованное ограничение (стандарт банка, регулятор), опишите потребность, а не реализацию."),
)

# Пассивный залог: «должно быть обеспечено», «будут сохранены», «производится», «отображается»
PASSIVE_PARTICIPLE = _r(
    r"\b(?:должн[аоы]?|будет|будут|может|могут)\s+(?:быть\s+)?\w+(?:ан|ян|ен|ён|т)(?:а|о|ы)?\b"
)
REFLEXIVE_PASSIVE = _r(r"\b\w{4,}(?:ется|ются|ится|ятся)\b")
REFLEXIVE_EXCLUDE = re.compile(
    r"^(?:явля|требу|относ|каса|оста|счита|нужда|удаёт|удает|содерж|стрем|зависит|получа)",
    re.IGNORECASE,
)
ACTOR = _r(
    r"\b(?:систем\w*|пользовател\w*|администратор\w*|оператор\w*|клиент\w*|сервис\w*|модул\w*|"
    r"приложени\w*|менеджер\w*|сотрудник\w*|сервер\w*|бэкенд\w*|фронтенд\w*|api|платформ\w*|"
    r"аналитик\w*|компонент\w*|подсистем\w*|бот\w*|банк\w*|кассир\w*|роль\w*|system|user|admin\w*)\b"
)

# Нужна числовая метрика: тема производительности/надёжности/нагрузки
METRIC_TOPIC = _r(
    r"\b(?:врем\w*\s+(?:отклик|ответ|загрузк|обработк)\w*|скорост\w*|производительн\w*|доступност\w*|"
    r"нагрузк\w*|масштабируем\w*|отказоустойчив\w*|sla|latency|uptime|rps|tps|быстр\w*|оперативн\w*|"
    r"мгновенн\w*|своевременн\w*|одновременн\w*|пропускн\w*)\b"
)
HAS_NUMBER = re.compile(r"\d")

SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")

CONTEXT = 40


@dataclass
class LintReport:
    flags: list[LintFlag] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def counts(self) -> dict[str, int]:
        return dict(Counter(f.category for f in self.flags).most_common())


def _fragment(text: str, start: int, end: int) -> str:
    left = max(0, start - CONTEXT)
    right = min(len(text), end + CONTEXT)
    frag = text[left:right].replace("\n", " ").strip()
    return ("…" if left > 0 else "") + frag + ("…" if right < len(text) else "")


def lint_text(text: str) -> list[LintFlag]:
    """Проверяет один фрагмент (обычно цитату требования)."""
    flags: list[LintFlag] = []
    seen: set[tuple[str, str]] = set()

    def add(flag: LintFlag) -> None:
        key = (flag.category, flag.marker.lower())
        if key not in seen:
            seen.add(key)
            flags.append(flag)

    for rule in RULES:
        for m in rule.pattern.finditer(text):
            if rule.needs_no_number_nearby and HAS_NUMBER.search(text[m.end(): m.end() + 30]):
                continue
            add(LintFlag(marker=m.group(0), category=rule.category, criterion=rule.criterion,
                         fragment=_fragment(text, m.start(), m.end()), hint=rule.hint))

    for sentence in SENTENCE_SPLIT.split(text):
        if not sentence.strip():
            continue
        if not ACTOR.search(sentence):
            passive = PASSIVE_PARTICIPLE.search(sentence)
            if passive is None:
                passive = next(
                    (m for m in REFLEXIVE_PASSIVE.finditer(sentence)
                     if not REFLEXIVE_EXCLUDE.match(m.group(0))),
                    None,
                )
            if passive is not None:
                add(LintFlag(
                    marker=passive.group(0), category="passive_no_actor",
                    criterion=Criterion.COMPLETENESS,
                    fragment=_fragment(sentence, passive.start(), passive.end()),
                    hint="Пассивный залог без субъекта: укажите, КТО выполняет действие (система, роль пользователя, внешний сервис).",
                ))
        topic = METRIC_TOPIC.search(sentence)
        if topic and not HAS_NUMBER.search(sentence):
            add(LintFlag(
                marker=topic.group(0), category="no_metric", criterion=Criterion.VERIFIABILITY,
                fragment=_fragment(sentence, topic.start(), topic.end()),
                hint="Нефункциональная характеристика без числовой метрики/SLA: добавьте целевое значение, единицу и условия измерения.",
            ))
    return flags


def lint_document(text: str) -> LintReport:
    """Линтинг всего документа — для статистики паспорта прогона."""
    t0 = time.perf_counter()
    flags = lint_text(text) if text else []
    return LintReport(flags=flags, elapsed_ms=(time.perf_counter() - t0) * 1000)


CATEGORY_RU: dict[str, str] = {
    "vague": "Размытые оценочные слова",
    "open_list": "Открытые перечисления",
    "vague_condition": "Неопределённые условия",
    "hedge": "Оговорки о частотности",
    "weak_modal": "Слабая модальность",
    "and_or": "Конструкция «и/или»",
    "universal": "Квантор «любой»",
    "absolute": "Абсолютные показатели (100%)",
    "compound": "Связка нескольких обязательств",
    "tech": "Названные технологии (навязанная реализация)",
    "passive_no_actor": "Пассив без субъекта действия",
    "no_metric": "Нет числовой метрики / SLA",
}


# ===========================================================================
# FinTech & Banking Compliance — детерминированный профиль документа
# ===========================================================================

FINTECH_TRIGGERS: dict[str, tuple[str, re.Pattern[str]]] = {
    "payments": ("платежи и транзакции", _r(
        r"\b(?:плат[её]ж\w*|оплат\w*|списани\w*|зачислени\w*|транзакц\w*|эквайринг\w*|payment\w*|transaction\w*)")),
    "transfers": ("переводы", _r(r"\b(?:перевод(?:а|у|ом|е|ы|ов|ам|ами|ах)?|transfer\w*|p2p)\b")),
    "balance": ("баланс и счета", _r(
        r"\b(?:баланс\w*|остат(?:ок|ка|ке|ку)\b|сч[её]т(?:а|у|ом|е|ов|ам|ами|ах)?\b|кошел[её]к\w*|депозит\w*|balance)")),
    "fees": ("комиссии и тарифы", _r(r"\b(?:комисси\w*|тариф\w*|курс\w* (?:валют|обмен|конвертац)\w*|fee\w*|commission\w*)")),
    "cards": ("банковские карты", _r(
        r"\b(?:карт(?:а|ы|у|ой|е|ам|ами|ах|очн\w*)?\b|PAN\b|CVV\w*|CVC\w*|card\w*)")),
    "pdn": ("персональные данные", _r(
        r"(?:персональн\w+\s+данн\w*|\bПДн\b|\bИИН\b|паспортн\w+ данн\w*|\bФИО\b|номер\w* телефон\w*|personal data|\bPII\b)")),
    "auth": ("авторизация и аутентификация", _r(
        r"\b(?:авториз\w*|аутентифи\w*|OTP\b|одноразов\w+ (?:парол|код)\w*|парол\w*|2FA\b|двухфакторн\w*|биометри\w*|PIN\b|ПИН\b)")),
    "api": ("API и интеграции", _r(
        r"\b(?:API\b|интеграц\w*|веб-?сервис\w*|REST\b|SOAP\b|webhook\w*|шлюз\w*|процессинг\w*|внешн\w+ (?:систем|сервис)\w*)")),
}
TRANSACTIONAL = {"payments", "transfers", "balance", "fees", "cards"}


@dataclass(frozen=True)
class ComplianceControl:
    key: str
    title: str
    needed_by: frozenset[str]  # контроль обязателен, если найден хотя бы один из этих триггеров
    pattern: re.Pattern[str]
    severity: str  # critical | major
    description: str
    risk: str
    recommendation: str


COMPLIANCE_CONTROLS: tuple[ComplianceControl, ...] = (
    ComplianceControl(
        "idempotency", "Идемпотентность финансовых запросов",
        frozenset({"payments", "transfers", "balance", "cards"}),
        _r(r"идемпотент\w*|idempoten\w*|повторн\w+ (?:запрос|отправк|вызов|попытк|обработк)\w*|"
           r"двойн\w+ (?:списани|зачислени|оплат|проведени|перевод)\w*|"
           r"дубл\w+ (?:транзакц|плат[её]ж|операц|списани|перевод)\w*|"
           r"уникальн\w+ (?:идентификатор|ключ|номер)\w* (?:запрос|операц|транзакц|плат[её]ж)\w*|request[_ -]?id|exactly[- ]once"),
        "critical",
        "Нет требований к идемпотентности финансовых операций: не определено поведение при повторной отправке "
        "одного и того же запроса (повтор клиента, сетевой ретрай, двойное нажатие).",
        "Двойное списание или зачисление средств при сетевых повторах; финансовые потери, претензии клиентов, "
        "расхождения при сверке с процессингом.",
        "Каждый запрос на финансовую операцию должен содержать уникальный ключ идемпотентности (Idempotency-Key, UUID), "
        "формируемый клиентом. Повторный запрос с тем же ключом в течение [ТРЕБУЕТСЯ УТОЧНЕНИЕ: срок хранения ключа, "
        "предлагается 24 ч] должен возвращать результат первой обработки без повторного списания.",
    ),
    ComplianceControl(
        "rounding", "Правила округления и точность расчётов",
        frozenset({"payments", "transfers", "balance", "fees"}),
        _r(r"округл\w*|точност\w+ (?:расч[её]т|вычислен|до)\w*|\d+\s*знак\w* после запят\w*|копе[ей]к\w*|тиын\w*|"
           r"decimal|minor units|half[- ]even|до 0[,.]01"),
        "major",
        "Не определены правила округления и точность денежных расчётов (суммы, комиссии, курсы конвертации).",
        "Расхождения в тиынах между системами, ошибки сверки и бухгалтерского учёта, жалобы клиентов, регуляторные риски.",
        "Все денежные суммы должны храниться и вычисляться в минимальных единицах валюты (тиын) целыми числами или в "
        "decimal с точностью 2 знака; комиссии округляются до 0,01 тенге методом [ТРЕБУЕТСЯ УТОЧНЕНИЕ: метод округления, "
        "предлагается банковское округление half-even]; использование чисел с плавающей точкой запрещено.",
    ),
    ComplianceControl(
        "masking", "Маскирование чувствительных данных (PAN / CVV / OTP / ИИН)",
        frozenset({"cards", "pdn", "auth"}),
        _r(r"маскир\w*|маск\w+ (?:номер|данн|карт)\w*|токениз\w*|\*{4}|скрыт\w+ (?:номер|данн|цифр)\w*|"
           r"последни\w+ (?:4|четыр\w+) цифр\w*|PCI[ -]?DSS"),
        "critical",
        "Нет требований к маскированию чувствительных данных (PAN, CVV/CVC, OTP, ИИН) в интерфейсах, логах и уведомлениях.",
        "Утечка платёжных и персональных данных через логи, экраны и push/SMS; нарушение PCI DSS и законодательства "
        "о персональных данных, штрафы и репутационный ущерб.",
        "Номер карты (PAN) должен отображаться, передаваться в уведомлениях и записываться в логи только в маскированном "
        "виде (первые 6 и последние 4 цифры: 440043******1234); CVV/CVC и OTP не должны сохраняться и попадать в логи ни "
        "в каком виде; ИИН в интерфейсах маскируется по формату [ТРЕБУЕТСЯ УТОЧНЕНИЕ: формат маски ИИН].",
    ),
    ComplianceControl(
        "audit_log", "Журналирование операций (audit log)",
        frozenset(FINTECH_TRIGGERS),
        _r(r"журнал\w*|аудит\w*\s+(?:действи|операци|событи|лог|след)\w*|audit[ -]?(?:log|trail)|логирова\w*|"
           r"регистрац\w+ (?:событи|действи)\w*|\bлог(?:и|ов|ах)?\b"),
        "major",
        "Нет требований к журналированию (audit log) действий пользователей и финансовых операций.",
        "Невозможно расследовать инциденты и спорные операции, доказать факт операции клиенту, суду или регулятору.",
        "Система должна записывать в неизменяемый журнал аудита каждую финансовую операцию и каждое действие с ПДн: "
        "дату и время (UTC), идентификатор пользователя, тип операции, сумму, результат, IP-адрес и устройство; срок "
        "хранения журнала — [ТРЕБУЕТСЯ УТОЧНЕНИЕ: срок хранения, предлагается 5 лет]; доступ — только у роли «аудитор».",
    ),
    ComplianceControl(
        "timeout_rollback", "Обработка таймаутов и откат (rollback) операций",
        frozenset({"payments", "transfers", "balance", "api"}),
        _r(r"тайм-?аут\w*|timeout\w*|откат\w*|rollback|компенсац\w*|компенсирующ\w*|сторн\w*|возврат\w* средств|"
           r"отмен\w+ (?:операц|транзакц|плат[её]ж|перевод)\w*|двухфазн\w*|\bsaga\b|неуспешн\w+ (?:операц|транзакц)\w*"),
        "critical",
        "Не определена обработка таймаутов и откат (rollback / компенсация) незавершённых операций при сбоях внешних систем.",
        "«Зависшие» платежи, списание без зачисления, рассинхронизация с процессингом и ручной разбор инцидентов.",
        "При отсутствии ответа внешней системы (процессинг, платёжный шлюз) в течение [ТРЕБУЕТСЯ УТОЧНЕНИЕ: таймаут, "
        "предлагается 30 с] операция переводится в статус «в обработке» и проверяется запросом статуса; при неуспехе "
        "выполняется компенсирующая операция (откат списания) с уведомлением клиента в течение "
        "[ТРЕБУЕТСЯ УТОЧНЕНИЕ: срок уведомления, предлагается 5 мин].",
    ),
)


def _line_around(text: str, start: int, end: int, limit: int = 160) -> str:
    """Строка документа (обычно — пункт ТЗ), в которой найдено совпадение; длинные строки — окно вокруг него."""
    left = text.rfind("\n", 0, start) + 1
    right = text.find("\n", end)
    right = len(text) if right < 0 else right
    line = text[left:right].strip()
    if len(line) <= limit:
        return line
    return _fragment(text, start, end)


def fintech_triggers_in(text: str) -> set[str]:
    return {cat for cat, (_, rx) in FINTECH_TRIGGERS.items() if rx.search(text)}


def fintech_profile(document: str, requirement_quotes: dict[str, str] | None = None):
    """Детерминированный FinTech-профиль: триггеры в документе и наличие обязательных банковских контролей."""
    from schemas import FintechControl, FintechProfile, FintechTrigger

    requirement_quotes = requirement_quotes or {}
    triggers: list[FintechTrigger] = []
    found_cats: set[str] = set()
    for cat, (label, rx) in FINTECH_TRIGGERS.items():
        matches = list(rx.finditer(document))
        if matches:
            found_cats.add(cat)
            examples = list(dict.fromkeys(m.group(0).lower() for m in matches))[:4]
            triggers.append(FintechTrigger(category=cat, label=label, count=len(matches), examples=examples))

    is_fintech = bool(found_cats & TRANSACTIONAL)
    req_cats = {rid: fintech_triggers_in(q) for rid, q in requirement_quotes.items()}
    controls: list[FintechControl] = []
    for ctrl in COMPLIANCE_CONTROLS:
        reasons = sorted(ctrl.needed_by & found_cats)
        # Контроли обязательны при финансовых/транзакционных операциях; маскирование — ещё и при ПДн.
        required = bool(reasons) and (is_fintech or (ctrl.key == "masking" and "pdn" in found_cats))
        m = ctrl.pattern.search(document)
        related = [rid for rid, cats in req_cats.items() if cats & ctrl.needed_by][:8]
        controls.append(FintechControl(
            key=ctrl.key, title=ctrl.title, required=required, found=m is not None,
            evidence=_line_around(document, m.start(), m.end()) if m else "",
            reason=", ".join(FINTECH_TRIGGERS[c][0] for c in reasons),
            related_req_ids=related,
        ))
    return FintechProfile(is_fintech=is_fintech, triggers=triggers, controls=controls)


CONTROL_BY_KEY: dict[str, ComplianceControl] = {c.key: c for c in COMPLIANCE_CONTROLS}


# Статусы FinTech-контролей: регулярные выражения проверяют только НАЛИЧИЕ ключевых слов в тексте,
# корректность и полноту самих требований оценивает LLM в кросс-аудите.
STATUS_MENTIONED = "УПОМЯНУТО В ТЕКСТЕ"
STATUS_NOT_MENTIONED = "НЕ УПОМЯНУТО"
STATUS_NOT_REQUIRED = "не требуется"
STATUS_NOTE = ("Статус отражает только наличие ключевых слов в тексте документа (детерминированный поиск); "
               "корректность и полноту самих требований оценивает LLM в кросс-аудите.")


def control_status_label(control) -> str:
    if not control.required:
        return STATUS_NOT_REQUIRED
    return STATUS_MENTIONED if control.found else STATUS_NOT_MENTIONED


def fix_nested_guillemets(text: str) -> str:
    """Вложенные «ёлочки» → „лапки“ по глубине вложенности (правило русской типографики).

    «A «B» C» → «A „B“ C»; «…«B»» → «…„B“». Нужно и для свободного текста модели (пояснения,
    рекомендации), где она сама вкладывает кавычки, — иначе в отчёте появляется «»»».
    Идемпотентно: уже исправленный текст не меняется.
    """
    if "«" not in text and "»" not in text:
        return text
    out: list[str] = []
    depth = 0
    for ch in text:
        if ch == "«":
            out.append("«" if depth == 0 else "„")
            depth += 1
        elif ch == "»":
            if depth <= 1:
                out.append("»")
                depth = 0
            else:
                out.append("“")
                depth -= 1
        else:
            out.append(ch)
    return "".join(out)


def guillemets(text: str) -> str:
    """Оборачивает цитату в «ёлочки» по правилам русской типографики.

    Уже закавыченный текст не оборачивается повторно; вложенные «…» внутри цитаты становятся „лапками“ —
    иначе на конце получается «…»» (в курсиве выглядит как «>>>»).
    """
    t = " ".join(str(text).split())
    if len(t) >= 2 and t[0] == "«" and t[-1] == "»" and t.count("«") == 1 and t.count("»") == 1:
        return t
    return "«" + t.replace("«", "„").replace("»", "“") + "»"


_INLINE_CODE = re.compile(r"(`+[^`]*`+)")
_UNESCAPED_DOLLAR = re.compile(r"(?<!\\)\$")


def escape_md_dollars(markdown: str) -> str:
    """Экранирует `$` в Markdown (`$` → `\\$`), чтобы суммы вида «$0.0160 … $31.00» и фрагменты
    вроде «$BASE … $TOKEN» не превращались в LaTeX-формулы в GitHub / VS Code. Код (```…``` и `…`) не трогается."""
    out: list[str] = []
    fenced = False
    for line in markdown.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            out.append(line)
            continue
        if fenced:
            out.append(line)
            continue
        parts = _INLINE_CODE.split(line)
        out.append("".join(p if _INLINE_CODE.fullmatch(p) else _UNESCAPED_DOLLAR.sub(r"\\$", p) for p in parts))
    return "\n".join(out)


def format_flags_for_prompt(flags: list[LintFlag]) -> str:
    if not flags:
        return "нет"
    return "; ".join(f"[{f.criterion.value}] «{f.marker}» — {f.hint}" for f in flags)
