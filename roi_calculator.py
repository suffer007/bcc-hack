"""Расчёт объективной ценности прогона: стоимость API, экономия времени ревью,
предотвращённые потери на переделки и индекс зрелости спецификации.

Все допущения вынесены в константы/переменные окружения и печатаются в отчёте —
цифры можно пересчитать вручную.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from schemas import AuditRun, ModelUsage, Severity, Verdict

# ---------------------------------------------------------------------------
# Тарифы API, USD за 1M токенов: (input — cache miss, output, input — cache hit)
# Платные тарифы на момент сборки; актуальные цены:
#   Gemini   — https://ai.google.dev/gemini-api/docs/pricing
#   DeepSeek — https://api-docs.deepseek.com/quick_start/pricing
# Для Gemini 2.5 токены рассуждений (thinking) тарифицируются как выход.
# ---------------------------------------------------------------------------

PRICING: dict[str, tuple[float, float, float]] = {
    # Google Gemini (промпты ≤ 200K токенов)
    "gemini-2.5-flash": (0.30, 2.50, 0.03),
    "gemini-2.5-flash-lite": (0.10, 0.40, 0.01),
    "gemini-2.5-pro": (1.25, 10.00, 0.125),
    "gemini-2.0-flash": (0.10, 0.40, 0.025),
    "gemini-2.0-flash-lite": (0.075, 0.30, 0.075),
    "gemini-3-flash": (0.50, 3.00, 0.05),
    "gemini-3-pro": (2.00, 12.00, 0.20),
    "gemini-flash-latest": (0.30, 2.50, 0.03),
    "gemini-flash-lite-latest": (0.10, 0.40, 0.01),
    # DeepSeek: раздельные цены cache miss / cache hit
    "deepseek-chat": (0.28, 0.42, 0.028),
    "deepseek-reasoner": (0.28, 0.42, 0.028),
}
FALLBACK_PRICING = {"gemini": PRICING["gemini-2.5-flash"], "deepseek": PRICING["deepseek-chat"]}

# ---------------------------------------------------------------------------
# Допущения по трудозатратам
# ---------------------------------------------------------------------------

MANUAL_MINUTES_PER_REQUIREMENT = 4.0  # ~15 требований/час: глубокий аудит + кросс-проверка противоречий
REWORK_HOURS = {Severity.CRITICAL: 8.0, Severity.MAJOR: 3.0, Severity.MINOR: 0.0}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


def gemini_free_tier() -> bool:
    return os.getenv("GEMINI_FREE_TIER", "true").strip().lower() not in {"0", "false", "no", "off"}


def price_for(model: str, provider: str = "") -> tuple[tuple[float, float, float], bool]:
    """Возвращает тариф и флаг «тариф известен» (поиск по самому длинному префиксу)."""
    base = model.strip().lower().removeprefix("models/")
    for key in sorted(PRICING, key=len, reverse=True):
        if base == key or base.startswith(key + "-"):
            return PRICING[key], True
    fallback = FALLBACK_PRICING.get(provider) or (
        FALLBACK_PRICING["deepseek"] if base.startswith("deepseek") else FALLBACK_PRICING["gemini"]
    )
    return fallback, False


def list_price(usage: ModelUsage) -> float:
    """Стоимость по платному тарифу (cache miss + cache hit + выход)."""
    (miss, out, hit), _ = price_for(usage.model, usage.provider)
    return (usage.input_tokens * miss + usage.cache_read_input_tokens * hit + usage.output_tokens * out) / 1_000_000


def is_free(usage: ModelUsage) -> bool:
    return usage.provider == "gemini" and gemini_free_tier()


def billed_cost(usage: ModelUsage) -> float:
    """Фактические затраты: бесплатный тариф Google AI Studio = $0.00."""
    return 0.0 if is_free(usage) else list_price(usage)


def cache_savings(usage: ModelUsage) -> float:
    """Сколько сэкономил кэш относительно оплаты тех же токенов по цене cache miss."""
    (miss, _, hit), _ = price_for(usage.model, usage.provider)
    return usage.cache_read_input_tokens * (miss - hit) / 1_000_000


@dataclass
class DefectStats:
    by_severity: dict[Severity, int] = field(default_factory=lambda: {s: 0 for s in Severity})
    req_level: dict[Severity, int] = field(default_factory=lambda: {s: 0 for s in Severity})
    set_level: dict[Severity, int] = field(default_factory=lambda: {s: 0 for s in Severity})
    passed: int = 0
    failed: int = 0
    unchecked: int = 0

    @property
    def total(self) -> int:
        return sum(self.by_severity.values())


@dataclass
class RoiReport:
    requirements: int
    agent_seconds: float
    api_cost_usd: float  # фактически к оплате
    list_price_usd: float  # эквивалент по платному тарифу
    free_tier: bool  # хотя бы часть вызовов — бесплатный тариф Google AI Studio
    cache_savings_usd: float
    unknown_pricing_models: list[str]
    tokens_input: int
    tokens_output: int
    tokens_cache_read: int
    manual_hours: float
    manual_cost_usd: float
    review_hours_saved: float
    review_time_saved_pct: float
    rework_hours_prevented: float
    rework_cost_prevented_usd: float
    team_hours_saved: float
    total_value_usd: float
    roi_multiple: float | None  # None — бесконечность (затраты $0) или нет данных
    speedup: float | None
    analyst_rate: float
    team_rate: float
    quality_score: float
    defects: DefectStats

    @property
    def cache_hit_pct(self) -> float:
        total = self.tokens_input + self.tokens_cache_read
        return self.tokens_cache_read / total * 100.0 if total else 0.0


def collect_defect_stats(run: AuditRun) -> DefectStats:
    stats = DefectStats()
    for item in run.requirements:
        if item.verdict is None:
            stats.unchecked += 1
            continue
        if item.verdict == Verdict.PASS:
            stats.passed += 1
        else:
            stats.failed += 1
        for d in item.defects:
            stats.req_level[d.severity] += 1
            stats.by_severity[d.severity] += 1
    for issue in run.set_issues:
        stats.set_level[issue.severity] += 1
        stats.by_severity[issue.severity] += 1
    return stats


REQ_PENALTY = {Severity.CRITICAL: 40.0, Severity.MAJOR: 15.0, Severity.MINOR: 5.0}
SET_PENALTY = {Severity.CRITICAL: 10.0, Severity.MAJOR: 4.0, Severity.MINOR: 1.0}
SET_PENALTY_CAP = 40.0


def quality_score(run: AuditRun) -> float:
    """Индекс зрелости спецификации (SRS Quality Score), 0–100%.

    1) Для каждого проверенного требования: 100 − 40·critical − 15·major − 5·minor (не ниже 0).
    2) Среднее по требованиям.
    3) Минус штраф за системные дефекты набора (10 / 4 / 1 за critical / major / minor, не более 40).
    """
    checked = [r for r in run.requirements if r.verdict is not None]
    if not checked:
        return 0.0
    scores = []
    for r in checked:
        penalty = sum(REQ_PENALTY[d.severity] for d in r.defects)
        scores.append(max(0.0, 100.0 - penalty))
    base = sum(scores) / len(scores)
    set_penalty = min(SET_PENALTY_CAP, sum(SET_PENALTY[i.severity] for i in run.set_issues))
    return round(max(0.0, min(100.0, base - set_penalty)), 1)


def calculate_roi(run: AuditRun) -> RoiReport:
    analyst_rate = _env_float("ANALYST_HOURLY_RATE_USD", 15.0)
    team_rate = _env_float("TEAM_HOURLY_RATE_USD", 20.0)

    n = len(run.requirements)
    api_cost = sum(billed_cost(u) for u in run.usage)
    list_cost = sum(list_price(u) for u in run.usage)
    savings = sum(cache_savings(u) for u in run.usage)
    unknown = [u.model for u in run.usage if not price_for(u.model, u.provider)[1]]

    manual_hours = n * MANUAL_MINUTES_PER_REQUIREMENT / 60.0
    agent_hours = run.elapsed_seconds / 3600.0
    review_saved = max(0.0, manual_hours - agent_hours)
    pct = (review_saved / manual_hours * 100.0) if manual_hours else 0.0

    stats = collect_defect_stats(run)
    rework = sum(stats.by_severity[s] * REWORK_HOURS[s] for s in Severity)

    manual_cost = manual_hours * analyst_rate
    rework_cost = rework * team_rate
    total_value = max(0.0, manual_cost - api_cost) + rework_cost

    return RoiReport(
        requirements=n,
        agent_seconds=run.elapsed_seconds,
        api_cost_usd=api_cost,
        list_price_usd=list_cost,
        free_tier=any(is_free(u) for u in run.usage),
        cache_savings_usd=max(0.0, savings),
        unknown_pricing_models=unknown,
        tokens_input=sum(u.input_tokens for u in run.usage),
        tokens_output=sum(u.output_tokens for u in run.usage),
        tokens_cache_read=sum(u.cache_read_input_tokens for u in run.usage),
        manual_hours=manual_hours,
        manual_cost_usd=manual_cost,
        review_hours_saved=review_saved,
        review_time_saved_pct=pct,
        rework_hours_prevented=rework,
        rework_cost_prevented_usd=rework_cost,
        team_hours_saved=review_saved + rework,
        total_value_usd=total_value,
        roi_multiple=(manual_cost + rework_cost) / api_cost if api_cost > 0 else None,
        speedup=(manual_hours * 3600.0 / run.elapsed_seconds) if run.elapsed_seconds > 0 else None,
        analyst_rate=analyst_rate,
        team_rate=team_rate,
        quality_score=quality_score(run),
        defects=stats,
    )
