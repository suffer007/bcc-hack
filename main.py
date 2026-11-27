"""CLI ИИ-агента статического аудита требований (ISO/IEC/IEEE 29148 + IEEE 830).

Пример:
    python main.py --input path/to/doc.pdf --output report.pdf
"""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

ROOT = Path(__file__).resolve().parent
SUPPORTED = {".pdf", ".md", ".txt", ".markdown"}
DEFAULT_AGENT_VERSION = "v1.0.0"

console = Console()


# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------


def agent_version() -> str:
    """Версия агента для паспорта прогона (ТЗ, п. 6: «коммит или тег»).

    `git describe --tags --always --dirty`: тег (например `v1.2.0` или `v1.2.0-3-gabc1234`), если он есть,
    иначе короткий хэш коммита; суффикс «-dirty» — при незакоммиченных изменениях.
    Если git не установлен или папка не является git-репозиторием (или в нём нет коммитов),
    берётся AGENT_VERSION из окружения (по умолчанию v1.0.0).
    """
    fallback = (os.getenv("AGENT_VERSION") or "").strip() or DEFAULT_AGENT_VERSION
    try:
        described = subprocess.run(
            ["git", "describe", "--tags", "--always", "--dirty"],
            cwd=ROOT, capture_output=True, text=True, timeout=3,
        )
        version = described.stdout.strip()
        return version if described.returncode == 0 and version else fallback
    except (OSError, subprocess.SubprocessError):
        return fallback


def _inside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT)
        return True
    except ValueError:
        return False


class DocumentError(Exception):
    """Документ нельзя проанализировать; сообщение — для пользователя, на русском."""


MIN_MEANINGFUL_CHARS = 20
MSG_PDF_DAMAGED = "Файл повреждён и не может быть прочитан как PDF"
MSG_PDF_ENCRYPTED = "PDF-документ защищён паролем"
MSG_EMPTY = "Документ пуст или содержит только изображения (скан без текстового слоя)"
MSG_BINARY = "Файл не является текстовым документом: обнаружены двоичные данные (нулевые байты)"
MSG_ENCODING = "Не удалось определить кодировку текстового файла (поддерживаются UTF-8 и Windows-1251)"


def _read_pdf(path: Path) -> str:
    import pymupdf as fitz  # импорт только для PDF

    fitz.TOOLS.mupdf_display_errors(False)  # без служебного шума MuPDF в консоли
    flags = fitz.TEXTFLAGS_TEXT | fitz.TEXT_DEHYPHENATE
    try:
        # filetype="pdf": переименованный не-PDF не будет открыт как другой формат
        doc = fitz.open(path, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 — FileDataError, RuntimeError, ValueError …
        raise DocumentError(MSG_PDF_DAMAGED) from exc
    try:
        # Проверка ДО чтения страниц: зашифрованный PDF открывается, но падает на get_text().
        # PDF только с паролем владельца (запрет печати и т.п.) читается и is_encrypted=False.
        if doc.is_encrypted or doc.needs_pass:
            raise DocumentError(MSG_PDF_ENCRYPTED)
        if doc.page_count == 0:
            # Корректный PDF содержит хотя бы одну страницу; 0 страниц — MuPDF «починил» битую структуру
            raise DocumentError(MSG_PDF_DAMAGED)
        try:
            pages = [page.get_text("text", flags=flags).strip() for page in doc]
        except Exception as exc:  # noqa: BLE001 — битые объекты/потоки внутри страниц
            raise DocumentError(MSG_PDF_DAMAGED) from exc
    finally:
        doc.close()
    return "\n\n".join(pages)


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    # UTF-16/32 с BOM — легитимный текст, хотя и содержит нулевые байты
    for bom, encoding in ((b"\xff\xfe\x00\x00", "utf-32"), (b"\x00\x00\xfe\xff", "utf-32"),
                          (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16")):
        if raw.startswith(bom):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError as exc:
                raise DocumentError(MSG_ENCODING) from exc
    if b"\x00" in raw:
        raise DocumentError(MSG_BINARY)
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentError(MSG_ENCODING)


def load_document(path: Path) -> str:
    """Читает .pdf/.md/.txt; при любой проблеме бросает DocumentError с понятным сообщением."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise DocumentError(f"Не удалось открыть файл: {exc.strerror or exc}") from exc
    if size == 0:
        raise DocumentError(MSG_EMPTY)
    try:
        text = _read_pdf(path) if path.suffix.lower() == ".pdf" else _read_text(path)
    except DocumentError:
        raise
    except OSError as exc:  # нет доступа, файл занят другим процессом и т.п.
        raise DocumentError(f"Не удалось прочитать файл: {exc.strerror or exc}") from exc
    text = text.replace("\x00", "").strip()
    if sum(not ch.isspace() for ch in text) < MIN_MEANINGFUL_CHARS:
        raise DocumentError(MSG_EMPTY)
    return text


class RichProgress:
    """Адаптер ProgressSink -> rich.Progress."""

    def __init__(self, progress: Progress) -> None:
        self.progress = progress
        self.tasks: dict[str, int] = {}

    def start(self, key: str, description: str, total: int | None = None) -> None:
        self.tasks[key] = self.progress.add_task(description, total=total)

    def advance(self, key: str, step: int = 1) -> None:
        if key in self.tasks:
            self.progress.advance(self.tasks[key], step)

    def finish(self, key: str, description: str | None = None) -> None:
        if key not in self.tasks:
            return
        task = self.progress.tasks[self.tasks[key]]
        kwargs = {"completed": task.total or 1}
        if description:
            kwargs["description"] = description
        self.progress.update(self.tasks[key], total=task.total or 1, **kwargs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python main.py",
        description="ИИ-агент статического аудита требований по ISO/IEC/IEEE 29148:2018 и IEEE 830-1998.",
    )
    p.add_argument("--input", "-i", required=True, type=Path, help="Документ требований: .pdf, .md или .txt")
    p.add_argument("--output", "-o", type=Path, default=Path("report.pdf"),
                   help="Итоговый отчёт: .pdf (по умолчанию report.pdf) или .md для Markdown")
    p.add_argument("--provider", choices=["gemini", "deepseek"], default=None,
                   help="LLM-провайдер (по умолчанию LLM_PROVIDER, иначе gemini)")
    p.add_argument("--model", default=None, help="Модель аудита (по умолчанию GEMINI_MODEL / DEEPSEEK_MODEL)")
    p.add_argument("--fast-model", default=None,
                   help="Модель нарезки (по умолчанию GEMINI_FAST_MODEL / DEEPSEEK_FAST_MODEL, иначе = --model)")
    p.add_argument("--batch-size", type=int, default=int(os.getenv("AUDIT_BATCH_SIZE", "6") or 6),
                   help="Целевой размер батча требований (по умолчанию 6 → батчи по 5–7)")
    p.add_argument("--concurrency", type=int, default=None,
                   help="Максимум параллельных запросов (по умолчанию: Gemini 2, DeepSeek 5)")
    p.add_argument("--no-prewarm", action="store_true", help="Не прогревать кэш префикса во время этапа 1 (DeepSeek)")
    p.add_argument("--fix-output", type=Path, default=None, metavar="PATH.md",
                   help="Сохранить исправленный черновик ТЗ (Markdown) с маркерами [ТРЕБУЕТСЯ УТОЧНЕНИЕ: …] — "
                        "из результатов этого же прогона, без дополнительных вызовов LLM")
    p.add_argument("--json", type=Path, default=None, help="Дополнительно сохранить сырые результаты в JSON")
    p.add_argument("--fail-on-nogo", action="store_true", help="Код выхода 2 при вердикте NO-GO (для CI)")
    return p.parse_args(argv)


def resolve_models(provider: str, args: argparse.Namespace) -> tuple[str, str]:
    from llm_providers import DEFAULT_MODELS

    prefix = provider.upper()
    main_model = args.model or os.getenv(f"{prefix}_MODEL") or DEFAULT_MODELS[provider]
    fast_model = args.fast_model or os.getenv(f"{prefix}_FAST_MODEL") or main_model
    return main_model, fast_model


# ---------------------------------------------------------------------------
# Основной сценарий
# ---------------------------------------------------------------------------


async def run_audit(args: argparse.Namespace, provider_name: str, document: str, version: str, t0: float):
    from analyzer import RequirementsAnalyzer
    from llm_providers import create_provider

    main_model, fast_model = resolve_models(provider_name, args)
    provider = create_provider(provider_name)
    cross_provider = None
    cross_model = None
    if provider_name == "deepseek" and os.getenv("GEMINI_API_KEY"):
        cross_provider = create_provider("gemini")
        cross_model = os.getenv("GEMINI_MODEL") or "gemini-3.8-flash"

    progress = Progress(
        SpinnerColumn(), TextColumn("[progress.description]{task.description}"), BarColumn(bar_width=24),
        MofNCompleteColumn(), TimeElapsedColumn(), console=console, transient=False,
    )
    try:
        analyzer = RequirementsAnalyzer(
            provider,
            main_model=main_model,
            fast_model=fast_model,
            cross_provider=cross_provider,
            cross_model=cross_model,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
            prewarm_cache=not args.no_prewarm,
            progress=RichProgress(progress),
        )
        with progress:
            run = await analyzer.run(document=document, document_name=args.input.name, agent_version=version)
    finally:
        await provider.aclose()
        if cross_provider is not None:
            await cross_provider.aclose()
    run.elapsed_seconds = time.perf_counter() - t0  # полное время прогона, включая чтение документа
    return run


def print_summary(run, report_path: Path) -> str:
    from report_builder import calculate_roi, make_decision
    from schemas import Severity

    roi = calculate_roi(run)
    decision = make_decision(run, roi)
    d = roi.defects
    table = Table(title="Результат аудита", show_header=False, title_style="bold")
    table.add_column(style="cyan")
    table.add_column()
    plain_verdict = decision.verdict.encode("ascii", "ignore").decode().strip()
    cost = f"${roi.api_cost_usd:.4f}"
    if roi.free_tier and roi.api_cost_usd == 0:
        cost = f"$0.00 (free tier; платный тариф ≈ ${roi.list_price_usd:.4f})"
    table.add_row("Вердикт", f"[bold]{plain_verdict}[/bold]")
    table.add_row("SRS Quality Score", f"{roi.quality_score:.0f}%")
    table.add_row("Требований", str(roi.requirements))
    table.add_row("Critical / Major / Minor",
                  " / ".join(str(d.by_severity[s]) for s in (Severity.CRITICAL, Severity.MAJOR, Severity.MINOR)))
    table.add_row("Провайдер / модель", f"{run.provider_label} / {run.main_model}")
    table.add_row("Время", f"{run.elapsed_seconds:.1f} с")
    table.add_row("Стоимость API", cost)
    table.add_row("Сэкономлено команде", f"{roi.team_hours_saved:.1f} чел.-ч")
    table.add_row("Отчёт", str(report_path))
    console.print(table)
    for note in run.notes:
        console.print(f"[yellow]•[/yellow] {note}")
    return decision.verdict


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    load_dotenv(ROOT / ".env")
    load_dotenv()  # .env в текущей директории (если запуск не из корня проекта)
    args = parse_args(argv)

    from analyzer import AnalyzerError
    from llm_providers import (
        PROVIDERS,
        LLMAuthError,
        LLMConnectionError,
        LLMError,
        LLMModelNotFoundError,
        LLMOverloadedError,
        LLMRateLimitError,
    )

    provider_name = (args.provider or os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
    if provider_name not in PROVIDERS:
        console.print(f"[red]Неизвестный LLM_PROVIDER «{provider_name}».[/red] Допустимо: {', '.join(PROVIDERS)}.")
        return 1
    if not args.input.is_file():
        console.print(f"[red]Файл не найден:[/red] {args.input}")
        return 1
    if args.input.suffix.lower() not in SUPPORTED:
        console.print(f"[red]Неподдерживаемый формат {args.input.suffix}.[/red] Допустимо: .pdf, .md, .txt")
        return 1
    if args.fix_output is not None and args.fix_output.suffix.lower() not in {".md", ".markdown", ".txt"}:
        console.print(f"[red]--fix-output должен указывать на .md-файл[/red] (получено: {args.fix_output})")
        return 1
    out_suffix = args.output.suffix.lower()
    if not out_suffix:
        args.output = args.output.with_suffix(".pdf")
    elif out_suffix not in {".pdf", ".md", ".markdown"}:
        console.print(f"[red]Неподдерживаемый формат отчёта {args.output.suffix}.[/red] Используйте .pdf или .md")
        return 1
    if args.output.suffix.lower() == ".pdf":
        try:
            from report_builder import find_fonts

            find_fonts()  # проверяем шрифт с кириллицей до дорогих вызовов LLM
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]PDF недоступен:[/red] {exc}")
            return 1

    # Документ читается и проверяется ДО любых обращений к API
    try:
        document = load_document(args.input)
    except DocumentError as exc:
        console.print(f"[red]Ошибка входного документа:[/red] {exc}.")
        return 1
    except Exception as exc:  # noqa: BLE001 — непредвиденный сбой чтения: без трейсбека
        console.print(f"[red]Не удалось прочитать документ:[/red] {type(exc).__name__}: {exc}")
        return 1
    console.print(f"[bold]Аудит:[/bold] {args.input.name} · {len(document):,} символов · провайдер: {provider_name}")
    # ТЗ, п. 2: выданный документ и итоговый отчёт сдаются РЯДОМ с репозиторием, а не внутри него
    for label, path in (("Документ требований", args.input), ("Отчёт", args.output), ("Черновик --fix-output", args.fix_output)):
        if path is not None and _inside_repo(path):
            console.print(f"[yellow]Внимание:[/yellow] {label} находится внутри папки репозитория ({path}). "
                          "По ТЗ документ и отчёт сдаются рядом с репозиторием — укажите путь вне его, например ..\\report.pdf")

    version = agent_version()
    try:
        run = asyncio.run(run_audit(args, provider_name, document, version, t0))
    except LLMAuthError as exc:
        console.print(f"[red]Ошибка доступа:[/red] {exc}")
        return 1
    except LLMModelNotFoundError as exc:
        console.print(f"[red]Модель не найдена:[/red] {exc}")
        return 1
    except LLMOverloadedError as exc:
        console.print(f"[red]Модель временно перегружена:[/red] {exc}\n"
                      "Повторите запуск через 1–2 минуты, увеличьте число попыток (GEMINI_MAX_ATTEMPTS=5), "
                      "выберите другую модель (например, --model gemini-3.7-flash или gemini-flash-latest) "
                      "или провайдера (--provider deepseek).")
        return 1
    except LLMRateLimitError as exc:
        console.print(f"[red]Лимит запросов исчерпан:[/red] {exc}\n"
                      "Подождите минуту или уменьшите нагрузку: --concurrency 1, --batch-size 8.")
        return 1
    except LLMConnectionError as exc:
        console.print(f"[red]Нет соединения с API:[/red] {exc}")
        return 1
    except (AnalyzerError, LLMError) as exc:
        console.print(f"[red]Ошибка анализа:[/red] {exc}")
        return 1
    except KeyboardInterrupt:
        console.print("[yellow]Прервано пользователем.[/yellow]")
        return 130

    from report_builder import build_report, write_report

    if args.fix_output is not None:
        from fix_exporter import write_fixed_draft

        stats = write_fixed_draft(run, args.fix_output)
        console.print(f"[green]Исправленный черновик ТЗ сохранён:[/green] {args.fix_output} "
                      f"(переформулировано {stats.rewritten}, новых требований {stats.new_requirements}, "
                      f"маркеров [ТРЕБУЕТСЯ УТОЧНЕНИЕ] {stats.markers})")
    try:
        fmt = write_report(run, args.output)
    except Exception as exc:  # noqa: BLE001 — результаты аудита не должны теряться
        fallback = args.output.with_suffix(".md")
        fallback.parent.mkdir(parents=True, exist_ok=True)
        fallback.write_text(build_report(run), encoding="utf-8")
        console.print(f"[red]Не удалось построить PDF:[/red] {exc}\n"
                      f"[yellow]Отчёт сохранён в Markdown:[/yellow] {fallback}")
        print_summary(run, fallback)
        return 1
    console.print(f"[green]Отчёт ({fmt.upper()}) сохранён:[/green] {args.output}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(run.model_dump_json(indent=2), encoding="utf-8")

    verdict = print_summary(run, args.output)
    return 2 if args.fail_on_nogo and "NO-GO" in verdict else 0


if __name__ == "__main__":
    sys.exit(main())
