"""Офлайн-тесты вёрстки PDF: матрица C1–C6 без переносов «MAJO / R», подписи KPI-плиток
в обычном регистре, диаграмма на стр. 2 с нижней подписью и отступом при любом положении на странице."""

from __future__ import annotations

import asyncio
import re

import pymupdf
import pytest

import report_builder
from analyzer import RequirementsAnalyzer
from report_builder import CHART_BOTTOM_PAD, AuditPDF, F, find_fonts
from test_agent import SAMPLE_DOC, FakeProvider

MM = 72 / 25.4  # pt в 1 мм


@pytest.fixture(scope="module")
def run():
    try:
        find_fonts()
    except report_builder.ReportFontError as exc:  # pragma: no cover
        pytest.skip(str(exc))
    analyzer = RequirementsAnalyzer(FakeProvider(), main_model="deepseek-chat")
    return asyncio.run(analyzer.run(document=SAMPLE_DOC.strip(), document_name="requirements.md", agent_version="v1"))


@pytest.fixture(scope="module")
def pdf_doc(run, tmp_path_factory):
    path = report_builder.build_pdf_report(run, tmp_path_factory.mktemp("layout") / "r.pdf")
    return pymupdf.open(path)


def _spans(page):
    return [s for b in page.get_text("dict")["blocks"] for line in b.get("lines", []) for s in line["spans"]]


def test_matrix_severity_labels_are_never_split(pdf_doc):
    page = next(p for p in pdf_doc if "3.1. Матрица соответствия" in re.sub(r"\s+", " ", p.get_text()))
    tokens = [s["text"].strip() for s in _spans(page)]
    assert "MAJOR" in tokens and "MINOR" in tokens
    assert not {"MAJO", "MINO", "MAJ", "MIN", "R", "OR"} & set(tokens), "метка критичности перенесена"


def test_matrix_columns_fit_longest_label_in_current_font():
    pdf = AuditPDF(find_fonts(), "d.md", "now")
    pdf.add_page()
    widths, size, (_, pad_h) = report_builder.matrix_column_widths(pdf, 6)
    pdf.set_font(F, "B", size)
    for label in ("MAJOR", "MINOR", "CRIT"):
        assert pdf.get_string_width(label) + 2 * pad_h < widths[1]
    assert sum(widths) == pytest.approx(pdf.epw, abs=0.5)


def test_kpi_tile_labels_are_sentence_case(pdf_doc):
    first = re.sub(r"\s+", " ", pdf_doc[0].get_text())
    assert "Стоимость API" in first and "Ручной аудит" in first
    assert "СТОИМОСТЬ API" not in first and "РУЧНОЙ АУДИТ" not in first


def test_chart_caption_is_not_clipped_and_has_bottom_padding(pdf_doc):
    page_no = next(i for i, p in enumerate(pdf_doc) if "Нарушения по критериям ISO/IEC/IEEE 29148" in p.get_text())
    page = pdf_doc[page_no]
    caption = page.search_for("Точные значения")
    assert caption, "нижняя подпись диаграммы потерялась / ушла на другую страницу"
    footer_top = page.search_for("Сформировано ИИ-агентом")[0].y0
    assert caption[0].y1 + CHART_BOTTOM_PAD * MM <= footer_top
    nxt = page.search_for("Расход токенов по моделям")
    if nxt:  # следующий блок начинается не ближе нижнего отступа
        assert nxt[0].y0 - caption[0].y1 >= CHART_BOTTOM_PAD * MM


@pytest.mark.parametrize("free_mm", [20, 60, 85])
def test_chart_near_page_bottom_moves_whole_block_to_next_page(run, free_mm):
    """Худший случай: до конца страницы мало места — диаграмма с подписью целиком на одной странице."""
    roi = report_builder.calculate_roi(run)
    pdf = AuditPDF(find_fonts(), "d.md", "now")
    pdf.add_page()
    pdf.set_y(pdf.page_break_trigger - free_mm)
    report_builder._pdf_chart(pdf, run, roi)
    end_page, end_y = pdf.page_no(), pdf.get_y()
    doc = pymupdf.open(stream=bytes(pdf.output()), filetype="pdf")
    title_page = next(i for i, p in enumerate(doc) if "Нарушения по критериям" in p.get_text())
    caption_pages = [i for i, p in enumerate(doc) if p.search_for("Точные значения")]
    assert caption_pages == [title_page] and title_page == end_page - 1
    caption = doc[title_page].search_for("Точные значения")[0]
    assert caption.y1 <= (pdf.h - pdf.b_margin) * MM  # не залезает в нижнее поле
    assert end_y * MM - caption.y1 >= (CHART_BOTTOM_PAD - 0.5) * MM  # после подписи — нижний отступ
