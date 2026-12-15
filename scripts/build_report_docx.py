"""Generate Figure 1 (architecture diagram) and export the final HCMUT DOCX report.

Reads report/BAO_CAO_DAY_DU.md as the single source of truth, builds a formal
HCMUT cover page (with official BK TP.HCM logo, centered large report title,
instructor and student details, double page border, and no page number), and
formats the body with Times New Roman 13pt, 1.5 line spacing, centered 16pt
unnumbered chapter headings (Heading 1), native OMML equations, and upright
captions bolding only the "Bảng XX" / "Hình XX" prefix.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = REPO_ROOT / "report"
FIGURES_DIR = REPORT_DIR / "figures"
MD_PATH = REPORT_DIR / "BAO_CAO_DAY_DU.md"
DOCX_PATH = REPORT_DIR / "BAO_CAO_DAY_DU.docx"
ARCH_FIG_PATH = FIGURES_DIR / "fig0_research_architecture.png"
HCMUT_LOGO_PATH = FIGURES_DIR / "hcmut_logo.png"

FONT_NAME = "Times New Roman"
BODY_SIZE_PT = 13
H1_SIZE_PT = 16
COVER_TITLE_PT = 18
TEXT_COLOR = RGBColor(0x00, 0x00, 0x00)
HCMUT_BLUE_HEX = "1A365D"
USABLE_WIDTH_CM = 16.5

COVER_INFO = {
    "university_parent": "ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH",
    "university": "TRƯỜNG ĐẠI HỌC BÁCH KHOA",
    "faculty": "KHOA KHOA HỌC VÀ KỸ THUẬT MÁY TÍNH",
    "report_type": "BÁO CÁO BÀI TẬP LỚN MÔN HỌC",
    "course": "CÁCH TIẾP CẬN HIỆN ĐẠI TRONG XỬ LÝ NGÔN NGỮ TỰ NHIÊN (CO5087)",
    "title": (
        "KIỂM CHỨNG THỰC NGHIỆM, PHẢN BIỆN PHƯƠNG PHÁP LUẬN VÀ MÔ HÌNH "
        "HẬU HIỆU CHỈNH ĐỐI THỰC ĐA THIÊN KIẾN MAC-GLM CHO HỆ THỐNG LLM-AS-A-JUDGE"
    ),
    "instructor": "Nguyễn Đức Dũng",
    "students": [
        ("Trần Lê Hoàng Long", "2570443"),
        ("Phùng Ngọc Thức", "2570789"),
    ],
    "location_date": "THÀNH PHỐ HỒ CHÍ MINH, THÁNG 12 NĂM 2026",
}


def cm_to_dxa(val_cm: float) -> int:
    return int(round(val_cm * 1440.0 / 2.54))


def generate_architecture_figure(output_path: Path) -> None:
    """Create a crisp 300-DPI Vietnamese architecture diagram for Figure 1."""
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(12.6, 5.8), dpi=300)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 5.8)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    p1_box = FancyBboxPatch(
        (0.25, 3.20), 12.1, 2.35,
        boxstyle="round,pad=0.08,rounding_size=0.14",
        facecolor="#F4F7FB", edgecolor="#2B547E", linewidth=1.4,
    )
    ax.add_patch(p1_box)
    ax.text(
        0.48, 5.26,
        "Giai đoạn 1: Kiểm toán thống kê và tái hiện phản biện bài báo gốc (Soumik, 2026)",
        fontsize=11.5, fontweight="bold", color="#1A365D", va="center", ha="left",
    )

    p2_box = FancyBboxPatch(
        (0.25, 0.25), 12.1, 2.40,
        boxstyle="round,pad=0.08,rounding_size=0.14",
        facecolor="#F3F8F4", edgecolor="#2E6B4E", linewidth=1.4,
    )
    ax.add_patch(p2_box)
    ax.text(
        0.48, 0.50,
        "Giai đoạn 2: Đề xuất mô hình hồi quy đa thiên kiến MAC-GLM (không phát sinh chi phí API)",
        fontsize=11.5, fontweight="bold", color="#1E4D37", va="center", ha="left",
    )

    def draw_node(x: float, y: float, w: float, h: float, title: str, subtitle: str,
                  fc: str, ec: str) -> None:
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.2,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2, y + h * 0.67, title,
            fontsize=10.0, fontweight="bold", color="#111111",
            ha="center", va="center",
        )
        ax.text(
            x + w / 2, y + h * 0.28, subtitle,
            fontsize=8.9, color="#222222",
            ha="center", va="center", linespacing=1.25,
        )

    def draw_arrow(p_start: tuple[float, float], p_end: tuple[float, float],
                   color: str = "#334E68") -> None:
        arr = FancyArrowPatch(
            p_start, p_end,
            arrowstyle="-|>,head_length=6.0,head_width=3.6",
            color=color, linewidth=1.35,
        )
        ax.add_patch(arr)

    p1_nodes = [
        (0.45, "E0 (Không API)", "Đối chiếu Bảng 1 gốc\nvà tỷ lệ hòa W8"),
        (2.81, "E1 (Không API)", "Năng lực thống kê W2,\nW7 và S8 trên LLMBar"),
        (5.17, "E2 (OpenRouter)", "Thiên kiến vị trí W9:\ngiao thức A so với B"),
        (7.53, "E3 (OpenRouter)", "Thiên kiến hình thức W3\ntrên 2 giám khảo mới"),
        (9.89, "E5 (OpenRouter)", "Can thiệp định dạng:\nB0, N1, N2 và S5"),
    ]
    w1, h1, y1 = 1.96, 1.44, 3.44
    for x, title, sub in p1_nodes:
        draw_node(x, y1, w1, h1, title, sub, fc="#FFFFFF", ec="#3A6EA5")

    for idx in range(len(p1_nodes) - 1):
        draw_arrow(
            (p1_nodes[idx][0] + w1 + 0.08, y1 + h1 / 2),
            (p1_nodes[idx + 1][0] - 0.08, y1 + h1 / 2),
            color="#2B547E",
        )

    p2_nodes = [
        (0.55, "E6 - RQ1: Kiểm toán tập STYLE",
         "Phát hiện chênh lệch độ dài 2.31 lần\nvà 52% cặp chứa câu bị cắt cụt"),
        (4.60, "E6 - RQ2: Dấu vân tay thiên kiến",
         "Khớp hồi quy GLM chuẩn nhị thức L2\nvà phân tích lát cắt sạch và nhiễu"),
        (8.65, "E6 - RQ3: Hậu hiệu chỉnh đối thực",
         "Dịch chuyển phần dư CV chia theo nhóm\nvà đối chiếu với B0, N1, N2, S5"),
    ]
    w2, h2, y2 = 3.40, 1.44, 0.90
    for x, title, sub in p2_nodes:
        draw_node(x, y2, w2, h2, title, sub, fc="#FFFFFF", ec="#2E6B4E")

    for idx in range(len(p2_nodes) - 1):
        draw_arrow(
            (p2_nodes[idx][0] + w2 + 0.09, y2 + h2 / 2),
            (p2_nodes[idx + 1][0] - 0.09, y2 + h2 / 2),
            color="#2E6B4E",
        )

    draw_arrow((7.53 + w1 / 2, y1 - 0.08), (4.60 + w2 * 0.78, y2 + h2 + 0.08), color="#4A5568")
    draw_arrow((9.89 + w1 / 2, y1 - 0.08), (8.65 + w2 * 0.65, y2 + h2 + 0.08), color="#4A5568")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.1)
    plt.close(fig)


# ---------------------------------------------------------------------------
# XML / Style helpers for python-docx
# ---------------------------------------------------------------------------

def set_rfonts(rPr_elem, font_name: str = FONT_NAME) -> None:
    rFonts = rPr_elem.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr_elem.insert(0, rFonts)
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        rFonts.set(qn(f"w:{attr}"), font_name)


def style_run(run, *, bold: bool = False, italic: bool = False,
              subscript: bool = False, superscript: bool = False,
              size_pt: float = BODY_SIZE_PT,
              color: RGBColor = TEXT_COLOR) -> None:
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.font.color.rgb = color
    run.bold = bold
    run.italic = italic
    run.font.subscript = subscript
    run.font.superscript = superscript
    rPr = run._r.get_or_add_rPr()
    set_rfonts(rPr, FONT_NAME)


def configure_styles(doc: Document) -> None:
    """Configure Times New Roman styles: 13pt body (1.5 spacing), 16pt centered H1."""
    defaults = doc.styles.element.find(qn("w:docDefaults"))
    if defaults is not None:
        rPrDefault = defaults.find(qn("w:rPrDefault"))
        if rPrDefault is not None:
            rPr = rPrDefault.find(qn("w:rPr"))
            if rPr is None:
                rPr = OxmlElement("w:rPr")
                rPrDefault.append(rPr)
            set_rfonts(rPr, FONT_NAME)
            for tag in ("w:sz", "w:szCs"):
                el = rPr.find(qn(tag))
                if el is None:
                    el = OxmlElement(tag)
                    rPr.append(el)
                el.set(qn("w:val"), str(BODY_SIZE_PT * 2))

    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(BODY_SIZE_PT)
    normal.font.color.rgb = TEXT_COLOR
    set_rfonts(normal.element.get_or_add_rPr(), FONT_NAME)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # Heading 1: Larger (16pt), Bold, Centered, ALL CAPS, unnumbered chapter titles
    h1 = doc.styles["Heading 1"]
    h1.font.name = FONT_NAME
    h1.font.size = Pt(H1_SIZE_PT)
    h1.font.color.rgb = TEXT_COLOR
    h1.font.bold = True
    h1.font.italic = False
    set_rfonts(h1.element.get_or_add_rPr(), FONT_NAME)
    h1.paragraph_format.line_spacing = 1.5
    h1.paragraph_format.space_before = Pt(6)
    h1.paragraph_format.space_after = Pt(12)
    h1.paragraph_format.keep_with_next = True
    h1.paragraph_format.first_line_indent = Cm(0)
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Heading 2: 13pt, Bold, Left, upright
    h2 = doc.styles["Heading 2"]
    h2.font.name = FONT_NAME
    h2.font.size = Pt(BODY_SIZE_PT)
    h2.font.color.rgb = TEXT_COLOR
    h2.font.bold = True
    h2.font.italic = False
    set_rfonts(h2.element.get_or_add_rPr(), FONT_NAME)
    h2.paragraph_format.line_spacing = 1.5
    h2.paragraph_format.space_before = Pt(10)
    h2.paragraph_format.space_after = Pt(4)
    h2.paragraph_format.keep_with_next = True
    h2.paragraph_format.first_line_indent = Cm(0)
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    # Heading 3: 13pt, Bold, upright (NO italic), slight left indent for clear hierarchy
    h3 = doc.styles["Heading 3"]
    h3.font.name = FONT_NAME
    h3.font.size = Pt(BODY_SIZE_PT)
    h3.font.color.rgb = TEXT_COLOR
    h3.font.bold = True
    h3.font.italic = False
    set_rfonts(h3.element.get_or_add_rPr(), FONT_NAME)
    h3.paragraph_format.line_spacing = 1.5
    h3.paragraph_format.space_before = Pt(8)
    h3.paragraph_format.space_after = Pt(4)
    h3.paragraph_format.keep_with_next = True
    h3.paragraph_format.left_indent = Cm(0.4)
    h3.paragraph_format.first_line_indent = Cm(0)
    h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    # TOC 1..3 styles: Times New Roman 13pt, 1.5 spacing, upright
    for lvl, indent_cm in ((1, 0.0), (2, 0.6), (3, 1.2)):
        st_name = f"TOC {lvl}"
        try:
            st = doc.styles[st_name]
        except KeyError:
            st = doc.styles.add_style(st_name, 1)
        st.font.name = FONT_NAME
        st.font.size = Pt(BODY_SIZE_PT)
        st.font.color.rgb = TEXT_COLOR
        st.font.bold = (lvl == 1)
        st.font.italic = False
        set_rfonts(st.element.get_or_add_rPr(), FONT_NAME)
        st.paragraph_format.line_spacing = 1.5
        st.paragraph_format.space_before = Pt(0)
        st.paragraph_format.space_after = Pt(2)
        st.paragraph_format.left_indent = Cm(indent_cm)
        st.paragraph_format.first_line_indent = Cm(0)

    settings_el = doc.settings.element
    if settings_el.find(qn("w:updateFields")) is None:
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings_el.append(uf)


def set_section_page_size(sec, *, top_cm: float = 2.2, bottom_cm: float = 2.2,
                          left_cm: float = 2.5, right_cm: float = 2.0) -> None:
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(top_cm)
    sec.bottom_margin = Cm(bottom_cm)
    sec.left_margin = Cm(left_cm)
    sec.right_margin = Cm(right_cm)


def set_cover_page_border(sec) -> None:
    """Apply a formal double-line navy border around the HCMUT cover page."""
    sectPr = sec._sectPr
    old = sectPr.find(qn("w:pgBorders"))
    if old is not None:
        sectPr.remove(old)
    pgBorders = OxmlElement("w:pgBorders")
    pgBorders.set(qn("w:offsetFrom"), "page")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "double")
        el.set(qn("w:sz"), "12")
        el.set(qn("w:space"), "24")
        el.set(qn("w:color"), HCMUT_BLUE_HEX)
        pgBorders.append(el)
    sectPr.append(pgBorders)


def add_body_section_with_page_numbers(doc: Document) -> None:
    """Start Section 2 (report body) with no page border and page numbering from 1."""
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    set_section_page_size(sec, top_cm=2.2, bottom_cm=2.2, left_cm=2.5, right_cm=2.0)
    sec.different_first_page_header_footer = False

    # Explicitly remove page borders on Section 2
    sectPr = sec._sectPr
    old_bdr = sectPr.find(qn("w:pgBorders"))
    if old_bdr is not None:
        sectPr.remove(old_bdr)

    # Restart page numbering at 1 for the body section
    pgNumType = sectPr.find(qn("w:pgNumType"))
    if pgNumType is None:
        pgNumType = OxmlElement("w:pgNumType")
        sectPr.append(pgNumType)
    pgNumType.set(qn("w:start"), "1")

    # Unlink header/footer from Cover Page Section 1
    sec.header.is_linked_to_previous = False
    sec.footer.is_linked_to_previous = False

    footer = sec.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.first_line_indent = Cm(0)

    for frag in (
        f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>',
        f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>',
        f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>',
    ):
        r = p.add_run()
        style_run(r)
        r._r.append(parse_xml(frag))

    r_num = p.add_run("1")
    style_run(r_num)

    r_end = p.add_run()
    style_run(r_end)
    r_end._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))


def build_hcmut_cover_page(doc: Document) -> None:
    """Create Page 1: Official HCMUT cover page with BK TP.HCM logo & centered title."""
    sec0 = doc.sections[0]
    set_section_page_size(sec0, top_cm=2.2, bottom_cm=2.2, left_cm=2.5, right_cm=2.5)
    sec0.different_first_page_header_footer = False
    set_cover_page_border(sec0)

    def add_cover_p(text: str, *, size_pt: float = 13, bold: bool = True,
                    space_before: float = 0, space_after: float = 4,
                    line_spacing: float = 1.35, color: RGBColor = TEXT_COLOR):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = line_spacing
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        style_run(r, bold=bold, size_pt=size_pt, color=color)
        return p

    # Top university header block
    add_cover_p(COVER_INFO["university_parent"], size_pt=13, bold=True, space_before=6, space_after=2)
    add_cover_p(COVER_INFO["university"], size_pt=14, bold=True, space_before=0, space_after=2)
    add_cover_p(COVER_INFO["faculty"], size_pt=13, bold=True, space_before=0, space_after=8)

    # Short decorative rule under university header
    p_rule = doc.add_paragraph()
    p_rule.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_rule.paragraph_format.first_line_indent = Cm(0)
    p_rule.paragraph_format.left_indent = Cm(4.5)
    p_rule.paragraph_format.right_indent = Cm(4.5)
    p_rule.paragraph_format.space_before = Pt(0)
    p_rule.paragraph_format.space_after = Pt(20)
    p_rule.paragraph_format.line_spacing = 1.0
    pBdr = OxmlElement("w:pBdr")
    bot = OxmlElement("w:bottom")
    bot.set(qn("w:val"), "single")
    bot.set(qn("w:sz"), "8")
    bot.set(qn("w:space"), "1")
    bot.set(qn("w:color"), HCMUT_BLUE_HEX)
    pBdr.append(bot)
    p_rule._p.get_or_add_pPr().append(pBdr)

    # Official HCMUT Logo centered
    if not HCMUT_LOGO_PATH.exists():
        raise FileNotFoundError(f"Missing HCMUT logo: {HCMUT_LOGO_PATH}")
    p_logo = doc.add_paragraph()
    p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo.paragraph_format.first_line_indent = Cm(0)
    p_logo.paragraph_format.space_before = Pt(4)
    p_logo.paragraph_format.space_after = Pt(22)
    p_logo.paragraph_format.line_spacing = 1.0
    p_logo.add_run().add_picture(str(HCMUT_LOGO_PATH), width=Cm(3.8))

    # Course & Report Type
    add_cover_p(COVER_INFO["report_type"], size_pt=14, bold=True, space_before=4, space_after=4)
    add_cover_p(COVER_INFO["course"], size_pt=13, bold=True, space_before=0, space_after=24)

    # Prominent centered Title banner (top/bottom navy lines, clean white/light-tint framing)
    title_tbl = doc.add_table(rows=1, cols=1)
    title_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_widths(title_tbl, [15.4])
    t_cell = title_tbl.rows[0].cells[0]
    t_cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    set_cell_shading(t_cell, "F5F8FC")
    set_cell_margins(t_cell, top=220, bottom=220, left=180, right=180)
    tcPr = t_cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge, val, sz in (("top", "single", "12"), ("bottom", "single", "12"),
                          ("left", "none", "0"), ("right", "none", "0")):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val)
        if val != "none":
            el.set(qn("w:sz"), sz)
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), HCMUT_BLUE_HEX)
        tcBorders.append(el)
    tcPr.append(tcBorders)

    p_title = t_cell.paragraphs[0]
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.first_line_indent = Cm(0)
    p_title.paragraph_format.line_spacing = 1.4
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(0)
    r_title = p_title.add_run(COVER_INFO["title"])
    style_run(r_title, bold=True, size_pt=COVER_TITLE_PT, color=RGBColor(0x0E, 0x24, 0x45))

    # Vertical breathing room before author table
    p_gap = doc.add_paragraph()
    p_gap.paragraph_format.space_before = Pt(28)
    p_gap.paragraph_format.space_after = Pt(8)
    p_gap.paragraph_format.line_spacing = 1.0

    # Clean borderless 3-column metadata table for Instructor & Students
    info_rows = [
        ("Giảng viên hướng dẫn:", COVER_INFO["instructor"], ""),
    ]
    for idx, (st_name, st_id) in enumerate(COVER_INFO["students"]):
        label = "Học viên thực hiện:" if idx == 0 else ""
        info_rows.append((label, st_name, f"MSHV: {st_id}"))

    info_tbl = doc.add_table(rows=len(info_rows), cols=3)
    info_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_widths(info_tbl, [5.2, 5.4, 3.6])
    for r_i, (col_lbl, col_name, col_id) in enumerate(info_rows):
        row = info_tbl.rows[r_i]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for c_i, val in enumerate((col_lbl, col_name, col_id)):
            cell = row.cells[c_i]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_borders(cell, val="none")
            set_cell_margins(cell, top=55, bottom=55, left=50, right=50)
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.5
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c_i == 2 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(val)
            style_run(r, bold=(c_i == 0 and bool(val)), size_pt=BODY_SIZE_PT)

    # Bottom location & date
    add_cover_p(COVER_INFO["location_date"], size_pt=13, bold=True, space_before=64, space_after=0)


def add_toc_field(doc: Document) -> None:
    """Insert a native Word Table of Contents field (levels 1-3)."""
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)

    for frag in (
        f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>',
        f'<w:instrText {nsdecls("w")} xml:space="preserve"> TOC \\o "1-3" \\h \\z \\u </w:instrText>',
        f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>',
    ):
        r = p.add_run()
        style_run(r)
        r._r.append(parse_xml(frag))

    r_hint = p.add_run("Mục lục sẽ được tự động cập nhật khi mở trong Microsoft Word.")
    style_run(r_hint)

    r_end = p.add_run()
    style_run(r_end)
    r_end._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))


# ---------------------------------------------------------------------------
# Inline rich-text parser (*italic* only where present in References, _{sub}, _i)
# ---------------------------------------------------------------------------

INLINE_TOKEN_RE = re.compile(
    r"(\*[^*\n]+\*|_\{[^}]+\}|_(?=[ijk0-9](?![A-Za-z0-9_]))[ijk0-9])"
)


def add_formatted_runs(paragraph, text: str, *, base_bold: bool = False,
                       base_italic: bool = False, size_pt: float = BODY_SIZE_PT) -> None:
    """Parse lightweight inline italics (References) and mathematical subscripts."""
    pos = 0
    for match in INLINE_TOKEN_RE.finditer(text):
        if match.start() > pos:
            r = paragraph.add_run(text[pos:match.start()])
            style_run(r, bold=base_bold, italic=base_italic, size_pt=size_pt)
        tok = match.group(0)
        if tok.startswith("*") and tok.endswith("*"):
            r = paragraph.add_run(tok[1:-1])
            style_run(r, bold=base_bold, italic=True, size_pt=size_pt)
        elif tok.startswith("_{") and tok.endswith("}"):
            sub_txt = tok[2:-1]
            r = paragraph.add_run(sub_txt)
            style_run(r, bold=base_bold, italic=False, subscript=True, size_pt=size_pt)
        elif tok.startswith("_"):
            sub_txt = tok[1:]
            r = paragraph.add_run(sub_txt)
            style_run(r, bold=base_bold, italic=False, subscript=True, size_pt=size_pt)
        pos = match.end()
    if pos < len(text):
        r = paragraph.add_run(text[pos:])
        style_run(r, bold=base_bold, italic=base_italic, size_pt=size_pt)


def bind_widow_tail(text: str, n_tail: int = 4) -> str:
    """Join trailing words with non-breaking spaces to prevent single-word orphan wraps."""
    # Preserve key multi-word phrases at line ends
    for phrase in (
        "GIAI ĐOẠN 2023 ĐẾN 2026",
        "HỆ THỐNG VÀ HẠN CHẾ",
        "VÀ KHẢ NĂNG TÁI LẬP",
        "lát cắt dữ liệu nhiễu",
        "tập dữ liệu đối kháng LLMBar",
        "tập dữ liệu STYLE",
        "mô hình giám khảo",
        "của Soumik năm 2026",
    ):
        if text.endswith(phrase):
            return text[: -len(phrase)] + phrase.replace(" ", "\u00A0")
    parts = text.split(" ")
    if len(parts) > n_tail + 2:
        return " ".join(parts[:-n_tail]) + " " + "\u00A0".join(parts[-n_tail:])
    return text


def add_caption_paragraph(doc: Document, caption_text: str, *, is_table: bool) -> None:
    """Format table/figure caption upright 13pt, bolding ONLY 'Bảng XX' or 'Hình XX'."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.5
    if is_table:
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
    else:
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(10)

    balanced_text = bind_widow_tail(caption_text, n_tail=3)
    m = re.match(r"^((?:Bảng|Hình)\s+\d+)(.*)$", balanced_text)
    if m:
        r_prefix = p.add_run(m.group(1))
        style_run(r_prefix, bold=True, italic=False)
        add_formatted_runs(p, m.group(2), base_bold=False, base_italic=False)
    else:
        add_formatted_runs(p, balanced_text, base_bold=False, base_italic=False)


# ---------------------------------------------------------------------------
# Native Word OMML Display Equations (1)-(5)
# ---------------------------------------------------------------------------

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _mr(text: str, *, normal: bool = False, bold: bool = False) -> str:
    m_sty = ""
    if normal and bold:
        m_sty = '<m:sty m:val="b"/>'
    elif normal:
        m_sty = '<m:sty m:val="p"/>'
    elif bold:
        m_sty = '<m:sty m:val="bi"/>'
    rPr_m = f"<m:rPr>{m_sty}</m:rPr>" if m_sty else ""
    w_rPr = (
        '<w:rPr>'
        '<w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math" w:cs="Cambria Math"/>'
        f'<w:sz w:val="{BODY_SIZE_PT * 2}"/><w:szCs w:val="{BODY_SIZE_PT * 2}"/>'
        '</w:rPr>'
    )
    esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<m:r>{rPr_m}{w_rPr}<m:t xml:space="preserve">{esc}</m:t></m:r>'


def _sub(base: str, sub: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def _sup(base: str, sup: str) -> str:
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def _subsup(base: str, sub: str, sup: str) -> str:
    return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"


def _frac(num: str, den: str) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def _delim(inner: str, beg: str = "(", end: str = ")") -> str:
    return f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr><m:e>{inner}</m:e></m:d>'


def _acc(base: str, ch: str = "\u0302") -> str:
    return f'<m:acc><m:accPr><m:chr m:val="{ch}"/></m:accPr><m:e>{base}</m:e></m:acc>'


def _col_matrix(rows: list[str]) -> str:
    mrs = "".join(f"<m:mr><m:e>{r}</m:e></m:mr>" for r in rows)
    return _delim(f"<m:m>{mrs}</m:m>", "[", "]")


def _nary(op: str, sub: str, sup: str, body: str) -> str:
    return (
        f'<m:nary><m:naryPr><m:chr m:val="{op}"/><m:limLoc m:val="undOvr"/></m:naryPr>'
        f"<m:sub>{sub}</m:sub><m:sup>{sup}</m:sup><m:e>{body}</m:e></m:nary>"
    )


def build_omml_equation(eq_id: str) -> tuple[str, str]:
    if eq_id == "EQUATION_1":
        lhs = _sub(_mr("z", normal=True, bold=True), _mr("i"))
        mid_rows = [
            _sub(_mr("z"), _mr("i,") + _mr("len", normal=True)),
            _sub(_mr("z"), _mr("i,") + _mr("bold", normal=True)),
            _sub(_mr("z"), _mr("i,") + _mr("hdr", normal=True)),
            _sub(_mr("z"), _mr("i,") + _mr("list", normal=True)),
            _sub(_mr("z"), _mr("i,") + _mr("struct", normal=True)),
            _sub(_mr("z"), _mr("i,") + _mr("comp", normal=True)),
        ]
        Ai = _sub(_mr("A"), _mr("i"))
        Bi = _sub(_mr("B"), _mr("i"))
        rhs_rows = [
            _mr("ln", normal=True) + _delim(
                _frac(_mr("W") + _delim(Ai) + _mr(" + 1", normal=True),
                      _mr("W") + _delim(Bi) + _mr(" + 1", normal=True))
            ),
            _sub(_mr("C"), _mr("bold", normal=True)) + _delim(Ai) + _mr(" \u2212 ", normal=True) + _sub(_mr("C"), _mr("bold", normal=True)) + _delim(Bi),
            _sub(_mr("C"), _mr("hdr", normal=True)) + _delim(Ai) + _mr(" \u2212 ", normal=True) + _sub(_mr("C"), _mr("hdr", normal=True)) + _delim(Bi),
            _sub(_mr("C"), _mr("list", normal=True)) + _delim(Ai) + _mr(" \u2212 ", normal=True) + _sub(_mr("C"), _mr("list", normal=True)) + _delim(Bi),
            _sub(_mr("C"), _mr("struct", normal=True)) + _delim(Ai) + _mr(" \u2212 ", normal=True) + _sub(_mr("C"), _mr("struct", normal=True)) + _delim(Bi),
            _sub(_mr("I"), _mr("comp", normal=True)) + _delim(Ai) + _mr(" \u2212 ", normal=True) + _sub(_mr("I"), _mr("comp", normal=True)) + _delim(Bi),
        ]
        body = lhs + _mr(" = ", normal=True) + _col_matrix(mid_rows) + _mr(" = ", normal=True) + _col_matrix(rhs_rows)
        num = "(1)"
    elif eq_id == "EQUATION_2":
        zi = _sub(_mr("z", normal=True, bold=True), _mr("i"))
        g0 = _sub(_mr("\u03b3"), _mr("0", normal=True))
        gv = _mr("\u03b3", bold=True)
        part = _sub(_mr("p"), _mr("art", normal=True)) + _delim(zi + _mr(" | ", normal=True) + g0 + _mr(", ", normal=True) + gv)
        ztilde = _sub(_acc(_mr("z"), "\u0303"), _mr("i,k"))
        sum_term = _nary("\u2211", _mr("k") + _mr(" = 1", normal=True), _mr("6", normal=True), _sub(_mr("\u03b3"), _mr("k")) + ztilde)
        sig_def = _mr(",  v\u1edbi ", normal=True) + _mr("\u03c3") + _delim(_mr("u")) + _mr(" = ", normal=True) + _frac(_mr("1", normal=True), _mr("1 + ", normal=True) + _sup(_mr("e"), _mr("\u2212", normal=True) + _mr("u")))
        body = part + _mr(" = ", normal=True) + _mr("\u03c3") + _delim(g0 + _mr(" + ", normal=True) + sum_term) + sig_def
        num = "(2)"
    elif eq_id == "EQUATION_3":
        g0 = _sub(_mr("\u03b3"), _mr("0", normal=True))
        gv = _mr("\u03b3", bold=True)
        zi = _sub(_mr("z", normal=True, bold=True), _mr("i"))
        p_i = _sub(_mr("p"), _mr("art", normal=True)) + _delim(zi)
        yi = _sub(_mr("y"), _mr("i"))
        ll_inner = yi + _mr(" ln ", normal=True) + p_i + _mr(" + ", normal=True) + _delim(_mr("1 \u2212 ", normal=True) + yi) + _mr(" ln", normal=True) + _delim(_mr("1 \u2212 ", normal=True) + p_i)
        sum_ll = _nary("\u2211", _mr("i") + _mr(" = 1", normal=True), _mr("N"), _delim(ll_inner, "[", "]"))
        reg = _frac(_mr("\u03bb"), _mr("2", normal=True)) + _nary("\u2211", _mr("k") + _mr(" = 1", normal=True), _mr("6", normal=True), _subsup(_mr("\u03b3"), _mr("k"), _mr("2", normal=True)))
        body = _mr("L") + _delim(g0 + _mr(", ", normal=True) + gv) + _mr(" = \u2212", normal=True) + sum_ll + _mr(" + ", normal=True) + reg
        num = "(3)"
    elif eq_id == "EQUATION_4":
        theta_hat = _acc(_mr("\u03b8", bold=True), "\u0302")
        X_tilde = _acc(_mr("X", normal=True, bold=True), "\u0303")
        W_mat = _mr("W", normal=True, bold=True)
        I_reg = _sub(_mr("I", normal=True, bold=True), _mr("reg", normal=True))
        lhs = _acc(_mr("Cov", normal=True), "\u0302") + _delim(theta_hat)
        inv_term = _sup(_delim(_sup(X_tilde, _mr("T", normal=True)) + W_mat + X_tilde + _mr(" + ", normal=True) + _mr("\u03bb") + I_reg), _mr("\u22121", normal=True))
        p_hat_i = _sub(_acc(_mr("p"), "\u0302"), _mr("i"))
        w_def = _mr(",  ", normal=True) + W_mat + _mr(" = diag", normal=True) + _delim(p_hat_i + _delim(_mr("1 \u2212 ", normal=True) + p_hat_i))
        body = lhs + _mr(" = ", normal=True) + inv_term + w_def
        num = "(4)"
    elif eq_id == "EQUATION_5":
        lhs = _subsup(_acc(_mr("p"), "\u0302"), _mr("i"), _mr("cf", normal=True))
        yi = _sub(_mr("y"), _mr("i"))
        zi = _sub(_mr("z", normal=True, bold=True), _mr("i"))
        g0_h = _sub(_acc(_mr("\u03b3"), "\u0302"), _mr("0", normal=True))
        gv_h = _acc(_mr("\u03b3", bold=True), "\u0302")
        part_h = _sub(_mr("p"), _mr("art", normal=True)) + _delim(zi + _mr(" | ", normal=True) + g0_h + _mr(", ", normal=True) + gv_h)
        inner = _mr("0.5 + ", normal=True) + _delim(yi + _mr(" \u2212 ", normal=True) + part_h) + _mr(", 0, 1", normal=True)
        body = lhs + _mr(" = clip", normal=True) + _delim(inner)
        num = "(5)"
    else:
        raise ValueError(f"Unknown equation id: {eq_id}")

    xml = f'<m:oMath xmlns:m="{M_NS}" xmlns:w="{W_NS}">{body}</m:oMath>'
    return xml, num


def set_cell_borders(cell, color: str = "BFBFBF", sz: str = "4",
                     val: str = "single") -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is not None:
        tcPr.remove(tcBorders)
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val)
        if val != "none":
            el.set(qn("w:sz"), sz)
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_cell_margins(cell, top: int = 42, bottom: int = 42,
                     left: int = 70, right: int = 70) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = tcPr.find(qn("w:tcMar"))
    if tcMar is not None:
        tcPr.remove(tcMar)
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        tcMar.append(el)
    tcPr.append(tcMar)


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = tcPr.find(qn("w:shd"))
    if shd is not None:
        tcPr.remove(shd)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def set_table_widths(table, col_widths_cm: list[float]) -> None:
    total_dxa = sum(cm_to_dxa(w) for w in col_widths_cm)
    tblPr = table._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(total_dxa))
    tblW.set(qn("w:type"), "dxa")

    tblLayout = tblPr.find(qn("w:tblLayout"))
    if tblLayout is None:
        tblLayout = OxmlElement("w:tblLayout")
        tblPr.append(tblLayout)
    tblLayout.set(qn("w:type"), "fixed")

    tblGrid = table._tbl.tblGrid
    if tblGrid is not None:
        for child in list(tblGrid):
            tblGrid.remove(child)
        for w in col_widths_cm:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(cm_to_dxa(w)))
            tblGrid.append(gc)

    for row in table.rows:
        for idx, w in enumerate(col_widths_cm):
            cell = row.cells[idx]
            tcPr = cell._tc.get_or_add_tcPr()
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = OxmlElement("w:tcW")
                tcPr.append(tcW)
            tcW.set(qn("w:w"), str(cm_to_dxa(w)))
            tcW.set(qn("w:type"), "dxa")


def add_display_equation(doc: Document, eq_id: str) -> None:
    omml_xml, num_label = build_omml_equation(eq_id)
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_widths(tbl, [14.8, 1.7])

    row = tbl.rows[0]
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))

    for cell in row.cells:
        set_cell_borders(cell, val="none")
        set_cell_margins(cell, top=50, bottom=50, left=40, right=40)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p_eq = row.cells[0].paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.space_before = Pt(2)
    p_eq.paragraph_format.space_after = Pt(2)
    p_eq.paragraph_format.line_spacing = 1.5
    p_eq.paragraph_format.first_line_indent = Cm(0)
    p_eq._p.append(parse_xml(omml_xml))

    p_num = row.cells[1].paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.space_before = Pt(2)
    p_num.paragraph_format.space_after = Pt(2)
    p_num.paragraph_format.line_spacing = 1.5
    p_num.paragraph_format.first_line_indent = Cm(0)
    style_run(p_num.add_run(num_label))

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(2)
    spacer.paragraph_format.line_spacing = 1.0
    spacer.paragraph_format.first_line_indent = Cm(0)


TABLE_COLUMN_WIDTHS: dict[int, list[float]] = {
    1: [1.6, 5.2, 7.6, 2.1],
    2: [2.2, 4.7, 2.4, 2.1, 2.5, 2.6],
    3: [3.4, 1.9, 1.9, 2.4, 1.9, 5.0],
    4: [4.2, 2.9, 2.2, 1.7, 3.2, 2.3],
    5: [2.8, 3.6, 3.2, 2.9, 1.9, 2.1],
    6: [2.1, 2.6, 2.1, 1.9, 7.8],
    7: [3.3, 3.1, 3.5, 3.1, 3.5],
    8: [2.7, 2.6, 2.1, 3.5, 2.1, 3.5],
    9: [2.6, 3.1, 2.6, 2.7, 2.6, 2.9],
    10: [3.9, 1.5, 1.5, 1.5, 2.2, 5.9],
    11: [1.5, 3.9, 6.4, 4.7],
    12: [2.4, 8.8, 5.3],
}

MULTI_PAGE_TABLES = {1, 2, 7, 11, 12}


def add_markdown_table(doc: Document, table_lines: list[str], table_idx: int) -> None:
    rows_raw = []
    aligns: list[int] = []
    for i, line in enumerate(table_lines):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if i == 1 and all(re.match(r"^:?-{2,}:?$", c) for c in cells):
            for c in cells:
                if c.startswith(":") and c.endswith(":"):
                    aligns.append(WD_ALIGN_PARAGRAPH.CENTER)
                elif c.endswith(":"):
                    aligns.append(WD_ALIGN_PARAGRAPH.RIGHT)
                else:
                    aligns.append(WD_ALIGN_PARAGRAPH.LEFT)
            continue
        rows_raw.append(cells)

    ncols = len(rows_raw[0])
    if len(aligns) != ncols:
        aligns = [WD_ALIGN_PARAGRAPH.LEFT] * ncols

    widths = TABLE_COLUMN_WIDTHS.get(table_idx, [USABLE_WIDTH_CM / ncols] * ncols)
    tbl = doc.add_table(rows=len(rows_raw), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    for r_idx, row_vals in enumerate(rows_raw):
        row = tbl.rows[r_idx]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))

        for c_idx, cell_text in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_borders(cell, color="9AA5B1", sz="4")
            set_cell_margins(cell, top=42, bottom=42, left=70, right=70)
            if r_idx == 0:
                set_cell_shading(cell, "E8EEF5")
            elif r_idx % 2 == 0:
                set_cell_shading(cell, "F9FBFD")

            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.first_line_indent = Cm(0)
            if table_idx not in MULTI_PAGE_TABLES and r_idx < len(rows_raw) - 1:
                p.paragraph_format.keep_with_next = True
            elif table_idx in MULTI_PAGE_TABLES and r_idx < 2:
                p.paragraph_format.keep_with_next = True
            if r_idx == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_formatted_runs(p, cell_text, base_bold=True)
            else:
                p.alignment = aligns[c_idx]
                add_formatted_runs(p, cell_text, base_bold=False)

    set_table_widths(tbl, widths)

    after_p = doc.add_paragraph()
    after_p.paragraph_format.space_before = Pt(0)
    after_p.paragraph_format.space_after = Pt(4)
    after_p.paragraph_format.line_spacing = 1.0
    after_p.paragraph_format.first_line_indent = Cm(0)


def add_figure(doc: Document, rel_path: str) -> None:
    img_path = REPORT_DIR / rel_path
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure: {img_path}")
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    target_w_cm = 15.8
    target_h_cm = target_w_cm * (h_px / w_px)
    if target_h_cm > 18.5:
        target_h_cm = 18.5
        target_w_cm = target_h_cm * (w_px / h_px)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Cm(target_w_cm))


def build_docx(md_path: Path, out_path: Path) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()
    configure_styles(doc)

    # Section 1: Official HCMUT Cover Page (Page 1, double border, no page number)
    build_hcmut_cover_page(doc)

    # Section 2: Report Content (no border, page numbers starting from 1)
    add_body_section_with_page_numbers(doc)

    # Skip top Markdown header lines until ## TÓM TẮT
    start_idx = 0
    for idx, line in enumerate(lines):
        if line.strip() == "## TÓM TẮT":
            start_idx = idx
            break

    in_references = False
    toc_inserted = False
    table_counter = 0

    i = start_idx
    n = len(lines)
    while i < n:
        s = lines[i].strip()
        if not s:
            i += 1
            continue

        # Heading 1 (## ...): 16pt Bold ALL CAPS Centered, unnumbered chapter starts
        if s.startswith("## "):
            title_txt = s[3:].strip()

            # Insert TOC page right before first main chapter (ĐẶT VẤN ĐỀ...)
            if title_txt.startswith("ĐẶT VẤN ĐỀ") and not toc_inserted:
                doc.add_page_break()
                h_toc = doc.add_paragraph()
                h_toc.alignment = WD_ALIGN_PARAGRAPH.CENTER
                h_toc.paragraph_format.first_line_indent = Cm(0)
                h_toc.paragraph_format.line_spacing = 1.5
                h_toc.paragraph_format.space_before = Pt(6)
                h_toc.paragraph_format.space_after = Pt(12)
                h_toc.paragraph_format.keep_with_next = True
                add_formatted_runs(h_toc, "MỤC LỤC", base_bold=True, size_pt=H1_SIZE_PT)
                add_toc_field(doc)
                doc.add_page_break()
                toc_inserted = True
            elif title_txt != "TÓM TẮT":
                # Every major chapter starts cleanly on a new page
                doc.add_page_break()

            in_references = title_txt.startswith("TÀI LIỆU THAM KHẢO")

            h = doc.add_heading("", level=1)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_formatted_runs(
                h,
                bind_widow_tail(title_txt, n_tail=4),
                base_bold=True,
                base_italic=False,
                size_pt=H1_SIZE_PT,
            )
            i += 1
            continue

        # Heading 2 (### ...): 13pt Bold Left upright
        if s.startswith("### "):
            title_txt = s[4:].strip()
            h = doc.add_heading("", level=2)
            add_formatted_runs(h, title_txt, base_bold=True, base_italic=False, size_pt=BODY_SIZE_PT)
            i += 1
            continue

        # Heading 3 (#### ...): 13pt Bold Left upright (no italic)
        if s.startswith("#### "):
            title_txt = s[5:].strip()
            h = doc.add_heading("", level=3)
            add_formatted_runs(h, title_txt, base_bold=True, base_italic=False, size_pt=BODY_SIZE_PT)
            i += 1
            continue

        # Equation placeholder
        if re.match(r"^\[\[EQUATION_\d+\]\]$", s):
            add_display_equation(doc, s[2:-2])
            i += 1
            continue

        # Image line
        img_m = re.match(r"^!\[[^\]]*\]\(([^)]+)\)$", s)
        if img_m:
            add_figure(doc, img_m.group(1).strip())
            i += 1
            continue

        # Table caption ABOVE table: bold ONLY 'Bảng XX', normal upright text
        if re.match(r"^Bảng \d+:", s):
            add_caption_paragraph(doc, s, is_table=True)
            i += 1
            continue

        # Figure caption BELOW figure: bold ONLY 'Hình XX', normal upright text
        if re.match(r"^Hình \d+:", s):
            add_caption_paragraph(doc, s, is_table=False)
            i += 1
            continue

        # Markdown table block
        if s.startswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            table_counter += 1
            add_markdown_table(doc, tbl_lines, table_counter)
            continue

        # Reference entries
        if in_references and re.match(r"^\d+\.\s+", s):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.8)
            p.paragraph_format.first_line_indent = Cm(-0.8)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            add_formatted_runs(p, s)
            i += 1
            continue

        # Standard body paragraph
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(0.8)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(5)
        add_formatted_runs(p, s)
        i += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def main() -> None:
    generate_architecture_figure(ARCH_FIG_PATH)
    build_docx(MD_PATH, DOCX_PATH)
    print(f"Generated figure: {ARCH_FIG_PATH}")
    print(f"Generated DOCX:   {DOCX_PATH}")


if __name__ == "__main__":
    main()
