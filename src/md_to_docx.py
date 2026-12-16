"""Convert the report Markdown draft to a Word file (python-docx; no pandoc needed).

Handles the subset of Markdown the report uses: # / ## / ### headings, paragraphs,
bullet lists (2-space nesting), numbered lists, pipe tables, images, block quotes,
**bold**, `code`, [links](url), and '---' rules (skipped). Extras: a line
`<!-- pagebreak -->` makes the next heading start a new page; `![alt](img.png){width=4.5}` sets the image
width in inches (default: full text width); table columns get widths in
proportion to their longest cell. Image paths are resolved
relative to the Markdown file.

Usage (repo root):
  python src/md_to_docx.py report/report_draft_zh.md report/report_draft_zh.docx [--font-cjk "Microsoft JhengHei"]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Inches, Pt, RGBColor

CONTENT_WIDTH_IN = 6.5  # US Letter, 1-inch margins
INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def set_fonts(run_or_style, latin: str, cjk: str) -> None:
    el = run_or_style.element if hasattr(run_or_style, "element") else run_or_style._element
    rpr = el.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        rfonts.set(qn(attr), latin)
    rfonts.set(qn("w:eastAsia"), cjk)


def add_hyperlink(par, text: str, url: str, size: Pt | None) -> None:
    r_id = par.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1F5FBF")
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rpr.extend([color, u])
    if size is not None:
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), str(int(size.pt * 2)))
        rpr.append(sz)
    run.append(rpr)
    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    run.append(t)
    link.append(run)
    par._p.append(link)


def add_inline(par, text: str, size: Pt | None = None, bold_all: bool = False, italic: bool = False) -> None:
    text = text.replace("\\*", "\x00")  # escaped '*' is literal: hide it from the markup regex
    for part in INLINE.split(text):
        if not part:
            continue
        part = part.replace("\x00", "*") if not (part.startswith("**") and len(part) > 4) else part
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = par.add_run(part[2:-2].replace("\x00", "*"))
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = par.add_run(part[1:-1])
            run.font.name = "Consolas"
        elif part.startswith("[") and re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", part):
            m = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", part)
            add_hyperlink(par, m.group(1), m.group(2), size)
            continue
        else:
            run = par.add_run(part.replace("\x00", "*"))
            run.bold = bold_all or None
        run.italic = italic or None
        if size is not None:
            run.font.size = size


def shade(cell, hex_fill: str) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcpr.append(shd)


WIDTHS_RE = re.compile(r"<!--\s*widths:\s*([\d.,\s]+)-->")


def add_table(doc, rows: list[list[str]], fixed: list[float] | None = None) -> None:
    sep = len(rows) > 1 and all(re.fullmatch(r":?-+:?", c) for c in rows[1] if c)
    header, body = rows[0], rows[2:] if sep else rows[1:]
    ncol = max(len(r) for r in [header] + body)
    header = header + [""] * (ncol - len(header))
    size = Pt(8) if ncol >= 8 else Pt(9)
    table = doc.add_table(rows=1 + len(body), cols=ncol)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    def disp(t: str) -> int:  # display width: CJK / full-width characters count double
        t = re.sub(r"\]\([^)]+\)|[*`\[]", "", t)
        return sum(2 if ord(ch) > 0x2E7F else 1 for ch in t)

    weight = []
    for c in range(ncol):
        body_w = max([disp(row[c]) for row in body if c < len(row)] or [0])
        head_w = min(disp(header[c]), 12)  # long headers may wrap
        weight.append(min(22 if ncol >= 8 else 36, max(8, body_w + 2, head_w)))
    if fixed and len(fixed) == ncol:  # explicit <!-- widths: ... --> hint overrides the heuristic
        weight = fixed
    tblpr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")  # narrow left/right cell padding (0.04 in)
    for side in ("left", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), "58")
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblpr.append(mar)
    widths = [Inches(CONTENT_WIDTH_IN * w / sum(weight)) for w in weight]
    for r, cells in enumerate([header] + body):
        for c in range(ncol):
            cell = table.cell(r, c)
            cell.width = widths[c]
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            add_inline(par, cells[c] if c < len(cells) else "", size=size, bold_all=(r == 0))
            if r == 0:
                shade(cell, "E8EEF7")
    gap = doc.add_paragraph()  # small spacer after the table (4 pt line, not a full 11 pt empty line)
    gap.paragraph_format.space_after = Pt(0)
    gap.paragraph_format.line_spacing = Pt(4)
    gap.add_run().font.size = Pt(4)


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def convert(md_path: Path, out: Path, latin: str, cjk: str) -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(1))
    normal = doc.styles["Normal"]
    normal.font.size = Pt(11)
    set_fonts(normal, latin, cjk)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.15
    for name, sz in [("Title", 18), ("Heading 1", 14), ("Heading 2", 12), ("List Bullet", 11),
                     ("List Bullet 2", 11), ("List Bullet 3", 11)]:
        st = doc.styles[name]
        st.font.size = Pt(sz)
        set_fonts(st, latin, cjk)
        if name.startswith(("Title", "Heading")):
            st.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
            st.font.bold = True
            st.paragraph_format.space_before = Pt(12 if name != "Title" else 0)
            st.paragraph_format.space_after = Pt(6)
            st.paragraph_format.keep_with_next = True

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    break_next = False
    widths_hint = None
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s or s == "---":
            i += 1
            continue
        if s == "<!-- pagebreak -->":  # the next heading starts a new page (no empty break paragraph)
            break_next = True
            i += 1
            continue
        mw = WIDTHS_RE.fullmatch(s)
        if mw:  # relative column widths for the next table
            widths_hint = [float(x) for x in mw.group(1).split(",") if x.strip()]
            if not widths_hint or min(widths_hint) <= 0:
                raise SystemExit(f"bad widths hint: {s}")
            i += 1
            continue
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            if widths_hint and len(widths_hint) != max(len(r) for r in rows):
                print(f"warning: widths hint has {len(widths_hint)} values, table has {max(len(r) for r in rows)} columns")
            add_table(doc, rows, widths_hint)
            widths_hint = None
            continue
        widths_hint = None  # a widths hint applies only to a table that directly follows it
        m = re.match(r"!\[[^\]]*\]\(([^)]+)\)(\{width=([\d.]+)\})?", s)
        if m:
            par = doc.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.keep_with_next = True  # keep the figure on the page of its caption
            w = float(m.group(3)) if m.group(3) else CONTENT_WIDTH_IN
            par.add_run().add_picture(str((md_path.parent / m.group(1)).resolve()), width=Inches(w))
            i += 1
            continue
        if s.startswith("#"):
            level = len(s) - len(s.lstrip("#"))
            text = s[level:].strip()
            if level == 1:
                h = doc.add_paragraph(style="Title")
                add_inline(h, text)
            else:
                h = doc.add_paragraph(style="Heading 1" if level == 2 else "Heading 2")
                add_inline(h, text)
            if break_next:
                h.paragraph_format.page_break_before = True
                break_next = False
            i += 1
            continue
        if s.startswith(">"):
            par = doc.add_paragraph()
            par.paragraph_format.left_indent = Inches(0.3)
            add_inline(par, re.sub(r"^>\s?", "", s).strip(), size=Pt(9.5), italic=True)
            i += 1
            continue
        indent = (len(line) - len(line.lstrip(" "))) // 2
        mb = re.match(r"\s*[-*] (.*)", line)
        mn = re.match(r"\s*(\d+)\. (.*)", line)
        if mb:
            style = ["List Bullet", "List Bullet 2", "List Bullet 3"][min(indent, 2)]
            add_inline(doc.add_paragraph(style=style), mb.group(1))
        elif mn:
            par = doc.add_paragraph()
            par.paragraph_format.left_indent = Inches(0.3 + 0.3 * indent)
            par.paragraph_format.first_line_indent = Inches(-0.25)
            add_inline(par, f"{mn.group(1)}. {mn.group(2)}")
        else:
            par = doc.add_paragraph()
            if indent:
                par.paragraph_format.left_indent = Inches(0.3 * indent)
            nxt = next((x.strip() for x in lines[i + 1:] if x.strip()), "")
            if re.match(r"\*\*(表|Table) ", s) and (nxt.startswith("|") or WIDTHS_RE.fullmatch(nxt)):
                par.paragraph_format.keep_with_next = True  # table caption stays with its table
            add_inline(par, s)
        i += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print(f"written {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("md", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--font-latin", default="Calibri")
    ap.add_argument("--font-cjk", default="Microsoft JhengHei")
    args = ap.parse_args()
    convert(args.md, args.out, args.font_latin, args.font_cjk)


if __name__ == "__main__":
    main()
