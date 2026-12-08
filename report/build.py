"""Build a checked A4 PDF from the repository's readable Markdown report."""
import argparse
from html import escape
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import quote, unquote, urlsplit
import xml.etree.ElementTree as ET

from artifacts import CACHE, HERE, ROOT, clean, safe_text, sha, staging, write_outputs
from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
from matplotlib import get_data_path
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, HRFlowable, Image,
                                LongTable, PageBreak, PageTemplate, Paragraph, Spacer, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

FONT_URL = "https://fonts.gstatic.com/s/notosanssc/v41/k3kCo84MPvpLmixcA63oeAL7Iqp5IZJF9bmaG9_FnYw.ttf"
FONT_SHA = "450625c8d46ab3df97b7904ded955ec2746d17ec76740cb1e91d1ba63a0f89af"
REPO = "https://github.com/anionex/qwen4-dflash2-cjk"
W, H = A4
SIDE, TOP, BOTTOM = 54, 65, 59
WIDTH = W - 2*SIDE
INK, NAVY, TEAL, SOFT = "#24394C", "#132F45", "#006D66", "#51687A"
RULE = "#C9D8DE"
CJK = re.compile(r"([\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]+)")


def register_fonts():
    latin = Path(get_data_path()) / "fonts/ttf"
    for name, file in [("Sans", "DejaVuSans"), ("Bold", "DejaVuSans-Bold"),
                       ("Italic", "DejaVuSans-Oblique"), ("BoldItalic", "DejaVuSans-BoldOblique"),
                       ("Serif", "DejaVuSerif-Bold"), ("Mono", "DejaVuSansMono")]:
        fonts.registerFont(TTFont(name, str(latin / (file + ".ttf"))))
    fonts.registerFontFamily("Sans", normal="Sans", bold="Bold", italic="Italic", boldItalic="BoldItalic")
    path = CACHE / "NotoSansSC-Regular.ttf"
    if not path.exists():
        with staging(CACHE) as tmp:
            incoming = Path(tmp) / path.name
            subprocess.run(["curl", "-qfsSL", "--proto", "=https", "--proto-redir", "=https",
                            "--connect-timeout", "8", "--max-time", "50", "--retry", "2",
                            FONT_URL, "-o", str(incoming)], timeout=165, check=True)
            if sha(incoming) != FONT_SHA:
                raise ValueError("unexpected Noto Sans SC checksum")
            incoming.replace(path)
    if sha(path) != FONT_SHA:
        raise ValueError("Noto Sans SC cache checksum mismatch")
    fonts.registerFont(TTFont("SC", str(path)))
    for name in ("Mono", "SC", "Serif", "Bold"):
        fonts.registerFontFamily(name, normal=name, bold=name, italic=name, boldItalic=name)


def rich(s, font="Sans"):
    parts = CJK.split(s)
    for i, part in enumerate(parts):
        face = "SC" if i % 2 else font
        cmap = fonts.getFont(face).face.charWidths
        missing = {c for c in part if not c.isspace() and ord(c) not in cmap}
        if missing:
            raise ValueError(f"missing glyphs in {face}: {sorted(missing)!r}")
        escaped = escape(part, quote=False)
        parts[i] = f'<font name="SC">{escaped}</font>' if i % 2 else escaped
    return "".join(parts)


def style(name, size, leading, font="Sans", color=INK, **kwargs):
    return ParagraphStyle(name, fontName=font, fontSize=size, leading=leading,
                          textColor=colors.HexColor(color), splitLongWords=1,
                          allowWidows=0, allowOrphans=0, **kwargs)


def running(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor(RULE))
    canvas.setLineWidth(.65)
    for y in (H-46, 42):
        canvas.line(SIDE, y, W-SIDE, y)
    canvas.setFillColor(colors.HexColor(TEAL))
    canvas.setFont("Bold", 8.1)
    canvas.drawString(SIDE, H-35, "QWEN4   /   DFLASH2 CJK")
    canvas.setFillColor(colors.HexColor(SOFT))
    canvas.setFont("Sans", 8.1)
    canvas.drawRightString(W-SIDE, H-35, "TECHNICAL REPORT")
    canvas.drawString(SIDE, 26, "Anionex   /   Qwen4-35B-A3B")
    canvas.linkURL(REPO, (SIDE, 23, SIDE+120, 35), relative=0, thickness=0)
    canvas.setFont("Bold", 8.3)
    canvas.drawRightString(W-SIDE, 26, f"{doc.page:02d}")
    canvas.restoreState()


class Document(BaseDocTemplate):
    def afterFlowable(self, item):
        if not hasattr(item, "section"):
            return
        key, title, depth, in_contents = item.section
        self.canv.bookmarkHorizontalAbsolute(key, min(H, self.frame._y + item.height + 12))
        self.canv.addOutlineEntry(title, key, depth, closed=False)
        if in_contents:
            self.notify("TOCEntry", (0, rich(title), self.page, key))


def slug(s):
    return re.sub(r"[^\w -]", "", s.lower()).strip().replace(" ", "-")


def public_link(href):
    loc = urlsplit(href)
    if loc.scheme == "https" and loc.hostname and not loc.username and not loc.password:
        return safe_text(href)
    if href.startswith("#"):
        return "#" + slug(unquote(href[1:]))
    if loc.scheme or loc.netloc or loc.query or href.startswith("/"):
        raise ValueError("expected an HTTPS link or a relative repository path")
    file = (HERE / unquote(loc.path)).resolve()
    rel = file.relative_to(ROOT)
    if not file.exists() or any(part.startswith(".") for part in rel.parts):
        raise ValueError(f"missing or private repository link: {href}")
    url = f"{REPO}/{'tree' if file.is_dir() else 'blob'}/main/{quote(rel.as_posix())}"
    return url + ("#" + loc.fragment if loc.fragment else "")


def text_of(node):
    return "".join(t.content for t in node.walk() if t.type in {"text", "code_inline"})


def inline(node):
    def rec(t):
        if t.type == "text":
            return rich(t.content)
        if t.type == "code_inline":
            return '<font name="Mono" color="#164D61">' + rich(t.content, "Mono") + "</font>"
        if t.type in {"hardbreak", "softbreak"}:
            return "<br/>" if t.type == "hardbreak" else " "
        inside = "".join(map(rec, t.children))
        if t.type == "link":
            return f'<a color="{TEAL}" href="{escape(public_link(t.attrs["href"]))}"><u>{inside}</u></a>'
        if t.type in ("strong", "em"):
            tag = "b" if t.type == "strong" else "i"
            return f"<{tag}>{inside}</{tag}>"
        if t.type in ("paragraph", "inline", "td", "th", "heading"):
            return inside
        raise ValueError(f"unsupported inline Markdown: {t.type}")
    return rec(node)


def table(node):
    rows = [r.children for r in node.walk() if r.type == "tr"]
    n = len(rows[0])
    if n > 10 or any(len(r) != n for r in rows):
        raise ValueError("split tables wider than ten columns")
    size = 8.6 if n < 7 else 7.6
    weights = [min(19, max(5, max(len(text_of(c)) for c in col))**.65 + 2) for col in zip(*rows)]
    widths = [WIDTH*w/sum(weights) for w in weights]
    cells = []
    for i, row in enumerate(rows):
        data = []
        for c in row:
            align = {"text-align:right": TA_RIGHT, "text-align:center": TA_CENTER}.get(c.attrs.get("style"), TA_LEFT)
            ps = style("cell", size, size*1.38, "Sans" if i else "Bold",
                       INK if i else "#FFFFFF", alignment=align)
            data.append(Paragraph(inline(c), ps))
        cells.append(data)
    layout = TableStyle([("FONTNAME", (0, 0), (-1, -1), "Sans"),
                         ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                         ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F0F5F7")]),
                         ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                         ("LINEBELOW", (0, -1), (-1, -1), .7, colors.HexColor(RULE)),
                         ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)])
    return LongTable(cells, colWidths=widths, repeatRows=1, splitInRow=1, style=layout, spaceAfter=10)


def code(text):
    lines = []
    for line in text.expandtabs(4).rstrip("\n").split("\n"):
        while line:
            width = 0
            for i, char in enumerate(line):
                width += fonts.stringWidth(char, "SC" if CJK.fullmatch(char) else "Mono", 8.3)
                if width > WIDTH-24:
                    split = line.rfind(" ", 0, i)
                    end = split+1 if split > i//2 else i
                    lines.append(line[:end])
                    line = line[end:]
                    break
            else:
                break
        lines.append(line)
    markup = "<br/>".join(rich((line or " ").replace(" ", "\u00a0"), "Mono") for line in lines)
    return Paragraph(markup, style("code", 8.3, 12, "Mono", NAVY, leftIndent=10, rightIndent=10,
                     borderPadding=8, backColor=colors.HexColor("#EEF4F6"), spaceBefore=8, spaceAfter=16))


def story(source, out, assets):
    md = source.read_text(encoding="utf-8")
    nodes = SyntaxTreeNode(MarkdownIt("commonmark").enable("table").parse(safe_text(md))).children
    if not nodes or nodes[0].type != "heading" or nodes[0].tag != "h1":
        raise ValueError("start the report with one level-1 heading")
    title = text_of(nodes[0])
    items = [Paragraph(rich(title, "Serif"), style("title", 25, 31, "Serif", NAVY, spaceAfter=14))]
    toc = TableOfContents()
    toc.tableStyle = TableStyle(toc.tableStyle.getCommands() + [("FONTNAME", (0, 0), (-1, -1), "Sans")])
    toc.levelStyles = [style("toc", 10, 15, color=INK, rightIndent=26, spaceBefore=1)]
    toc.dotsMinLevel = 0
    chapters, seen = 0, set()

    def append(node, indent=0, bullet=None):
        nonlocal chapters
        kind = node.type
        if kind == "heading":
            s, level = text_of(node), int(node.tag[1])
            top = level == 2
            abstract = top and s in ("Abstract", "中文摘要")
            if not 2 <= level <= 4 or (abstract and chapters):
                raise ValueError("use H2 through H4 after the document title, with abstracts first")
            if top and not abstract:
                if not chapters:
                    items.extend([Paragraph("Contents", style("ct", 14, 19, "Bold", NAVY,
                                  spaceBefore=12, spaceAfter=5, keepWithNext=1)), toc, PageBreak()])
                chapters += 1
            key = slug(s)
            if key in seen or not key:
                raise ValueError(f"heading needs a unique anchor: {s}")
            seen.add(key)
            if abstract:
                ps = style("abstract", 12.2, 17, "Bold", TEAL, spaceBefore=8, spaceAfter=4, keepWithNext=1)
            else:
                ps = style("heading", 15.3 if top else 11.5, 21 if top else 16, "Bold", NAVY if top else TEAL,
                           spaceBefore=13 if top else 8, spaceAfter=5, keepWithNext=1)
            prefix = f'<font color="{TEAL}">{chapters:02d}&#160;&#160;</font>' if top and not abstract else ""
            p = Paragraph(prefix + rich(s, "Bold"), ps)
            p.section = (key, s, level-2, top and not abstract)
            items.append(p)
        elif kind == "paragraph":
            children = node.children[0].children
            if len(children) == 1 and children[0].type == "image":
                img = children[0]
                rel = Path(unquote(img.attrs["src"]))
                if rel.is_absolute() or ".." in rel.parts or rel.suffix.lower() != ".png":
                    raise ValueError("figures must be local relative PNGs")
                path = next((base / rel for base in (out, source.parent) if (base / rel).is_file()), None)
                if not path or path.is_symlink():
                    raise ValueError(f"missing figure or symlink: {rel}")
                assets[rel.as_posix()] = sha(path)
                art = Image(str(path))
                factor = min(WIDTH/art.imageWidth, (H-TOP-BOTTOM-95)/art.imageHeight)
                art.drawWidth, art.drawHeight = art.imageWidth*factor, art.imageHeight*factor
                art.spaceBefore, art.keepWithNext = 6, True
                caption = Paragraph(rich(img.content), style("caption", 8.7, 12.5, "Sans", SOFT, spaceBefore=4))
                items.extend([art, caption, Spacer(1, 10)])
                return
            chinese = len(CJK.findall(text_of(node))) and sum(len(x) for x in CJK.findall(text_of(node))) > 10
            ps = style("body", 10.3, 16.5 if chinese else 15.2, spaceAfter=7, leftIndent=indent,
                       bulletIndent=max(0, indent-15), bulletFontName="Bold", bulletFontSize=9,
                       bulletColor=colors.HexColor(TEAL), wordWrap="CJK" if chinese else None)
            items.append(Paragraph(inline(node), ps, bulletText=bullet))
        elif kind in ("ordered_list", "bullet_list"):
            for num, item in enumerate(node.children, int(node.attrs.get("start", 1))):
                label = f"{num}." if kind == "ordered_list" else "•"
                for i, child in enumerate(item.children):
                    append(child, indent+20, None if i else label)
        elif kind in ("fence", "code_block"):
            items.append(code(node.content))
        elif kind == "table":
            items.append(table(node))
        elif kind == "blockquote":
            for child in node.children:
                append(child, indent+16)
        elif kind == "hr":
            items.append(HRFlowable(width="100%", color=colors.HexColor(RULE), spaceBefore=7, spaceAfter=10))
        elif kind == "html_block" and re.fullmatch(r"\s*<!--.*?-->\s*", node.content, re.S):
            return
        else:
            raise ValueError(f"unsupported Markdown block: {kind}")

    for node in nodes[1:]:
        append(node)
    if not chapters:
        raise ValueError("at least one section is required")
    return title, items


def audit(pdf):
    reader = PdfReader(pdf)
    pages = len(reader.pages)
    texts = [page.extract_text() for page in reader.pages]
    if pages < 2 or not reader.outline or "Contents" not in texts[0] or any(len(t.strip()) < 60 for t in texts):
        raise ValueError("missing contents, outline or page body")
    links = [ref.get_object() for p in reader.pages for ref in p.get("/Annots", [])]
    urls = {str(a["/A"]["/URI"]) for a in links if "/A" in a and "/URI" in a["/A"]}
    internals = sum("/Dest" in a for a in links)
    page_ids = {page.indirect_reference.idnum for page in reader.pages}
    bad_dest = any(a["/Dest"][0].idnum not in page_ids for a in links if "/Dest" in a)
    if not internals or bad_dest or any(not u.startswith("https://") for u in urls):
        raise ValueError("missing internal links or non-public links")
    safe_text("\n".join(texts + list(urls)))
    report = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True, timeout=25, check=True)
    records = [line.split() for line in report.stdout.splitlines()[2:] if line.strip()]
    if not records or any(r[-5] != "yes" for r in records):
        raise ValueError("PDF contains an unembedded font")
    if any("中文摘要" in t for t in texts) and not any("NotoSansSC" in r[0] for r in records):
        raise ValueError("missing embedded Chinese font")
    xml = subprocess.run(["pdftotext", "-bbox", str(pdf), "-"], capture_output=True, timeout=30, check=True)
    words = ET.fromstring(xml.stdout).findall(".//{*}word")
    if not words:
        raise ValueError("no text boxes in PDF")
    for word in words:
        if (float(word.attrib["xMin"]) < SIDE-3 or float(word.attrib["xMax"]) > W-SIDE+3 or
                float(word.attrib["yMin"]) < 15 or float(word.attrib["yMax"]) > H-15):
            raise ValueError(f"word outside margins: {word.text}")
    return dict(pages=pages, internal_links=internals, unique_urls=len(urls),
                embedded_fonts=sorted({r[0].split("+")[-1] for r in records}))


def build(source, out, render):
    # ReportLab otherwise uses January 2000 in invariant mode. Use the project date.
    epoch = os.environ.setdefault("SOURCE_DATE_EPOCH", "1796745600")
    register_fonts()
    assets = {}
    title, flow = story(source, out, assets)
    with staging(out) as tmp:
        pdf = Path(tmp) / "REPORT.pdf"
        doc = Document(str(pdf), pagesize=A4, title=title, author="Anionex", invariant=1,
                       creator="Anionex technical report build",
                       subject="Speculative decoding for Qwen4-35B-A3B",
                       keywords="Qwen4, DFlash2, speculative decoding, CJK",
                       initialFontName="Sans", pageCompression=1)
        frame = Frame(SIDE, BOTTOM, WIDTH, H-TOP-BOTTOM, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        doc.addPageTemplates([PageTemplate(id="body", frames=[frame], onPage=running)])
        doc.multiBuild(flow)
        result = audit(pdf)
        if render:
            subprocess.run(["pdftoppm", "-png", "-scale-to", "1250", str(pdf), str(Path(tmp) / "page")],
                           timeout=180, check=True)
            if len(list(Path(tmp).glob("page-*.png"))) != result["pages"]:
                raise ValueError("incomplete page render")
        files = write_outputs(out, "REPORT.build.json", Path(tmp),
                              dict(markdown_sha256=sha(source), font_sha256=FONT_SHA, figures=assets,
                                   source_date_epoch=int(epoch), **result))
    print(json.dumps(dict(status="ok", pdf_sha256=files["REPORT.pdf"], **result)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=HERE / "REPORT.md")
    p.add_argument("--out", type=Path, default=ROOT / ".run/report-preview")
    p.add_argument("--clean", action="store_true")
    p.add_argument("--render", action="store_true", help="also render every page for visual review")
    a = p.parse_args()
    if a.clean:
        print(json.dumps({"removed": clean(a.out, "REPORT.build.json", r"REPORT\.pdf|page-[0-9]+\.png")}))
        return
    build(a.source, a.out, a.render)


if __name__ == "__main__":
    main()
