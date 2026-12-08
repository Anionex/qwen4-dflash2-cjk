"""Build PDF and GitHub Markdown from REPORT.tex. See --help for native dependencies."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from artifacts import CACHE, HERE, ROOT, clean, safe_text, sha, staging

WORK = ROOT / ".run/latex"
FONT = "NotoSansSC-Regular.ttf"
FONT_SHA = "450625c8d46ab3df97b7904ded955ec2746d17ec76740cb1e91d1ba63a0f89af"
FONT_URL = "https://fonts.gstatic.com/s/notosanssc/v41/k3kCo84MPvpLmixcA63oeAL7Iqp5IZJF9bmaG9_FnYw.ttf"
MARKER = "REPORT.latex.json"
GRAPHICS = re.compile(r"\\includegraphics\s*(?:\[[^]]*\])?\s*\{([^{}]+)\}")
LABEL = re.compile(r"\\label\s*\{([A-Za-z0-9_.:-]+)\}")
PANDOC = ["pandoc", "--sandbox", "-f", "latex", "-t", "gfm-tex_math_gfm+tex_math_dollars",
          "--shift-heading-level-by=1", "--wrap=none"]


def run(cmd, *, cwd=None, data=None, env=None, timeout=60):
    proc = subprocess.run(cmd, cwd=cwd, input=data, capture_output=True, text=True,
                          env=env, timeout=timeout, encoding="utf-8", errors="replace")
    if proc.returncode:
        raise ValueError(f"{cmd[0]} failed\n{(proc.stdout+proc.stderr)[-2500:]}")
    return proc.stdout


def get_font(offline):
    path = CACHE / FONT
    if not path.exists() and not offline:
        with staging(CACHE) as tmp:
            new = Path(tmp) / FONT
            run(["curl", "-qfsSL", "--proto", "=https", "--proto-redir", "=https",
                 "--connect-timeout", "8", "--max-time", "45", "--retry", "2",
                 FONT_URL, "-o", str(new)], timeout=150)
            if sha(new) != FONT_SHA:
                raise ValueError("Noto Sans SC checksum mismatch")
            new.replace(path)
    if not path.exists() or sha(path) != FONT_SHA:
        raise ValueError("the pinned Noto Sans SC font is unavailable or changed")
    return path


def argument(text, pos):
    """Read one braced TeX argument, including nested groups and escaped braces."""
    if pos >= len(text) or text[pos] != "{":
        raise ValueError("expected a braced LaTeX argument")
    depth, i = 1, pos+1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == "{":
            depth += 1
        if text[i] == "}":
            depth -= 1
            if not depth:
                return text[pos+1:i], i+1
        i += 1
    raise ValueError("unclosed LaTeX group")


def command(text, name):
    match = re.search(r"\\"+name+r"\s*(?:\[[^]]*\])?\s*(?=\{)", text)
    if not match:
        raise ValueError(f"missing \\{name}")
    return argument(text, match.end())[0]


def aux_numbers(aux):
    labels = dict(re.findall(r"(?m)^\\newlabel\{([^{}]+)\}\{\{([^{}]*)\}", aux))
    bib = dict(re.findall(r"(?m)^\\bibcite\{([^{}]+)\}\{(\d+)\}", aux))
    return labels, bib


def anchor(key):
    if not re.fullmatch(r"[A-Za-z0-9_.:-]+", key):
        raise ValueError(f"unsupported label {key!r}")
    return "paper-" + key.replace(":", "-")


def markdown(tex, aux):
    """Let Pandoc handle typography and tables. Reuse TeX's settled references and numbers."""
    labels, bib = aux_numbers(aux)
    tex = re.sub(r"(?m)^[ \t]*%[^\n]*", "", tex)
    title, author = command(tex, "title"), command(tex, "author")
    text = tex.split(r"\begin{document}", 1)[1].split(r"\end{document}", 1)[0]
    text = text.replace(r"\maketitle", "")
    fragments, targets, links = {}, set(), set()

    def literal(value):
        key = f"QWENPAPERFRAGMENT{len(fragments):05d}END"
        if key in tex:
            raise ValueError("reserved Markdown conversion marker in LaTeX input")
        fragments[key] = value
        return key

    def target(key):
        tag = anchor(key)
        if tag in targets:
            raise ValueError(f"duplicate anchor: {key}")
        targets.add(tag)
        return "\n\n" + literal(f'<a id="{tag}"></a>') + "\n\n"

    def link(key, label):
        tag = anchor(key)
        links.add(tag)
        return f"[{label}](#{tag})"

    def citation(match):
        items = [s.strip() for s in match[1].split(",")]
        return literal("[" + ", ".join(link("bib-"+k, bib[k]) for k in items) + "]")

    def reference(match):
        kind, key = match.groups()
        number = labels[key]
        return literal(link(key, f"({number})" if kind == "eqref" else number))

    def bibliography(match):
        blocks = ["\n\n\\section*{References}\n"]
        entries = re.split(r"\\bibitem\s*(?:\[[^]]*\])?\s*\{([^{}]+)\}", match[1])
        if len(entries) == 1:
            raise ValueError("empty bibliography")
        for k, paragraph in zip(entries[1::2], entries[2::2]):
            blocks += [target("bib-"+k), literal("**["+bib[k]+"]**"), " ", paragraph.strip(), "\n\n"]
        return "".join(blocks)

    def equation(match):
        expr = match[2].strip()
        label = LABEL.search(expr)
        prefix = ""
        if label:
            k = label[1]
            prefix = target(k)
            expr = LABEL.sub("", expr).strip() + r"\tag{" + labels[k] + "}"
        return prefix + "\n\n" + literal("$$\n"+expr+"\n$$") + "\n\n"

    def floating(match):
        kind, block = match[1].rstrip("*"), match[2]
        label = LABEL.search(block)
        if not label:
            raise ValueError(f"give each {kind} a label after its caption")
        key = label[1]
        num = labels[key]
        caption = command(block, "caption")
        prefix = target(key)
        heading = f"\\textbf{{{kind.title()} {num}.}} {caption}"
        if kind == "figure":
            pics = GRAPHICS.findall(block)
            if not pics:
                raise ValueError("each figure needs a PNG includegraphics command")
            lines = [literal(f"![Figure {num}]({p})") for p in pics]
            return prefix + "\n\n".join(lines) + "\n\n" + heading + "\n\n"
        tab = re.search(r"\\begin\{(tabular\*?|tabularx)\}(.*?)\\end\{\1\}", block, re.S)
        if not tab:
            raise ValueError("expected a tabular, tabular* or tabularx table")
        body = tab[2].lstrip()
        if tab[1] != "tabular":
            body = body[argument(body, 0)[1]:].lstrip()
        spec, after = argument(body, 0)
        spec = re.sub(r"@\{\\extracolsep\{[^{}]*\}\}|@\{\}", "", spec).replace("X", "l")
        framed = "\\begin{tabular}{" + spec + "}" + body[after:] + "\\end{tabular}"
        return prefix + heading + "\n\n" + framed + "\n\n"

    for env, heading in (("abstract", "Abstract"), ("zhabstract", "中文摘要")):
        text = text.replace("\\begin{"+env+"}", "\n\n\\section*{"+heading+"}\n\n")
        text = text.replace("\\end{"+env+"}", "\n\n")
    text = re.sub(r"\\begin\{thebibliography\}\s*\{[^}]*\}(.*?)\\end\{thebibliography\}",
                  bibliography, text, flags=re.S)
    text = re.sub(r"\\begin\{(figure\*?|table\*?)\}(.*?)\\end\{\1\}", floating, text, flags=re.S)
    text = re.sub(r"\\begin\{(equation\*?)\}(.*?)\\end\{\1\}", equation, text, flags=re.S)
    if r"\appendix" in text:
        front, end = text.split(r"\appendix", 1)
        counter = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        end = re.sub(r"\\section\s*\{", lambda _: "\\section{Appendix "+next(counter)+". ", end)
        text = front + "\n\n" + end
    text = re.sub(r"\\cite\s*\{([^{}]+)\}", citation, text)
    text = re.sub(r"\\(eqref|ref)\s*\{([^{}]+)\}", reference, text)
    text = re.sub(r"(\\(?:sub)*section\*?\s*\{[^{}]+\})\s*\\label\{([A-Za-z0-9_.:-]+)\}",
                  lambda m: target(m[2])+m[1]+"\n\n", text)
    text = LABEL.sub(lambda m: target(m[1]), text)
    if links - targets:
        raise ValueError(f"unresolved Markdown destinations: {sorted(links-targets)}")
    header = "\\section*{"+title.replace(r"\\", " ")+"}\n\n\\textbf{"+author+"}\n\n"
    converted = run(PANDOC, data=header+text).replace("\u00a0", " ")
    converted = re.sub(r"\A## ", "# ", converted, count=1)
    for key, value in fragments.items():
        if converted.count(key) != 1:
            raise ValueError(f"Pandoc lost or duplicated a figure, formula, caption or reference: {key}")
        converted = converted.replace(key, value)
    if not converted.startswith("# ") or any(h not in converted for h in ("## Abstract", "## 中文摘要")):
        raise ValueError("missing title or bilingual abstracts after Markdown conversion")
    if r"\begin{table" in converted or "QWENPAPERFRAGMENT" in converted:
        raise ValueError("unconverted content in Markdown")
    return safe_text(converted.strip()+"\n")


BUNDLE = "https://relay.fullyjustified.net/default_bundle_v33.tar"
BUNDLE_ID = "6ffe055852f8faf66c0acbe1a7fb27f87b869a90bad1204f3bf4d9683f597c7c"
INDEX_SHA = "0fb434b0fa5fdebea7f767ed9c31939c99a780d6f95cd3f540aae55910bb5697"
OUTPUT_PATTERN = r"REPORT\.(?:md|pdf)|page-[0-9]+\.png|figures/[A-Za-z0-9._-]+\.png"


def check_pdf(work, tex, aux, figures):
    pdf = work / "REPORT.pdf"
    log = (work / "REPORT.log").read_text(encoding="utf-8", errors="replace")
    issues = re.findall(r"(?im)^.*(?:Missing character:|undefined references|undefined citations|"
                        r"multiply-defined labels|LaTeX (?:Error|Warning): (?:Citation|Reference) .*undefined).*$", log)
    issues.extend(s for s, n in re.findall(r"(Overfull \\[hv]box \(([0-9.]+)pt[^\n]*)", log) if float(n) > 1)
    if issues:
        raise ValueError("LaTeX layout or reference issues: " + " | ".join(issues[:10]))
    dep = (work / "deps.mk").read_text(encoding="utf-8").split(" : ", 1)[-1]
    deps = set(dep.replace("\\\n", " ").split())
    needed = {"REPORT.tex", "paper.sty", FONT, *figures}
    if not needed.issubset(deps):
        raise ValueError(f"missing compiler dependencies: {sorted(needed-deps)}")
    font_lines = run(["pdffonts", str(pdf)]).splitlines()[2:]
    fonts = [line.split() for line in font_lines if line.strip()]
    if not any("NotoSansSC" in f[0] for f in fonts) or any(f[-5] != "yes" for f in fonts):
        raise ValueError("missing CJK font or non-embedded font")
    doc = safe_text(run(["pdftotext", "-layout", str(pdf), "-"]))
    if any(x not in doc for x in ("Abstract", "中文摘要", "Anionex")):
        raise ValueError("missing abstract, Chinese text or author in PDF")
    info = safe_text(run(["pdfinfo", str(pdf)]))
    if not re.search(r"(?m)^Author:\s+Anionex\s*$", info):
        raise ValueError("missing PDF author metadata")
    pages = int(re.search(r"(?m)^Pages:\s+(\d+)", info)[1])
    xml = ET.fromstring(run(["pdftotext", "-bbox", str(pdf), "-"]))
    if len(xml.findall(".//{*}page")) != pages or not xml.findall(".//{*}word"):
        raise ValueError("incomplete PDF text extraction")
    for word in xml.findall(".//{*}word"):
        if (float(word.get("xMin")) < 53 or float(word.get("xMax")) > 559
                or float(word.get("yMin")) < 24 or float(word.get("yMax")) > 774):
            raise ValueError("text extends outside the page margins")
    urls = {line.split(None, 2)[2].strip() for line in run(["pdfinfo", "-url", str(pdf)]).splitlines()[1:]
            if "Annotation" in line}
    if any(not url.startswith("https://") for url in urls):
        raise ValueError("non-HTTPS PDF link")
    safe_text("\n".join(urls))
    expected = {s.replace(r"\_", "_").replace(r"\%", "%").replace(r"\&", "&")
                for s in re.findall(r"\\(?:href|url)\{([^{}]+)\}", tex)}
    if expected - urls:
        raise ValueError(f"unresolved URL annotations: {sorted(expected-urls)}")
    labels, bibliography = aux_numbers(aux)
    destinations = run(["pdfinfo", "-dests", str(pdf)])
    if any('"cite.' + key + '"' not in destinations for key in bibliography):
        raise ValueError("a citation destination is missing from the PDF")
    images = [line.split() for line in run(["pdfimages", "-list", str(pdf)]).splitlines()[2:] if line.strip()]
    resolutions = [min(int(line[12]), int(line[13])) for line in images if line[2] == "image"]
    if figures and (len(resolutions) < len(figures) or min(resolutions) < 300):
        raise ValueError(f"missing figure or effective image resolution below 300 dpi: {resolutions}")
    return dict(pages=pages, labels=labels, bibliography=bibliography, unique_urls=len(urls),
                figures_dpi=resolutions, fonts=sorted({f[0].split("+")[-1] for f in fonts}))


def compile_project(source, work, offline, epoch):
    tex = safe_text(source.read_text(encoding="utf-8"))
    if not re.search(r"\\documentclass\[[^]]*twocolumn[^]]*\]\{article\}", tex):
        raise ValueError("expected the two-column article class")
    if any(token not in tex for token in (r"\usepackage{paper}", r"\begin{document}", r"\end{document}")):
        raise ValueError("missing the paper style or document environment")
    cache = WORK / "cache"
    index = cache / "bundles/data" / (BUNDLE_ID+".index")
    if (offline or index.exists()) and (not index.is_file() or sha(index) != INDEX_SHA):
        raise ValueError("v33 TeX resource index unavailable or changed, run the initial online build")
    font = get_font(offline)
    style = HERE / "paper.sty"
    (work / "REPORT.tex").write_text(tex, encoding="utf-8")
    shutil.copyfile(style, work / "paper.sty")
    shutil.copyfile(font, work / FONT)
    figures = {}
    for rel in GRAPHICS.findall(tex):
        if not re.fullmatch(r"figures/[A-Za-z0-9._-]+\.png", rel):
            raise ValueError("use a repository-relative PNG in figures/")
        original = source.parent / rel
        if original.is_symlink() or original.parent.is_symlink() or not original.is_file():
            raise ValueError(f"figure missing or linked: {rel}")
        (work / rel).parent.mkdir(exist_ok=True)
        shutil.copyfile(original, work / rel)
        figures[rel] = sha(work / rel)
    env = dict(os.environ, TECTONIC_CACHE_DIR=str(cache), SOURCE_DATE_EPOCH=str(epoch))
    cmd = ["tectonic", "--untrusted", "--keep-logs", "--keep-intermediates",
           "--makefile-rules", "deps.mk", "--bundle", BUNDLE]
    if offline:
        cmd.append("--only-cached")
    run([*cmd, "REPORT.tex"], cwd=work, env=env, timeout=90 if offline else 900)
    if not index.is_file() or sha(index) != INDEX_SHA:
        raise ValueError("unexpected TeX bundle index")
    aux = (work / "REPORT.aux").read_text(encoding="utf-8")
    details = check_pdf(work, tex, aux, figures)
    md = markdown(tex, aux)
    (work / "REPORT.md").write_text(md, encoding="utf-8")
    return dict(source_sha256=sha(work/"REPORT.tex"), style_sha256=sha(work/"paper.sty"),
                font_sha256=FONT_SHA, source_date_epoch=epoch, figures=figures,
                tectonic=run(["tectonic", "--version"]).strip(), bundle=BUNDLE_ID,
                pandoc=run(["pandoc", "--version"]).splitlines()[0], **details)


def install(work, source, out, result, render):
    """Copy figures for a standalone preview. Never make source figures cleanup targets."""
    names = ["REPORT.pdf", "REPORT.md"]
    if render:
        run(["pdftoppm", "-png", "-scale-to", "1500", str(work/"REPORT.pdf"), str(work/"page")], timeout=180)
        renders = sorted(p.name for p in work.glob("page-*.png"))
        if len(renders) != result["pages"]:
            raise ValueError("incomplete page rendering")
        names.extend(renders)
    if source.parent.resolve() != out.resolve():
        names.extend(result["figures"])
    files = {name: sha(work/name) for name in names}
    previous = {}
    if (out / MARKER).is_file():
        old = json.loads((out / MARKER).read_text(encoding="utf-8"))
        if old.get("tool") != "qwen4-dflash2-cjk/report":
            raise ValueError("different build manifest at destination")
        previous = old["files"]
    stale = set(previous) - set(files)
    for name in stale:
        if not re.fullmatch(r"page-[0-9]+\.png|figures/[A-Za-z0-9._-]+\.png", name):
            raise ValueError("unknown previous artifact")
        if name.startswith("figures/") and source.parent.resolve() == out.resolve():
            raise ValueError("refusing to remove a source figure")
        p = out/name
        if p.is_symlink() or (p.exists() and sha(p) != previous[name]):
            raise ValueError(f"changed previous output: {name}")
    for name in names:
        p = out/name
        if p.is_symlink() or (name.startswith("figures/") and p.exists() and
                             sha(p) not in (files[name], previous.get(name))):
            raise ValueError(f"refusing to replace an unrelated figure or link: {name}")
    record = dict(tool="qwen4-dflash2-cjk/report", files=files, **result)
    (work / MARKER).write_text(safe_text(json.dumps(record, indent=2, ensure_ascii=False)+"\n"), encoding="utf-8")
    with staging(out) as tmp:
        for name in [*files, MARKER]:
            dest = Path(tmp)/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(work/name, dest)
        for name in files:
            (out/name).parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp)/name).replace(out/name)
        for name in stale:
            (out/name).unlink(missing_ok=True)
        (Path(tmp)/MARKER).replace(out/MARKER)
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        "Requires Tectonic 0.17, Pandoc 3.10, Poppler and curl. The first run downloads only "
        "the required TeX resources and a SHA-256-checked Noto Sans SC font. "
        "Run with --offline --render to inspect a local preview. "
        "Use --out report only for a reviewed release."))
    p.add_argument("--source", type=Path, default=HERE/"REPORT.tex")
    p.add_argument("--out", type=Path, default=WORK/"preview")
    p.add_argument("--offline", action="store_true", help="require the local TeX and font caches")
    p.add_argument("--render", action="store_true", help="also render the PDF pages as PNGs for visual review")
    p.add_argument("--clean", action="store_true", help="remove only unchanged files owned by this build")
    a = p.parse_args()
    if (a.out/"figures").is_symlink() or (a.out/MARKER).is_symlink():
        p.error("refusing a linked figure directory or manifest")
    try:
        if a.clean:
            print(json.dumps(dict(removed=clean(a.out, MARKER, OUTPUT_PATTERN))))
            return
        WORK.mkdir(parents=True, exist_ok=True)
        epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "1796745600"))
        with tempfile.TemporaryDirectory(prefix="typeset-", dir=WORK) as temp:
            context = Path(temp)
            result = compile_project(a.source, context, a.offline, epoch)
            files = install(context, a.source, a.out, result, a.render)
        print(json.dumps(dict(status="ok", pages=result["pages"], labels=len(result["labels"]),
                              references=len(result["bibliography"]), urls=result["unique_urls"],
                              figures_dpi=result["figures_dpi"], files=files)))
    except (ValueError, OSError, KeyError, subprocess.TimeoutExpired) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
