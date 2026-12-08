"""The integration test uses only a prewarmed TeX cache and a temporary output directory."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"report"))
import latex

TOOLS = ("pandoc", "tectonic", "pdffonts", "pdftotext", "pdfinfo", "pdfimages", "pdftoppm")
INDEX = latex.WORK / "cache/bundles/data" / (latex.BUNDLE_ID+".index")
READY = all(shutil.which(tool) for tool in TOOLS) and INDEX.is_file() and (latex.CACHE/latex.FONT).is_file()


class LatexTests(unittest.TestCase):
    def test_compatibility_entry_point(self):
        proc = subprocess.run([sys.executable, "-B", str(ROOT/"report/build.py"), "--help"],
                              capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for option in ("--offline", "--render", "--clean", "--source", "--out"):
            self.assertIn(option, proc.stdout)

    def test_balanced_command(self):
        self.assertEqual(latex.command(r"\caption[Short]{A \textbf{long} caption \{one\}}", "caption"),
                         r"A \textbf{long} caption \{one\}")
        with self.assertRaises(ValueError):
            latex.command(r"\title{Missing", "title")
        with self.assertRaises(ValueError):
            latex.anchor("../../local")

    def test_reference_numbers_come_from_aux(self):
        aux = "\\newlabel{eq:f}{{3}{9}{Result}{equation.1.3}{}}\n\\bibcite{source}{7}"
        self.assertEqual(latex.aux_numbers(aux), ({"eq:f": "3"}, {"source": "7"}))

    @unittest.skipUnless(shutil.which("pandoc"), "Pandoc is needed to test Markdown export")
    def test_markdown_roundtrip(self):
        tex = r"""\title{Technical report}\author{Anionex}
\begin{document}\maketitle
\begin{abstract}An abstract.\end{abstract}
\begin{zhabstract}中文正文。\end{zhabstract}
\section{Section}\label{sec:one}
See Eq.~\eqref{eq:f}, Table~\ref{tab:f}, Figure~\ref{fig:f}, and \cite{source}.
\href{https://example.org/paper}{Short link}\footnote{Numbered note.}
\begin{equation}f(x)=x^2\label{eq:f}\end{equation}
\begin{table*}[t]\caption{An \emph{example} table.}\label{tab:f}
\begin{tabular}{ll}\toprule Name & Value \\ \midrule A & B \\ \bottomrule\end{tabular}
\end{table*}
\begin{figure*}[t]\includegraphics[width=\textwidth]{figures/panel.png}
\caption{See Section~\ref{sec:one}.}\label{fig:f}\end{figure*}
\begin{thebibliography}{9}\bibitem{source} Verified title.\end{thebibliography}
\appendix\section{Details}\label{ap:d}
\end{document}"""
        aux = "\n".join("\\newlabel{"+k+"}{{"+n+"}{1}{}{}{}}" for k, n in
                        (("sec:one","1"), ("eq:f","3"), ("tab:f","2"), ("fig:f","4"), ("ap:d","A")))
        aux += "\n\\bibcite{source}{7}\n"
        md = latex.markdown(tex, aux)
        for text in ("# Technical report", "## Abstract", "## 中文摘要", "中文正文。",
                     "[(3)](#paper-eq-f)", r"\tag{3}", "[7](#paper-bib-source)",
                     "Table 2.", "An *example* table.", "![Figure 4](figures/panel.png)",
                     "[1](#paper-sec-one)", "[Short link](https://example.org/paper)",
                     "[^1]: Numbered note.", "## References", "## Appendix A. Details"):
            self.assertIn(text, md)
        self.assertNotIn("QWENPAPERFRAGMENT", md)
        self.assertNotIn("data-reference", md)
        self.assertGreaterEqual(md.count("\n|"), 3)
        with self.assertRaisesRegex(ValueError, "duplicate anchor"):
            latex.markdown(tex.replace(r"\appendix", r"\label{eq:f}\appendix"), aux)

    @unittest.skipUnless(READY, "prewarm the report with python report/latex.py --render")
    def test_real_offline_build_clean_rebuild(self):
        with tempfile.TemporaryDirectory(dir=latex.WORK) as raw:
            out = Path(raw)/"preview"
            out.mkdir()
            keep = out/"unrelated.txt"
            keep.write_text("keep")
            cmd = [sys.executable, "-B", str(ROOT/"report/latex.py"), "--offline", "--out", str(out), "--render"]

            def invoke(*extra):
                proc = subprocess.run([*cmd, *extra], capture_output=True, text=True, timeout=130)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                return json.loads(proc.stdout)

            first = invoke()
            self.assertGreater(first["pages"], 0)
            self.assertGreater(first["references"], 1)
            self.assertTrue((out/"REPORT.pdf").read_bytes().startswith(b"%PDF-"))
            meta = json.loads((out/latex.MARKER).read_text())
            self.assertIn("NotoSansSC-Regular", meta["fonts"])
            self.assertEqual(meta["source_sha256"], latex.sha(ROOT/"report/REPORT.tex"))
            self.assertEqual(meta["style_sha256"], latex.sha(ROOT/"report/paper.sty"))
            for name, checksum in first["files"].items():
                self.assertEqual(latex.sha(out/name), checksum)
            invoke("--clean")
            self.assertEqual(keep.read_text(), "keep")
            self.assertEqual([f for f in out.rglob("*") if f.is_file()], [keep])
            cmd[2] = str(ROOT/"report/build.py")
            self.assertEqual(first, invoke())
            (out/"REPORT.md").write_text("manual edit")
            fail = subprocess.run([*cmd, "--clean"], capture_output=True, text=True, timeout=15)
            self.assertNotEqual(fail.returncode, 0)
            self.assertIn("changed output", fail.stderr)
            self.assertEqual((out/"REPORT.md").read_text(), "manual edit")
            self.assertTrue((out/"REPORT.pdf").is_file())


if __name__ == "__main__":
    unittest.main()
