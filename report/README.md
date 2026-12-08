# Building the technical report

[REPORT.tex](REPORT.tex) is the source for both the two-column PDF and the GitHub and Hugging Face Markdown edition. Edit the text, equations, bibliography and captions in that file. [paper.sty](paper.sty) defines the page layout and typography. [latex.py](latex.py) compiles the paper, exports Markdown and checks both editions. [build.py](build.py) forwards the same command-line options to the LaTeX builder.

The model release includes a standalone copy of this directory for reading. Extract `reproduction.zip` or use the [source repository](https://github.com/Anionex/qwen4-dflash2-cjk) for the full scripts, evidence and source manifests. Run the commands below from its project root.

## Paper toolchain

The tested environment uses CPython 3.12, [Tectonic](https://tectonic-typesetting.github.io/en-US/) 0.17.0, [Pandoc](https://pandoc.org/installing.html) 3.10, curl and [Poppler](https://poppler.freedesktop.org/) 26.04.0. Make sure `tectonic`, `pandoc`, `curl`, `pdfinfo`, `pdffonts`, `pdftotext`, `pdfimages` and `pdftoppm` are on the executable search path. The Python paper builder uses the standard library. Regenerating the plots requires the additional packages described below.

```sh
python3 report/latex.py --render
```

The first build fetches the TeX resources used by the document from Tectonic's v33 bundle and checks the bundle index. It also retrieves the static [Noto Sans SC font](https://fonts.google.com/noto/specimen/Noto+Sans+SC) from [Google Fonts](https://fonts.gstatic.com/s/notosanssc/v41/k3kCo84MPvpLmixcA63oeAL7Iqp5IZJF9bmaG9_FnYw.ttf) under the [SIL Open Font License](https://openfontlicense.org/open-font-license-official-text/). The font SHA-256 is `450625c8d46ab3df97b7904ded955ec2746d17ec76740cb1e91d1ba63a0f89af`.

The local caches are `.run/latex/cache/` for TeX and `.run/report-cache/` for the font and Matplotlib. After the initial build, repeat it with `--offline` to require those resources locally. A new LaTeX package or math font may require another online build.

## Preview and release

The default build writes to `.run/latex/preview/`.

| File | Purpose |
| --- | --- |
| `REPORT.pdf` | Typeset paper with embedded fonts, numbered citations and linked references |
| `REPORT.md` | Markdown with both abstracts, tables, equations, figures, footnotes and bibliography when present |
| `REPORT.latex.json` | SHA-256 checksums for inputs and outputs, tool versions, labels, bibliography numbers and PDF checks |
| `figures/*.png` | Copies of the figures referenced by a preview outside the source directory |
| `page-*.png` | Page images for visual inspection, generated with `--render` |

The builder reads the settled LaTeX reference numbers before running Pandoc. It checks font embedding, text bounds, citation destinations, HTTPS annotations, figure resolution and the presence of both abstracts. Inspect every rendered page for table placement, legibility and unexpected breaks. The default PDF metadata timestamp is 9 December 2026 at midnight UTC+8. Set `SOURCE_DATE_EPOCH` to override it. Benchmark times come from the measurement logs.

```sh
python3 report/latex.py --offline --render
# After visual review, refresh the release files beside REPORT.tex.
python3 report/latex.py --offline --out report
```

The release command replaces `report/REPORT.pdf`, `report/REPORT.md` and `report/REPORT.latex.json`. It uses the source PNGs in place. Keep the page renders in the preview directory.

### Source conventions

Keep the two-column article class, the `paper` package, a single title, the author Anionex, and the `abstract` and `zhabstract` environments. Use ordinary LaTeX sections, `\footnote`, `\href` with an HTTPS target, inline math, `equation`, `\label`, `\ref` and `\eqref`. Use `\cite{key}` with numbered `\bibitem{key}` entries in `thebibliography`. Start any appendices with `\appendix`.

Give every figure and table a caption followed by a unique label. Use `figure*` or `table*` for full-width material. For Markdown export, use a single `tabular`, `tabular*` or `tabularx` grid per table and simple column specifications. Check the generated Markdown after adding new LaTeX constructs. The exporter handles the conventions used in this paper.

Reference each figure by its relative PNG path, for example `\includegraphics[width=\textwidth]{figures/throughput.png}`. The PDF check requires at least 300 pixels per inch at the embedded size. The default plot width of 2,112 pixels provides approximately 305 pixels per inch across the 6.92-inch text area.

## Rebuilding figures

The pilot and scaling figures read the committed validation ledgers. Run `python report/screening.py` and `python report/scaling.py` in the plotting environment below. The scaling script checks all three optimizer schedules and checkpoint hashes. Use `--clean` on either script to remove its own unmodified outputs before rebuilding.

Install the pinned Matplotlib environment separately from the model training environment.

```sh
uv venv --python 3.12 .run/plot-env
PY=.run/plot-env/bin/python
uv pip sync --python "$PY" report/requirements.txt
uv pip check --python "$PY"
```

Run `"$PY" report/screening.py` to regenerate the two-panel screening figure from [the paired pilot estimates](https://github.com/Anionex/qwen4-dflash2-cjk/blob/v1.0.0/evidence/pilot/rank-early.json) and [the per-position replay](https://github.com/Anionex/qwen4-dflash2-cjk/blob/v1.0.0/evidence/vprefix/report-96-128-192.json). The figure records each source hash and all plotted counts in `figures/screening.values.json`. The `--clean` flag removes only its matching outputs after checksum verification.

Run `"$PY" report/replay.py` to regenerate the comparison of [captured and recomputed states](https://github.com/Anionex/qwen4-dflash2-cjk/blob/v1.0.0/evidence/live-val128/README.md). The script pairs the requests, checks counts and replays 10,000 stratified bootstrap draws. The interval concerns the difference in mismatch rates, in percentage points. Run `"$PY" report/finalists.py evidence/online/selection.json` for the [online validation rule](https://github.com/Anionex/qwen4-dflash2-cjk/blob/v1.0.0/scripts/select_online.py). Both scripts accept `--clean` and verify their generated files before removal.

Regenerate the release comparison charts with the confirmed test summaries. The desktop and mobile versions use separate axis scales for the two machines. Modes are ordered by within-device Chinese throughput. The five-mode language chart uses the original server reducer output.

```sh
"$PY" report/overview.py evidence/summary/results.json
"$PY" report/overview.py evidence/summary/results.json --mobile
"$PY" report/plot.py evidence/server/report-greedy.json --metric tokens_s \
  --unit 'output tokens/s' --title 'End-to-end throughput' --groups zh ja ko en code \
  --modes ar mtp original incoai candidate --out report/figures/throughput
```

[plot.py](plot.py) accepts the JSON output of the [server reducer](https://github.com/Anionex/qwen4-dflash2-cjk/blob/v1.0.0/scripts/bench_report.py) or the [Mac reducer](https://github.com/Anionex/qwen4-dflash2-cjk/blob/v1.0.0/scripts/mac_report.py). Set `SERVER` or `MAC` to the corresponding timing summary. Choose modes present in that summary. Process each platform, sampling policy and context profile separately.

```sh
"$PY" report/plot.py "$SERVER" --metric tokens_s --unit 'output tokens/s' \
    --title 'End-to-end throughput' --groups zh ja ko en code \
    --modes ar mtp original incoai candidate --out .run/latex/plots/throughput
"$PY" report/plot.py "$SERVER" --metric al --unit 'tokens per verification' \
    --title 'Acceptance length' --modes mtp original incoai candidate \
    --out .run/latex/plots/acceptance
"$PY" report/plot.py "$MAC" --metric e2e_tps --relative original \
    --title 'Throughput relative to the original draft' --modes candidate \
    --out .run/latex/plots/mac-change
```

For reducer summaries, each marker and printed value shows the pooled estimate. The line spans the minimum and maximum trial estimates. With `--relative MODE`, the center is the percentage change in the pooled estimates and the range uses paired trial changes. These ranges describe variation between runs. Confidence intervals require a separate analysis. Omit target-only decoding from AL plots because it has no verification step.

For other metrics, supply UTF-8 TSV columns `lang`, `mode`, `trial` and the selected metric, or a JSON array with those keys. Use one aggregate per group, mode and trial. The center for these inputs is the arithmetic mean across trials. The reader rejects duplicate cells, incomplete repeat grids and undefined values. Use `--groups` for specific scenario or context keys.

The plotter writes an SVG, a PNG and a `.values.json` with the exact plotted values, options, input hash and both image hashes. To prepare a release figure, use an output stem such as `report/figures/throughput` and keep all three files with the corresponding measurement summary. To redraw a chart from an existing manifest and verify both image hashes, run the following command with the manifest produced above.

```sh
"$PY" report/plot.py --replay .run/latex/plots/throughput.values.json \
    --out .run/latex/replay/throughput
```

## Tests and cleanup

Run the tests after warming the TeX cache and installing the plot dependencies. The integration test compiles the real paper offline, cleans a temporary output directory and checks that rebuilding through the compatibility entry point produces identical files. The figure tests use public tensor round-trip counts to exercise the supported input formats. Check the test log for skipped tests when tools or caches are unavailable.

```sh
"$PY" -m unittest discover -s tests -p 'test_report*.py' -v
python3 report/latex.py --clean
python3 report/latex.py --offline --render
"$PY" report/plot.py --out .run/latex/plots/throughput --clean
```

Use the same output directory or plot stem for cleanup as for the build. Cleanup checks the recorded hashes and refuses to remove edited outputs. It preserves the LaTeX sources, dependencies, caches and unrelated files.
