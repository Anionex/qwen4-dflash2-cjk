# Rebuilding the technical report

The Markdown file [REPORT.md](REPORT.md) is the canonical text. The same file renders on GitHub and Hugging Face. Figures can be regenerated independently from the public evaluation summaries.

## Environment

Use CPython 3.12, curl and Poppler (the commands `pdffonts`, `pdftotext` and `pdftoppm`). Install the native tools with `brew install poppler curl` on macOS or `apt install poppler-utils curl` on Debian or Ubuntu. Run these commands at the repository root.

```sh
uv venv --python 3.12 .run/report-env
uv pip sync --python .run/report-env/bin/python report/requirements.txt
export PYTHONDONTWRITEBYTECODE=1
PY=.run/report-env/bin/python
"$PY" report/build.py --render
```

The default directory is `.run/report-preview/`. Inspect every `page-*.png` before release. The PDF includes bookmarks, linked contents, HTTPS references, section anchors, page numbers and embedded fonts. The build checks document structure, destinations, fonts and word positions before installing the PDF. `REPORT.build.json` records the input and output checksums. Run `"$PY" report/build.py --out report` only when ready to refresh the release PDF. Keep review renders out of the release directory.

For reproducibility, PDF metadata uses the project date, 9 December 2026 at midnight UTC+8, unless `SOURCE_DATE_EPOCH` is set. The manifest records this value. Measurement times come from the benchmark logs.

The first build fetches the static [Noto Sans SC](https://fonts.google.com/noto/specimen/Noto+Sans+SC) TrueType face from [Google Fonts](https://fonts.gstatic.com/s/notosanssc/v41/k3kCo84MPvpLmixcA63oeAL7Iqp5IZJF9bmaG9_FnYw.ttf) under the [SIL Open Font License](https://openfontlicense.org/open-font-license-official-text/). The verified copy in `.run/report-cache/NotoSansSC-Regular.ttf` supports subsequent offline builds. Its SHA-256 is `450625c8d46ab3df97b7904ded955ec2746d17ec76740cb1e91d1ba63a0f89af`. The pinned Matplotlib package provides the DejaVu text and code faces. No system font selection is needed.

## Figures

The plotting command accepts the original output of [the server reducer](../scripts/bench_report.py) or [the Mac reducer](../scripts/mac_report.py). Run each platform, sampling policy and context profile separately. Set `SERVER` or `MAC` to the corresponding public timing summary. These examples write previews. Change the output stem to `report/figures/NAME` to prepare a reviewed release figure.

```sh
"$PY" report/plot.py "$SERVER" --metric tokens_s --unit 'output tokens/s' \
    --title 'End-to-end throughput' --groups zh ja ko en code \
    --modes ar mtp original incoai candidate --out .run/report-preview/figures/throughput
"$PY" report/plot.py "$SERVER" --metric al --unit 'tokens per verification' \
    --title 'Acceptance length' --modes mtp original incoai candidate \
    --out .run/report-preview/figures/acceptance
"$PY" report/plot.py "$MAC" --metric e2e_tps --relative original \
    --title 'Throughput relative to the original draft' --modes candidate \
    --out .run/report-preview/figures/mac-change
```

The marker and printed value use each reducer's pooled estimate. The line spans the smallest and largest trial estimates. With `--relative MODE`, the center is the percentage change in pooled estimates and the endpoints use paired per-trial percentage changes. A range with only one trial collapses to the point. These ranges describe repeated measurements. Confidence intervals require a separate uncertainty analysis. Omit the target-only mode from AL plots because it has no verification step.

For other metrics use a UTF-8 TSV header `lang`, `mode`, `trial` and one or more metric columns, or a JSON array of objects with those keys. Supply one aggregate value per group, mode and trial. For this format the center is the arithmetic mean across trials. The reader rejects duplicate cells, incomplete repeat grids and undefined values. Use `--groups` to select existing scenario or context names. The default order is Chinese, Japanese, Korean, English and code when available. The renderer writes an SVG, a PNG and a `.values.json` containing the source SHA-256, plot settings, exact values and output checksums. Keep these three files together with their input dataset and generating command.

To regenerate an existing figure from its recorded values without loading a full evaluation summary, use the replay command below. It verifies the SVG and PNG hashes before installing the files. The original benchmark summary remains the source for checking the measurements.

```sh
"$PY" report/plot.py --replay report/figures/throughput.values.json \
    --out .run/report-preview/figures/throughput
```

## Markdown conventions

Start with a single H1 title, then `## Abstract`, `## 中文摘要` and the main H2 sections. The PDF adds a linked contents list after the abstracts and numbers the main sections. Use unique heading text, H3 or H4 subheadings, normal paragraphs, links, ordered or unordered lists, fenced code blocks and pipe tables. For each figure use a standalone line such as `![Caption](figures/throughput.png)`. A relative figure path is resolved in the output directory first, then alongside the Markdown file. Repository links resolve from `report/` and become public GitHub links in the PDF. Use HTTPS for external references.

## Verification and cleanup

Each invocation rebuilds from its direct inputs. To clean generated files, use the original output directory or stem. Cleanup verifies the manifest before removing any file and refuses to delete an edited output. Fonts, data, Markdown and unrelated files are preserved.

```sh
"$PY" report/build.py --clean
"$PY" report/build.py --render
"$PY" report/plot.py --out .run/report-preview/figures/throughput --clean
"$PY" -m unittest discover -s tests -p 'test_report*.py'
```
