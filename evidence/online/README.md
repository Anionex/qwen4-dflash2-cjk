# Online validation

Each numbered decision is cumulative. Training, calibration, averaging and selection used validation data. Timed comparisons use 98 prompts with three greedy requests per prompt, natural stops and a 128-token cap. The [decision rule](../../docs/experiment.md#线上验证选型) combines speed and acceptance length relative to Inco AI. The paired intervals preserve all trials per prompt and stratify by language and suite. There is no multiple-search adjustment.

The [checkpoint index](../../configs/finalists.json) maps each alias to a training or post-processing directory and a public evidence directory. Paths under `checkpoint` start at the run's `work/` directory. Paths under `evidence` start at the repository's `evidence/` directory. The step field for an average sums its constituent checkpoint steps. Aliases identify exact exports, including the intermediate weights used in each average.

| Stage | Entries added | Question |
| ---: | --- | --- |
| 1 | CE400, Early100, C200 | Does a larger pool improve direct generation over the pilot? |
| 2 | Prefix500, Zh70 | Does concentrating on early positions or Chinese prompts help? |
| 3 | Sharp500 | Does lowering the temperature of the teacher distribution help? |
| 4 | Covered, Cal075, MixEarly | Do selector changes or an equal-weight average transfer? |
| 5 | Deep1000 | Does the early-position rule benefit from twice the optimizer budget? |
| 6 | Stream, Matched, Observed and Broad at steps 100 and 200 | How do live target states, anchor choice and answer coverage interact? |
| 7 | FullMatched200, FullObserved200 | Does sampling actual verification starts help on the full eligible pool? |
| 8 | MixC200, SharpEarly, SharpC200 | How sensitive is the first equal-weight result to replacing either component? |
| 9 | LiveC200, LiveDeep | Can parameters learned on committed target states complement training on full replays? |
| 10 | Joint100, Joint200 | Does adding a differentiable prefix term help the earliest proposals? |

Use `python scripts/check_selection.py --stage 5` to recompute the first ten candidates from the release ledgers. Omit `--stage` to check the full decision against the frozen release. The checker verifies the export hashes, the two source hashes of each average and the validation decision. It reads the published records on CPU. A new GPU run can generate different continuations even with the same decoding parameters.

The candidate order and per-language ratios must reproduce exactly. On different CPU architectures the system math library can round a geometric average differently. The checker lists discrepancies of at most two units in the last place in aggregate ratios and their interval endpoints. Larger deviations fail the check. The original decision file and all file hashes are retained verbatim.
