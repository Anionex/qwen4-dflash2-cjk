# Fixed-stream validation traces

All twelve drafts were evaluated on the same 98 validation continuations. Each record stores three seven-bit hit masks per eligible anchor. They describe the selector path, the unary top candidate and membership in the top 16. A set bit indicates a match to the teacher continuation. The first proposal uses the least significant bit. No benchmark prompt or decoded answer is needed for this replay.

Recompute the [three output horizons](report-96-128-192.json) from the repository root with

```bash
python scripts/validation_prefix.py --report-only --out evidence/vprefix --caps 96 128 192
```

The replay starts with the first output already present. When a target bonus ends the response, no extra verification is charged. These estimates describe paths through a fixed sequence. They have no serving time and do not account for changes in the target response during actual generation.

The frozen initializations and external checkpoints use the names in [the lock](../../configs/models.lock.json). B50 and C50 are the original pilots. C100 and C200 come from the 200-step run at 1e−5. C3-200 is its 3e−5 counterpart. Early is the 200-step prefix-restricted draft. Greedy training at step 50 is labeled greedyB. Each trace also records its exact checkpoint, configuration and input digests.
