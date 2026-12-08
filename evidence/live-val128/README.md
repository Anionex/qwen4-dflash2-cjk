# Can a full forward pass reproduce a verification trace?

We recorded 98 validation continuations from the pinned IncoAI draft at width eight, temperature zero and a cap of 128 tokens, with natural stopping. The engine used full prefill. For each prompt, we captured the target states that the draft actually received. Separately we recomputed the target states on the same complete prompt and committed continuation, preserving all token positions. The two offline draft runs use the same SpecForge weights, bindings and SDPA settings.

Of 11,657 output tokens, 31 at the ends of replies had no subsequent target input. We exclude them from both replays. Among 3,516 verification calls, 3,508 had at least one successor on the aligned prefix. At each such position we compare the number of consecutive correct proposals before the first mismatch, clipping both to the remaining aligned tokens.

| States sent to the offline draft | Acceptance-length mismatches | Prompts affected | Changed match bits | Replayed AL |
| --- | ---: | ---: | ---: | ---: |
| Captured during generation | 58 / 3,508 | 37 / 98 | 180 / 24,055 | 3.3104 |
| Recomputed from the full stream | 493 / 3,508 | 95 / 98 | 1,618 / 24,055 | 3.3010 |

AL on the same live prefix was 11,626 / 3,508 = 3.3141. Aggregate AL can be similar despite different decisions. Replayed AL follows each offline draft's own steps. The mismatch counts instead compare responses at the same live positions. Match bits include all comparable slots after the first error. They cannot distinguish two different wrong words.

[Comparison](comparison.json) contains per-request counts and the aligned stream digest. [Summary](summary.json) binds the private capture. [Runtime](resolved.json) lists resolved engine options. [Live](live/) and [recomputed](recomputed/) contain token-free match masks and offline reports. The [capture and replay guide](../../scripts/live_capture.md) describes each step. These synchronized traces measure agreement, not throughput.
