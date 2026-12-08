"""Ablate DFlash2 selector transition strength on a fixed validation trace.

See docs/selector_scale.md for the matched sweep and the separate CPU export.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

import torch
from safetensors.torch import save_file
from specforge.checkpoint.formats.sglang.converters import serving_weights

from common import LOCK, ROOT, atomic_json, read_rows
from continuation_audit import nonsealed
from convert import draft_config, from_serving, sha, verify
from train import materialize
from train_data import cpu_batch, index_records, to_device
import validation_prefix as vp

KEY = "candidate_selector.hidden_projection.weight"
SCALES = (0.75, 0.875, 1., 1.125, 1.25)
LOWER = (0.5, 0.625, 0.6875, 0.75, 0.8125, 0.875, 0.9375, 1.)
ALLOWED = sorted(set(SCALES + LOWER))
CAPS = (128, 192)
ROWS = 98
MODEL, CONFIG = "model.safetensors", "config.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def label(scale):
    require(scale in ALLOWED, "unsupported scale")
    return f"{scale:g}"


def scaled(weight, scale):
    require(weight.dtype == torch.bfloat16 and scale in ALLOWED, "expected BF16 and a supported scale")
    result = (weight.detach().float() * scale).bfloat16()
    require(torch.isfinite(result).all(), "nonfinite scaled projection")
    return result


def tensor_sha(weight):
    return hashlib.sha256(weight.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def identity(source):
    return dict(weights_sha256=sha(source/MODEL), config_sha256=sha(source/CONFIG))


class SharedDraft:
    """Expose validation_prefix.trace_row's interface and retain all paths."""

    def __init__(self, model, scales=SCALES):
        self.scales = scales
        self.model, self.config = model, model.config
        self.compute_logits = model.compute_logits
        self.calls, self.paths = 0, []
        selector = model.candidate_selector
        require(selector.top_k == 16, "this sweep expects top-16 candidates")
        base = selector.hidden_projection.weight
        # Use one arithmetic path on CPU for both replay and serving export.
        original = base.detach().cpu()
        self.selectors, self.hashes = {}, {}
        for scale in scales:
            weight = scaled(original, scale)
            self.hashes[label(scale)] = tensor_sha(weight)
            if scale == 1:
                require(torch.equal(original.view(torch.int16), weight.view(torch.int16)), "identity changed")
                self.selectors[scale] = selector
            else:
                # Share both large codebooks. Only the projection has its own storage.
                shared = {id(p): p for p in selector.parameters() if p is not base}
                other = copy.deepcopy(selector, shared)
                other.hidden_projection.weight.copy_(weight)
                self.selectors[scale] = other

    @property
    def candidate_selector(self):
        return self

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.model(*args, **kwargs)

    def greedy_path(self, **kwargs):
        # Same hidden states, top-k values, candidate IDs and anchor token.
        paths = [s.greedy_path(**kwargs) for s in self.selectors.values()]
        self.paths.append(torch.stack(paths, dim=1))
        return paths[self.scales.index(1.)]

    def trace(self, row, batch, chunk, reference):
        self.paths.clear()
        original = vp.trace_row(self, row, batch, chunk)
        require(original == reference, f"scale 1 trace differs for {row.id}")
        paths = torch.cat(self.paths)
        self.paths.clear()
        first = row.length - row.supervised
        # index_records verified that the assistant suffix is continuous.
        # Padding by -1 makes out-of-range proposals disagree with every ID.
        ids = batch["input_ids"][0, first+1:]
        labels = torch.nn.functional.pad(ids, (0, vp.SLOTS-1), value=-1).unfold(0, vp.SLOTS, 1)
        flags = 1 << torch.arange(vp.SLOTS, device=paths.device)
        masks = ((paths == labels[:, None, :]) * flags).sum(-1).byte().cpu().numpy()
        baseline = bytearray.fromhex(original["masks"])
        result = {}
        for i, scale in enumerate(self.scales):
            bits = baseline.copy()
            bits[::3] = masks[:, i].tobytes()
            require(scale != 1 or bits == baseline, f"selector mask alignment error for {row.id}")
            result[label(scale)] = dict(original, masks=bits.hex())
        return result


@torch.no_grad()
def sweep(a, stage):
    start = time.monotonic()
    refpath, index = nonsealed(a.reference), nonsealed(a.val)
    ref = json.loads(refpath.read_bytes())
    shared, source = ref["shared"], identity(a.source)
    require(source == ref["draft"] and shared["backend"] == "sdpa" and shared["schema"] == 1,
            "reference must be a validation_prefix trace of the source draft")
    require(shared["index_sha256"] == sha(index) and shared["bindings_sha256"] == sha(a.bindings)
            and shared["draft_schema_sha256"] == sha(ROOT/"configs/draft.yaml"),
            "validation index, binding or schema changed")
    require(len(ref["rows"]) == ROWS and ref["rows_sha256"] == vp.digest(ref["rows"]),
            "expected the complete 98-row validation trace")
    chunk = shared["chunk"] if a.chunk is None else a.chunk
    require(chunk > 0 and chunk == shared["chunk"], "chunk must match the reference")
    for row in read_rows(index):
        nonsealed(index.parent / row["path"])
    records = index_records(index, draft_config())
    signature = vp.digest([(r.id, r.ids_hash, r.supervised, r.lang, r.scenario) for r in records])
    require(len(records) == ROWS and signature == shared["validation_sha256"],
            "reference and validation streams differ")
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    scales = LOWER if a.lower else SCALES
    model = SharedDraft(materialize(a.source, a.bindings, "sdpa", a.device).eval(), scales)
    rows = {label(scale): [] for scale in scales}
    for row, reference in zip(records, ref["rows"], strict=True):
        batch = to_device(cpu_batch([row]), a.device)
        for k, trace in model.trace(row, batch, chunk, reference).items():
            rows[k].append(trace)
        del batch
    traces, files = {}, {}
    for key, values in rows.items():
        draft = source if key == "1" else dict(source=source, scale=float(key), projection_sha256=model.hashes[key])
        traces[key] = dict(shared=shared, draft=draft, rows=values, rows_sha256=vp.digest(values))
        path = stage / f"{key}.trace.json"
        atomic_json(path, traces[key])
        files[path.name] = sha(path)
    require(traces["1"] == ref, "unit-scale validation did not reproduce the complete reference")
    report = vp.report(traces, CAPS, "1", a.draws)
    atomic_json(stage/"report.json", report)
    files["report.json"] = sha(stage/"report.json")
    manifest = dict(format="qwen4-selector-scale/v1", split="validation", source=source,
                    key=KEY, scales=scales, caps=CAPS, projection_sha256=model.hashes,
                    reference_sha256=sha(refpath), reference_rows_sha256=ref["rows_sha256"],
                    validation_sha256=signature, bindings_sha256=shared["bindings_sha256"],
                    script_sha256=sha(__file__), replay_sha256=sha(vp.__file__), files=files,
                    teacher_revision=LOCK["teacher"]["revision"], unit_scale_exact=True,
                    rows=len(records), anchors=sum(r.supervised-1 for r in records),
                    backbone_calls=model.calls, chunk=chunk, torch=str(torch.__version__),
                    device=torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
                    peak_allocated_bytes=torch.cuda.max_memory_allocated() if a.device == "cuda" else None,
                    elapsed_seconds=time.monotonic()-start)
    atomic_json(stage/"manifest.json", manifest)
    print("cap  scale  weighted ratio   paired 95%       AL      zh      ja      ko      en    code")
    for cap, modes in report["caps"].items():
        for key, entry in modes.items():
            lo, hi = entry["paired_95_interval"]
            values = [entry["groups"][k]["al_proxy"] for k in ("all", "zh", "ja", "ko", "en", "code")]
            print(f"{cap} {key:>6} {entry['weighted_ratio']:12.5f}  [{lo:.5f},{hi:.5f}]  " +
                  " ".join(f"{v:7.4f}" for v in values))
    return manifest


@torch.no_grad()
def export(a, stage):
    key = label(a.scale)
    root = nonsealed(a.sweep)
    manifest = json.loads((root/"manifest.json").read_bytes())
    require(manifest["format"] == "qwen4-selector-scale/v1" and manifest["split"] == "validation"
            and manifest["unit_scale_exact"] is True and manifest["key"] == KEY
            and manifest["source"] == identity(a.source), "sweep or source mismatch")
    scales = tuple(manifest["scales"])
    require(scales in (SCALES, LOWER) and a.scale in scales, "scale missing from the verified sweep")
    for name in ["report.json", *(f"{label(scale)}.trace.json" for scale in scales)]:
        require(sha(root/name) == manifest["files"][name], f"changed sweep evidence: {name}")
    report = json.loads((root/"report.json").read_bytes())
    require(report["split"] == "validation" and report["reference"] == "1"
            and report["drafts"]["1"] == manifest["source"], "reference evidence mismatch")
    model = from_serving(a.source)
    projection = model.candidate_selector.hidden_projection
    original = projection.weight
    weight = scaled(original, a.scale)
    require(tensor_sha(original) == manifest["projection_sha256"]["1"]
            and tensor_sha(weight) == manifest["projection_sha256"][key], "projection differs from sweep")
    projection.weight = torch.nn.Parameter(weight, requires_grad=False)
    served = stage/"serving"
    served.mkdir()
    shutil.copyfile(a.source/CONFIG, served/CONFIG)
    if a.scale == 1:
        shutil.copyfile(a.source/MODEL, served/MODEL)
    else:
        save_file(serving_weights(model.config.draft, model.state_dict()), served/MODEL, metadata={"format": "pt"})
    proof = verify(a.source/CONFIG, served, model)
    require(sha(served/CONFIG) == manifest["source"]["config_sha256"], "config bytes changed")
    atomic_json(stage/"roundtrip.json", proof)
    result = dict(format="qwen4-selector-export/v1", split="validation", key=KEY, scale=a.scale,
                  arithmetic="FP32 product of original BF16 projection and scale, rounded once to BF16",
                  source=manifest["source"], candidate_sha256=proof["export_sha256"],
                  config_sha256=sha(served/CONFIG), roundtrip_sha256=sha(stage/"roundtrip.json"),
                  source_projection_sha256=tensor_sha(original), projection_sha256=tensor_sha(weight),
                  changed_elements=int((original.view(torch.int16) != weight.view(torch.int16)).sum()),
                  sweep_sha256=sha(root/"manifest.json"), report_sha256=manifest["files"]["report.json"],
                  trace_sha256=manifest["files"][f"{key}.trace.json"],
                  validation_sha256=manifest["validation_sha256"], bindings_sha256=manifest["bindings_sha256"],
                  script_sha256=sha(__file__), teacher_revision=manifest["teacher_revision"],
                  weighted_ratios={cap: modes[key]["weighted_ratio"] for cap, modes in report["caps"].items()})
    atomic_json(stage/"selection.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("sweep", "export"):
        cmd = subs.add_parser(action)
        cmd.add_argument("--source", type=Path, required=True, help="Original serving directory")
        cmd.add_argument("--out", type=Path, required=True, help="New output directory")
        if action == "sweep":
            cmd.add_argument("--lower", action="store_true", help="Probe eight scales from 0.5 through 1")
            cmd.add_argument("--reference", type=Path, required=True, help="Source validation_prefix trace")
            cmd.add_argument("--val", type=Path, required=True)
            cmd.add_argument("--bindings", type=Path, required=True)
            cmd.add_argument("--chunk", type=int, help="Defaults to the reference chunk size")
            cmd.add_argument("--draws", type=int, default=2000)
            cmd.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        else:
            cmd.add_argument("--sweep", type=Path, required=True)
            cmd.add_argument("--scale", type=float, choices=ALLOWED, required=True)
    a = parser.parse_args(argv)
    if a.out.exists() or a.out.is_symlink():
        raise FileExistsError(f"use a fresh output directory: {a.out}")
    if a.action == "sweep" and a.draws < 100:
        parser.error("at least 100 bootstrap draws required")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent, prefix=".selector-") as tmp:
        stage = Path(tmp)/"result"
        stage.mkdir()
        manifest = (sweep if a.action == "sweep" else export)(a, stage)
        stage.rename(a.out)
    print(json.dumps(manifest, allow_nan=False))
    return manifest


if __name__ == "__main__":
    main()
