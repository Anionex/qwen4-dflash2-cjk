"""Interpolate complete DFlash2 checkpoints on CPU. See scripts/blend.md."""
import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile

import safetensors
from safetensors.torch import save_file
import torch
from specforge.checkpoint.formats.sglang.converters import serving_weights

from common import LOCK, ROOT, atomic_json
from convert import from_serving, sha, verify
from fetch import valid
from train import fingerprint
from train_schedule import digest

MODEL = "model.safetensors"
CONFIG = "config.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def config(path):
    result = json.loads((path/CONFIG).read_bytes())
    # Same normalization as convert.verify for the older unquantized export.
    if result.get("quantization_config") is None:
        result.pop("quantization_config", None)
    return result


def inspect_model(path):
    model = from_serving(path)  # Strict keys, shapes and BF16 against the SpecForge meta model.
    state = model.state_dict()
    for name, t in state.items():
        require(t.device.type == "cpu" and torch.isfinite(t).all(), f"invalid input tensor {name}")
    return model, dict(tensors=len(state), elements=sum(t.numel() for t in state.values()),
                       tensor_sha256=fingerprint(model))


def initialization(path, pair):
    checksum = sha(path/MODEL)
    aliases = ("incoai", "original") if pair else ("incoai",)
    alias = next((k for k in aliases if LOCK[k]["files"][MODEL]["sha256"] == checksum), None)
    require(alias, "wrong locked initialization weights")
    lock = LOCK[alias]
    require((path/MODEL).stat().st_size == lock["files"][MODEL]["bytes"]
            and valid(path/CONFIG, lock["files"][CONFIG]), "wrong locked initialization config or size")
    model, summary = inspect_model(path)
    return model, dict(kind="initialization", alias=alias, repo=lock["repo"], revision=lock["revision"],
                       model_sha256=checksum, config_sha256=sha(path/CONFIG), **summary)


def checkpoint(path, base_config, init):
    match = re.fullmatch(r"step-([0-9]{6,})", path.name)
    require(match, "expected a train.py step-NNNNNN directory")
    step, serving = int(match[1]), path/"serving"
    run_file, proof_file = path.parent/"run.json", path/"roundtrip.json"
    run, proof = (json.loads(p.read_bytes()) for p in (run_file, proof_file))
    opts, ids = run["options"], run["sha256"]
    require(not opts.get("evaluate") and not opts.get("profile_32k") and 1 <= step <= opts["steps"],
            "invalid training checkpoint step")
    if opts.get("arm"):
        require({"A": "original", "B": "incoai", "C": "incoai"}.get(opts["arm"]) == init["alias"],
                "controlled arm and initialization disagree")
    require(run["control_sha256"] == digest({k: v for k, v in opts.items() if k != "arm"}),
            "training options digest mismatch")
    require(ids["base"] == LOCK["original"]["files"][MODEL]["sha256"]
            and ids.get("init", ids["base"]) == init["model_sha256"]
            and proof["initial_tensor_sha256"] == init["tensor_sha256"], "initialization mismatch")
    require(ids["config"] == sha(ROOT/"configs/draft.yaml") and config(serving) == base_config,
            "draft config mismatch")
    require({"bindings", "train"} <= ids.keys() and all(re.fullmatch("[0-9a-f]{64}", v)
            for v in (*ids.values(), run["schedule_sha256"], run["validation_sha256"])),
            "invalid training digest")
    schedule = path.parent/"schedule.json"
    if schedule.exists():
        plan = json.loads(schedule.read_bytes())
        require(len(plan) == opts["steps"] and digest(plan) == run["schedule_sha256"],
                "schedule digest mismatch")
    require(proof["bitwise_equal"] is True and proof["config_differences"] == {}
            and proof["export_sha256"] == sha(serving/MODEL), "bad export or roundtrip evidence")
    model, summary = inspect_model(serving)
    require(all(summary[k] == proof[k] == init[k] for k in ("tensors", "elements"))
            and summary["tensor_sha256"] == proof["trained_tensor_sha256"]
            and summary["tensor_sha256"] != init["tensor_sha256"], "trained tensor fingerprint mismatch")
    return model, dict(kind="checkpoint", step=step, arm=opts.get("arm"), run_sha256=sha(run_file),
                       roundtrip_sha256=sha(proof_file), model_sha256=proof["export_sha256"],
                       config_sha256=sha(serving/CONFIG), inputs_sha256=ids, **summary,
                       schedule_sha256=run["schedule_sha256"], schedule_verified=schedule.exists(),
                       validation_sha256=run["validation_sha256"], control_sha256=run["control_sha256"])


@torch.no_grad()
def interpolate(left, right, alpha):
    # Separate FP32 multiply and add operations. Preserve signed zeros at the endpoints.
    state, other = left.state_dict(), right.state_dict()
    for key, a in state.items():
        b = other[key]
        if alpha == 0 or alpha == 1:
            value = (b if alpha else a).float()
        else:
            value = a.float().mul_(1 - alpha).add_(b.float().mul_(alpha))
        out = value.to(torch.bfloat16)
        require(torch.isfinite(out).all(), f"non-finite blended tensor {key}")
        state[key] = out
    left.load_state_dict(state, strict=True, assign=True)


def blend(base, right, alpha, out, left=None):
    require(0 <= alpha <= 1, "alpha must be finite and in [0,1]")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"use a fresh output directory: {out}")
    lhs, init = initialization(base, left is not None)
    locked = config(base)
    lhs_info = init
    if left is not None:
        del lhs
        lhs, lhs_info = checkpoint(left, locked, init)
    rhs, rhs_info = checkpoint(right, locked, init)
    if left is not None:
        require(lhs_info["inputs_sha256"]["bindings"] == rhs_info["inputs_sha256"]["bindings"],
                "different target bindings")
    interpolate(lhs, rhs, alpha)
    del rhs
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".blend-") as tmp:
        stage = Path(tmp)/"candidate"
        served = stage/"serving"
        served.mkdir(parents=True)
        shutil.copyfile(base/CONFIG, served/CONFIG)
        save_file(serving_weights(lhs.config.draft, lhs.state_dict()), served/MODEL, metadata={"format": "pt"})
        proof = verify(base/CONFIG, served, lhs)  # Reload through the same path used by train.py.
        proof.update(initial_tensor_sha256=init["tensor_sha256"], blended_tensor_sha256=fingerprint(lhs))
        atomic_json(stage/"roundtrip.json", proof)
        manifest = dict(format="qwen4-dflash2-cjk/blend-v1", initialization=init, left=lhs_info,
                        right=rhs_info, left_weight=1-alpha, right_weight=alpha,
                        arithmetic="FP32 products and sum, one BF16 conversion", finite=True,
                        torch=str(torch.__version__), safetensors=safetensors.__version__,
                        script_sha256=sha(__file__), teacher_revision=LOCK["teacher"]["revision"],
                        candidate_sha256=proof["export_sha256"], config_sha256=sha(served/CONFIG),
                        roundtrip_sha256=sha(stage/"roundtrip.json"), reload=proof)
        atomic_json(stage/"blend.json", manifest)
        stage.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="locked initialization directory")
    parser.add_argument("--left", type=Path, help="step-NNNNNN, defaults to the locked IncoAI draft")
    parser.add_argument("--right", type=Path, required=True, help="step-NNNNNN of a trained draft")
    parser.add_argument("--alpha", type=float, required=True, help="right endpoint weight in [0,1]")
    parser.add_argument("--out", type=Path, required=True, help="new candidate directory")
    args = parser.parse_args()
    try:
        print(json.dumps(blend(**vars(args)), allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, safetensors.SafetensorError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
