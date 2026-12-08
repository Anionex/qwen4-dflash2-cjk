"""Load a pinned DFlash2 serving artifact as a SpecForge draft and verify its export."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import torch
import yaml
from safetensors.torch import load_file
from specforge.checkpoint.formats.sglang.converters import serving_weights
from specforge.config.draft.codec import parse_draft
from specforge.export.to_sglang import export_to_sglang
from specforge.modeling import build_draft_model

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"


def sha(file):
    with open(file, "rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def draft_config():
    return parse_draft(yaml.safe_load((ROOT/"configs/draft.yaml").read_text()), target_config=None)


def from_serving(path, backend="eager"):
    config = draft_config()
    model = build_draft_model(config, device="meta", dtype=torch.bfloat16, backend=backend)
    schema = model.state_dict()
    mapping = serving_weights(config, {k: k for k in schema})
    tensors = load_file(str(Path(path)/"model.safetensors"))
    if set(tensors) != set(mapping) or len(mapping) != len(schema):
        raise ValueError(f"unexpected tensor names: {set(tensors) ^ set(mapping)}")
    state = {mapping[k]: v for k, v in tensors.items()}
    for k, v in state.items():
        if v.shape != schema[k].shape or v.dtype != torch.bfloat16:
            raise ValueError(f"bad shape or dtype for {k}")
    model.load_state_dict(state, strict=True, assign=True)
    return model


def verify(config_path, served, model):
    expected = json.loads(Path(config_path).read_text())
    actual = json.loads((served/"config.json").read_text())
    # Newer exporters spell out the previously implicit unquantized value.
    for obj in (expected, actual):
        if obj.get("quantization_config") is None:
            obj.pop("quantization_config", None)
    diff = {k: (expected.get(k), actual.get(k)) for k in expected.keys() | actual.keys()
            if k not in expected or k not in actual or expected[k] != actual[k]}
    if diff:
        raise ValueError(f"serving config changed: {diff}")
    restored = from_serving(served)
    state = model.state_dict()
    for k, v in restored.state_dict().items():
        if not torch.equal(v.view(torch.int16), state[k].detach().cpu().view(torch.int16)):
            raise ValueError(f"roundtrip changed {k}")
    return dict(tensors=len(state), elements=sum(t.numel() for t in state.values()),
                config_differences=diff, bitwise_equal=True, export_sha256=sha(served/"model.safetensors"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--base", choices=("original", "incoai"), default="original")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    digest = sha(args.source/"model.safetensors")
    lock = json.loads((ROOT/"configs/models.lock.json").read_text())[args.base]
    if digest != lock["files"]["model.safetensors"]["sha256"]:
        raise ValueError("incorrect base draft checksum")
    model = from_serving(args.source)
    with tempfile.TemporaryDirectory() as tmp:
        target = args.output or Path(tmp)
        model.save_pretrained(target/"canonical")
        export_to_sglang(target/"canonical", target/"serving")
        result = verify(args.source/"config.json", target/"serving", model)
        print(json.dumps(dict(base=lock["repo"], revision=lock["revision"],
                              input_sha256=digest, **result), indent=2))


if __name__ == "__main__":
    main()
