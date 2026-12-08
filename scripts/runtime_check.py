"""Pin source overlays and inspect the actual GPU runtime before model load."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from common import ROOT, atomic_json, tokenizer
from patch_sglang import RESULT


def verify_engine(*, soft_targets=False):
    import sglang
    runtime_source = Path(sglang.__file__).resolve().parent/"srt/models/qwen4_exp.py"
    digest = hashlib.sha256(runtime_source.read_bytes()).hexdigest()
    if soft_targets:
        import os
        from patch_soft import MODEL, verify
        tree = Path(os.environ.get("SGLANG_SRC", "src/sglang"))
        if runtime_source != (tree/MODEL).resolve():
            raise ValueError("SGLANG_SRC differs from imported soft-target engine")
        return verify(tree)
    if digest != RESULT:
        from patch_dmtp import verify
        verify(runtime_source.parents[4])
    return digest


def runtime():
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("one CUDA GPU with BF16 support is required")
    device = torch.cuda.get_device_properties(0)
    import sglang
    import specforge
    import sglang.srt.models.qwen4_exp as qwen4
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.models.dflash import DFlash2DraftModel
    import flashinfer
    import transformers
    from convert import draft_config
    from train import args_for
    digest = verify_engine()
    if not Path(specforge.__file__).resolve().is_relative_to(ROOT/"src/SpecForge"):
        raise RuntimeError("wrong SpecForge checkout")
    tok = tokenizer(ROOT/"models/teacher")
    # This checks resolved types and required CLI fields before starting the worker.
    schema = set(ServerArgs.__struct_fields__)
    cfg = json.loads((ROOT/"configs/teacher.json").read_text())
    missing = set(cfg) - schema
    if missing:
        raise ValueError(f"unknown ServerArgs fields: {missing}")
    d = draft_config()
    return {"python":sys.version.split()[0],"torch":str(torch.__version__),"cuda":torch.version.cuda,
            "device":device.name,"memory_bytes":device.total_memory,
            "compute_capability":list(torch.cuda.get_device_capability()),
            "flashinfer":flashinfer.__version__,"transformers":transformers.__version__,
            "sglang_version":sglang.__version__,"qwen4_sha256":digest,
            "specforge_revision":"daeb05c5538010166febac668a4d0370effa4599",
            "sglang_revision":"3d4f0658d19e0db14c20b03f120ba74be814f361",
            "draft_hidden_size":d.hidden_size, "tokenizer_vocab":tok.vocab_size}


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    args = ap.parse_args()
    data = runtime()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.out,data)
    print(json.dumps(data))
