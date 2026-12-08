"""Create an isolated SGLang Python tree for complete-prefix soft-target capture."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from patch_sglang import RESULT as BASE

SRT = Path("python/sglang/srt")
MODEL = SRT/"models/qwen4_exp.py"
RESULT = "7bf1eb7a110e1658433142478990dc00d0ee1884424b7034b55bfd3ee1428aff"
DEPENDENCIES = {
    SRT/"models/qwen3_vl.py": "96efdc4deadc906ba28ff75d8f638b46b7a545ef8336283f909414eaa9b74966",
    SRT/"layers/logits_processor.py": "f1a09f447ffe3917834fd41870ca6316eb692365a100a2641abee1e878e83556",
}


def overlay(text):
    replacements = [
        ("from tap_writer import store_batch", "from soft_taps import store_batch"),
        ("forward_batch, self.last_aux_hidden_states)",
         "forward_batch, self.last_aux_hidden_states, hidden_states)"),
        ("        hc_hidden_states = self.model.last_hc_hidden_states",
         """        capture_root = os.environ.get("Q4_CJK_TAPS")
        if capture_root and forward_batch.forward_mode.is_extend():
            from soft_taps import verify_canary
            verify_canary(capture_root, output, self.logits_processor, self.lm_head, forward_batch)
        hc_hidden_states = self.model.last_hc_hidden_states"""),
    ]
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError("unexpected Qwen4 capture boundary")
        text = text.replace(old, new)
    compile(text, str(MODEL), "exec")
    return text


def verify(root, expected=RESULT):
    for name, digest in {MODEL: expected, **DEPENDENCIES}.items():
        file = root/name
        if file.is_symlink() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected SGLang source: {name}")
    return expected


def prepare(source, destination):
    verify(source, BASE)
    if destination.is_symlink() or destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("use a separate sibling tree for soft capture")
    if destination.exists():
        return verify(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".soft-") as tmp:
        stage = Path(tmp)/"engine"
        shutil.copytree(source/"python", stage/"python",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (stage/MODEL).write_text(overlay((stage/MODEL).read_text()))
        verify(stage)
        stage.rename(destination)
    return verify(destination)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="training tree with patch_sglang.py already applied")
    ap.add_argument("destination", type=Path, help="dedicated tree for --soft-targets")
    args = ap.parse_args()
    print(json.dumps(dict(qwen4_sha256=prepare(args.source, args.destination))))
