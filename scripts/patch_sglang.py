"""Apply SGLang PR 55681 and a local, prefill-only tensor sink to a pinned tree."""
import argparse
import hashlib
from pathlib import Path
import subprocess

PATCH = Path(__file__).resolve().parents[1] / "patches/sglang-55681.patch"
ORIGINAL = "8d813a3c98c92513525b3d1f99418a51b90ec414ba434a6f3ff1558bd4107835"
RESULT = "f4f1eaf583ecb41d8327e91ac68e95421d66fca525ea080b0e16b854717190af"


def patch(source):
    file = source / "python/sglang/srt/models/qwen4_exp.py"
    original = file.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    if digest == RESULT:
        return
    if digest != ORIGINAL:
        raise ValueError("unexpected SGLang Qwen4 source")
    if hashlib.sha256(PATCH.read_bytes()).hexdigest() != "3dd94c7dcac6dd36e285b6e4279c4542c3173b6ffc3af3d2bb9c68ac9a25ab83":
        raise ValueError("unexpected upstream patch")
    updated = subprocess.check_output(["patch", "-s", "-o", "-", str(file), str(PATCH)]).decode()
    marker = "            if self.layers_to_capture:\n                return hidden_states, self.last_aux_hidden_states"
    if updated.count(marker) != 1:
        raise ValueError("missing capture boundary")
    updated = updated.replace(marker, """            if self.layers_to_capture:
                capture_root = os.environ.get("Q4_CJK_TAPS")
                if capture_root and forward_batch.forward_mode.is_extend():
                    from tap_writer import store_batch
                    store_batch(capture_root, self.layers_to_capture, input_ids, positions,
                                forward_batch, self.last_aux_hidden_states)
                return hidden_states, self.last_aux_hidden_states""")
    if hashlib.sha256(updated.encode()).hexdigest() != RESULT:
        raise ValueError("patched SGLang digest mismatch")
    file.write_text(updated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    patch(parser.parse_args().source)
