"""Compare the same input with different rejected candidate tokens. No timed results or test data."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from common import atomic_json
from mac_bench import BASE, monitored, sha
from mac_build import replace

# Copy the first row only. Qwen4 streams are Float32, mixer and FFN vectors are BF16.
TRACE = r"""
#include <cstdio>
#include <cstdlib>
namespace splash::mtp_trial {
inline void trace(metal::CommandGraph &graph, metal::MetalBuffer buffer, uint32_t layer,
                  const char *stage, uint32_t width, uint32_t bytes) {
  graph.host([buffer,layer,stage,width,bytes] {
    static unsigned visits = 0;
    if (visits++ >= 40*7) return;
    if (!buffer.contents() || buffer.sizeBytes() < size_t(width)*bytes)
      throw std::runtime_error("invalid trace buffer");
    auto *f=std::fopen(std::getenv("MAC_ROW_TRACE"),"ab");
    if (!f) throw std::runtime_error("cannot open trace");
    std::fprintf(f,"%u %s %u %u\n",layer,stage,width,bytes);
    const size_t n=std::fwrite(buffer.contents(),bytes,width,f);
    if (std::fclose(f) || n != width) throw std::runtime_error("short write of row trace");
  });
}
}
"""


def instrument(code):
    markers = [
        ("  const Qwen4ExpLayerWeights &layer = weights_.layers[index];", "start", "h.streams", True),
        ("        const ops::PreparedInput input = addMix(step, layer.mixerHyper, b.normalized, &mixer.inputProjection);",
         "post_ple", "h.streams", False),
        ("        const ops::PreparedInput input = addMix(step, layer.mixerHyper, b.normalized, &mixer.inputProjection);",
         "mixer_input", "b.normalized", True),
        ("  addMix(step, layer.ffnHyper, b.normalized, nullptr, true);", "mixer_output", "h.branch", False),
        ("  addMix(step, layer.ffnHyper, b.normalized, nullptr, true);", "ffn_input", "b.normalized", True),
        ("  ops::MoE::addRouted(step.graph, step.ffn, weights_.layers[index].ffn, *step.moe);",
         "ffn_output", "h.branch", True),
        ("  ops::HyperConnection::addCombine(step.graph, h.streams, h.branch, h.weights, hyperShape(geometry_), step.rows);",
         "finish", "h.streams", True),
    ]
    edits = ""
    for anchor, stage, buf, after in markers:
        dims = "geometry_.streamWidth(),4" if buf == "h.streams" else "geometry_.hiddenSize,2"
        op = f'  if (step.decode) mtp_trial::trace(step.graph,{buf},index,"{stage}",{dims});'
        rep = anchor+"\n"+op if after else op+"\n"+anchor
        edits += f"target = replace(target, {anchor!r}, {rep!r})\n"
    before = '(out / "Target.cpp").write_text'
    return replace(code, before, edits+before)


def build(recipe, trace):
    src = (recipe/"native-mtp-batch").resolve()
    dest = src.with_name(src.name + ("-trace" if trace else "-control"))
    dest.mkdir(exist_ok=True)
    for name in ("TrialRun.inc", "GreedyAudit.inc", "Replay.cpp"):
        shutil.copyfile(src/name, dest/name)
    (dest/"Trial.hpp").write_text((src/"Trial.hpp").read_text() + (TRACE if trace else ""))
    code = replace((src/"build.py").read_text(), "    step = {1, 1+n, 1+n};", """
    if (const auto *forced = std::getenv("MAC_CONTROL_DEPTH")) {
      n = std::min(uint32_t(std::stoul(forced)), request.maxNewTokens-request.generatedTokens-1);
      if (n > 7) throw std::runtime_error("invalid diagnostic depth");
      guesses.assign(n, uint32_t(std::stoul(std::getenv("MAC_CONTROL_ID"))));
    }
    step = {1, 1+n, 1+n};""")
    (dest/"build.py").write_text(instrument(code) if trace else code)
    subprocess.run([sys.executable, "-B", dest/"build.py"], check=True, timeout=420)
    return dest/"build/splash-mtp"


def read_trace(folder):
    import numpy as np
    with (folder/"row.bin").open("rb") as f:
        for _ in range(40*7):
            layer, stage, width, size = f.readline().decode().split()
            data = f.read(int(width)*int(size))
            arr = np.frombuffer(data, dtype="<f4" if size == "4" else "<u2")
            if size == "2":
                arr = (arr.astype("<u4") << 16).view("<f4")
            if not np.all(np.isfinite(arr)) or arr.size != int(width):
                raise ValueError("invalid trace")
            yield (int(layer), stage), arr


def differences(left, right):
    import numpy as np
    changed = []
    for (label, x), (other, y) in zip(read_trace(left), read_trace(right), strict=True):
        if label != other:
            raise ValueError("traces do not correspond")
        indices = np.flatnonzero(x != y)
        if len(indices):
            i = int(indices[0])
            changed.append(dict(layer=label[0], stage=label[1], differing=len(indices), first_index=i,
                                a=float(x[i]), b=float(y[i]), max_abs=float(np.max(np.abs(x-y))),
                                rel_l2=float(np.linalg.norm(x-y)/np.linalg.norm(x))))
    return changed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True, help="working folder from a mac_pilot.jsonl audit")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trace", action="store_true", help="trace the first decode row of the Japanese probe")
    a = p.parse_args()
    recipe, audit, out = (k.resolve() for k in (a.recipe, a.audit, a.out))
    plan = json.loads((audit/"plan.json").read_text())
    if not plan["audit"] or plan["input_sha256"] != sha(Path(__file__).with_name("mac_pilot.jsonl")):
        raise ValueError("only the independent pilot is eligible for diagnostics")
    model = sorted(audit.glob("01-original-*/model"))[-1]
    if sha(model/"draft/model.safetensors") != BASE:
        raise ValueError("expected unmodified original draft")
    out.mkdir(parents=True)
    exe = build(recipe, a.trace)
    n = 9 if a.trace else 32
    indexes = [3] if a.trace else [3, 4, 2, 5, 1]
    listing = out/"list"
    listing.write_text("".join(str(audit/f"p{i}")+"\n" for i in indexes))
    trials = [("ar", 0, None), ("original", -1, None)]
    trials += [(f"r{d+1}-{tok}", d, tok) for d in (2, 7) for tok in (99821, 110983)]
    results = {}
    for tag, depth, token in trials:
        folder = out/tag
        folder.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SPLASH_", "MAC_CONTROL_"))}
        env.update(MAC_CONTEXT="4096", SPLASH_MTP_AUDIT="1", MAC_ROW_TRACE=str(folder/"row.bin"),
                   SPLASH_QWEN4_SHADER_DIR=str(recipe/"decode-profile/strata-mapped/shaders"))
        if token is not None:
            env.update(MAC_CONTROL_DEPTH=str(depth), MAC_CONTROL_ID=str(token))
        cmd = [exe, recipe/"splash-subset/build/splash.metallib", model, listing, folder,
               str(n), "6G", "-1" if depth < 0 else "0"]
        monitored(cmd, env, folder/"trial.log", 240)
        logs = re.split(r"^request=\d+$", (folder/"trial.log").read_text(), flags=re.M)[1:]
        records = {}
        for j, (ix, log) in enumerate(zip(indexes, logs, strict=True)):
            ids = list(map(int, (folder/f"{j}.ids").read_text().split()))
            stats = dict(pair.split("=") for pair in re.search(r"^e2e_s=.*$", log, flags=re.M)[0].split())
            scores = [dict(pos=int(i), token=int(t), score=float(x), runner=int(u), runner_score=float(y))
                      for i, t, x, u, y in re.findall(r"^audit pos=(\d+) id=(\d+) score=(\S+) runner=(\d+) runner_score=(\S+)", log, re.M)]
            if [x["token"] for x in scores[:len(ids)-1]] != ids[1:]:
                raise ValueError("retained token mismatch")
            if token is not None and (int(stats["accepted"]) or not int(stats["proposed"])):
                raise ValueError("control requires real, all-rejected proposals")
            records[f"probe{ix}"] = dict(ids=ids, trace=scores, accepted=int(stats["accepted"]),
                                         proposed=int(stats["proposed"]))
        results[tag] = records
        print(tag, "complete", flush=True)
    atomic_json(out/"controls.json", dict(binary_sha256=sha(exe), audit_input_sha256=plan["input_sha256"],
                                         source_sha256=sha(Path(__file__)), records=results))
    if a.trace:
        pairs = [("r3-99821", "r3-110983"), ("ar", "r3-99821"), ("r3-99821", "r8-99821"), ("r8-99821", "original")]
        atomic_json(out/"layers.json", {a+" vs "+b: differences(out/a, out/b) for a, b in pairs})


if __name__ == "__main__":
    main()
