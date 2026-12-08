"""Build isolated Splash controls on top of mac_build.py. The serving binary is untouched."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from common import atomic_json
from mac_bench import sha
from mac_build import replace


def staged(build, recipe):
    subprocess.run(["make", "-C", recipe/"splash-subset", "-j2",
                    "CXX=xcrun -sdk macosx clang++ -DSPLASH_QWEN4_DRAFT",
                    "build/engine/metal/MetalBackendInstrumented.o"], check=True, timeout=180)
    before = '(out / "Bench.mm").write_text'
    build = replace(build, before, '''bench = '#include "metal/BackendInstrumentation.hpp"\\n'+replace(bench,
    'metal::MetalBackend backend(argv[1]);',
    'metal::MetalBackend backend(argv[1]);\\n      metal::BackendInstrumentation::stageExpertTiles(backend);')
''' + before)
    return replace(build, 'repo/"build/engine/libsplash.a",',
                   'repo/"build/engine/metal/MetalBackendInstrumented.o", repo/"build/engine/libsplash.a",')


def aligned(build, recipe):
    # Only kernel selection sees the reference width. The engine still passes
    # each request's real row count to the actual kernels and accounting.
    src = recipe/"mixed-prefill/KernelSelection.cpp"
    if sha(src) != "1e958473e2524ce82446b48787fd6898eca67bcc3354e2fa8c74a78e4abebba5":
        raise ValueError("unexpected KernelSelection.cpp, check the Mac recipe revision")
    dest = recipe/"mac-uniform-selection"
    dest.mkdir(exist_ok=True)
    s = src.read_text()
    for anchor, var in (("  LinearConfig config = bf16Projection(calibration, step, w, unit, pairTensors);", "w.rows"),
                        ("  const uint64_t routes = uint64_t{rows} * shape.expertsPerToken;", "rows")):
        s = replace(s, anchor, f"  if (step == StepKind::Decode && {var} < 8) {var} = 8;\n" + anchor)
    source = dest/"KernelSelection.cpp"
    source.write_text(s)
    subprocess.run(["xcrun", "-sdk", "macosx", "clang++", "-std=c++20", "-O3",
                    "-mmacosx-version-min=26.4", "-DSPLASH_QWEN4_DRAFT", "-I"+str(recipe/"splash-subset/runtime"),
                    "-c", source, "-o", dest/"KernelSelection.o"], check=True, timeout=120)
    return replace(build, 'hybrid/"mixed-prefill/KernelSelection.o"', 'hybrid/"mac-uniform-selection/KernelSelection.o"')


def linear(build):
    # Qwen4's GDN uses a sequential recurrence for chains and a transformed
    # recurrence for branching trees. Keep the DFlash2 learned selector and
    # take one child per depth, without merging the host lookup chain.
    before = '(out / "Runtime.cpp").write_text'
    edits = [
        ("tree.children = proposals[lane].forced ? 0 : SPLASH_TREE_CHILDREN;",
         "tree.children = proposals[lane].forced ? 0 : 1;"),
        ("tree.depth = depths[lane];", "tree.depth = std::min(depths[lane], uint32_t{7});"),
        ("return entry.grammarChain.empty() ? proposeLookup(entry, lane, depth)",
         "return entry.grammarChain.empty() ? LaneProposals{}"),
    ]
    return replace(build, before, "".join(f"runtime = replace(runtime, {old!r}, {new!r})\n"
                                          for old, new in edits) + before)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe", type=Path)
    p.add_argument("--profile", choices=("staged", "aligned", "linear"), required=True)
    a = p.parse_args()
    recipe = a.recipe.expanduser().resolve()
    src = recipe/"native-mtp-batch"
    dest = recipe/("native-mtp-batch-" + a.profile)
    dest.mkdir(exist_ok=True)
    for name in ("Trial.hpp", "TrialRun.inc", "GreedyAudit.inc", "Replay.cpp", "head.py"):
        shutil.copyfile(src/name, dest/name)
    code = staged((src/"build.py").read_text(), recipe)
    if a.profile in ("aligned", "linear"):
        code = aligned(code, recipe)
    if a.profile == "linear":
        code = linear(code)
    (dest/"build.py").write_text(code)
    subprocess.run([sys.executable, "-B", dest/"build.py"], check=True, timeout=420)
    bundle = recipe/a.profile
    bundle.mkdir(exist_ok=True)
    paths = {name: recipe/name for name in ("splash-subset", "sources", "decode-profile")}
    paths["native-mtp-batch"] = dest
    for name, path in paths.items():
        link = bundle/name
        if link.is_symlink() and link.resolve() == path:
            continue
        link.symlink_to(Path("..")/path.name)
    atomic_json(bundle/"kernel.json", dict(profile=a.profile, stage_expert_tiles=True,
                decode_kernel_selection_rows=8 if a.profile != "staged" else None,
                draft_children=1 if a.profile == "linear" else None, lookup=a.profile != "linear",
                binary_sha256=sha(dest/"build/splash-mtp"), builder_sha256=sha(Path(__file__))))
    print("Use --recipe", bundle, flush=True)


if __name__ == "__main__":
    main()
