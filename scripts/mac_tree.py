"""Isolated experiment. Preserve every learned tree, replay each GDN path in chain order."""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

from mac_build import replace
from mac_bench import sha
from common import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True, help="Mac recipe root with the aligned profile built")
    parser.add_argument("--out", type=Path, required=True, help="new isolated workspace")
    args = parser.parse_args()
    base, recipe = args.recipe.resolve(), args.out.resolve()
    src = base/"native-mtp-batch-aligned"
    if not (src/"build.py").exists():
        parser.error("first build scripts/mac_kernel.py with --profile aligned")
    runtime = base/"splash-subset/runtime"
    mm = runtime/"metal/MetalBackend.mm"
    if (sha(mm) != "27a1827a3b4b33038eb0f39c05b2dbcd9663c8854dfd0a203e951914ecf31d73"
            or sha(runtime/"metal/kernels/decode/gdn.metal") != "897d28f3abbe53353f9b34bb2707b9d9160d2f73da5abf50c06aa07ecc38616c"):
        parser.error("unexpected Metal sources, check pinned Splash and Mac recipe patches")
    recipe.mkdir(parents=True)
    for name in ("splash-subset", "sources", "mac-uniform-selection", "mixed-prefill",
                 "local_reference.py", "download.py", "metadata.py", "runtime"):
        if (base/name).exists():
            (recipe/name).symlink_to(base/name)
    shutil.copytree(base/"decode-profile", recipe/"decode-profile")
    dest = recipe/'native-mtp-batch-tree'
    dest.mkdir(exist_ok=True)
    # Compile a separate library module through the same Metal system API used by legacy Mac recipes.
    metal = runtime/"metal/kernels/decode/gdn.metal"
    gdn = metal.read_text()
    scan = gdn.index("inline void gdn_decode_scan(")
    loop = gdn.index("    for (uint token = 0; token < Rows; ++token) {", scan)
    a = gdn.index("      if constexpr (Tree) {", loop)
    b = gdn.index("      } else {\n        const float d = shared.decay[token];", a)
    c = gdn.index("      }\n      if (lane == 0) {", b)
    chain = gdn[b+len("      } else {\n"):c]
    tree = """      if constexpr (Tree) {
        // The committed state is independent of the current block. Only advance it
        // through this node's own ancestors in their causal order, then restore.
        const uint path = shared.paths[token];
        const uint leaf = token;
        float initial[RowsInFlight][4];
        for (uint r = 0; r < RowsInFlight; ++r)
          for (uint i = 0; i < 4; ++i) initial[r][i] = state[r][i];
        for (uint node = 0; node <= leaf; ++node) {
          if ((path & (1u << node)) == 0) continue;
          const uint token = node;
""" + chain + """
        }
        for (uint r = 0; r < RowsInFlight; ++r)
          for (uint i = 0; i < 4; ++i) state[r][i] = initial[r][i];
"""
    gdn = gdn[:a] + tree + gdn[b:]
    gdn = replace(gdn, "    gdn_decode_transform<HeadDim, Rows>(shared, rows, lane, simd_group);",
                  "    // Queries and keys are consumed directly by each chain recurrence.")
    seen = set()

    def flatten(text):
        def add(m):
            path = runtime/m.group(1)
            if path in seen:
                return ""
            seen.add(path)
            return flatten(path.read_text())
        return re.sub(r'^[ \t]*#include "([^"]+)"[ \t]*$', add, text, flags=re.M).replace("#pragma once", "")

    shader = recipe/"decode-profile/strata-mapped/shaders/gdn_exact.metal"
    shader.write_text("#define SPLASH_QWEN4_DRAFT 1\n" + flatten(gdn))
    print("shader", shader.stat().st_size, sha(shader), flush=True)
    backend = dest/"MetalBackend.mm"
    backend.write_text(replace(mm.read_text(), '@"sparse_attention.metal", @"attention_qkv.metal"]',
                               '@"sparse_attention.metal", @"attention_qkv.metal", @"gdn_exact.metal"]'))
    obj = dest/"MetalBackendTree.o"
    subprocess.run(["xcrun", "-sdk", "macosx", "clang++", "-std=c++20", "-O3", "-fobjc-arc",
                    "-mmacosx-version-min=26.4", "-DSPLASH_QWEN4_DRAFT", "-DSPLASH_BACKEND_INSTRUMENTATION=1",
                    "-I"+str(runtime), "-I"+str(runtime/"metal"), "-c", backend, "-o", obj], check=True, timeout=180)
    for filename in ("Trial.hpp", "TrialRun.inc", "GreedyAudit.inc", "Replay.cpp", "head.py"):
        shutil.copyfile(src/filename, dest/filename)
    code = replace((src/"build.py").read_text(), 'repo/"build/engine/metal/MetalBackendInstrumented.o"',
                   'here/"MetalBackendTree.o"')
    (dest/"build.py").write_text(code)
    subprocess.run([sys.executable, "-B", dest/"build.py"], check=True, timeout=420)
    bundle = recipe/"tree"
    bundle.mkdir()
    for k in ("splash-subset", "sources", "decode-profile", "native-mtp-batch"):
        target = dest if k == "native-mtp-batch" else recipe/k
        (bundle/k).symlink_to(Path("..")/target.name)
    atomic_json(bundle/"kernel.json", dict(profile="tree_replay", stage_expert_tiles=True,
                decode_kernel_selection_rows=8, draft_children=None, lookup=True, gdn_metal_sha256=sha(shader),
                binary_sha256=sha(dest/"build/splash-mtp"), builder_sha256=sha(Path(__file__).with_name("mac_kernel.py")),
                tree_builder_sha256=sha(Path(__file__))))
    print("Use --recipe", bundle, flush=True)


if __name__ == "__main__":
    main()
