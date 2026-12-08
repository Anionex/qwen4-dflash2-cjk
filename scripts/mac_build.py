"""Build a sequential Mac benchmark from the pinned, already-built Mac recipes checkout.

Use Anionex/qwen4-mac-recipes at c63af32d569bd939d978d2099561d096672ef228.
Follow its build_splash.py instructions with incoai/splash at
150a5c52b1a89f6ed398ca2079a477daf7ca993f. A full checkout is needed because
the source archive omits dev/benchmarks. Run this in a disposable checkout.
Only native-mtp-batch is written. No changes to the serving application.
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r}, check pinned versions")
    return text.replace(old, new)


LOOP = """
  for (size_t index = 0; index < paths.size(); ++index) {
    @autoreleasepool {
      const auto prompt = readTokens(paths[index]);
      require(!prompt.empty() && prompt.size() + limit <= lastEnd, "bad prompt length");
      for (uint32_t tok : prompt) require(tok < vocabulary, "invalid input token");
      if (mtp_trial::fd >= 0) {
        std::array<uint32_t,5> reset{5,0,0,0,0};
        mtp_trial::transfer(reset.data(), sizeof(reset), true);
        char ack = 0;
        mtp_trial::transfer(&ack, 1, false);
        require(ack == 'R', "MTP reset failed");
        mtp_trial::priorPosition = 0;
        mtp_trial::hasPrefilledSeed = false;
        mtp_trial::prompt.clear();
        mtp_trial::verified.clear();
      }
      std::fprintf(stderr, "request=%zu\\n", index);
      const auto dest = std::filesystem::path(argv[4]) / (std::to_string(index)+".ids");
      generate(executor, prompt, limit, pageTable, windowTables, dest.c_str());
      std::fflush(stdout);
    }
  }
"""

RESET = """            if first == 5:
                # Mirror the upstream reset while preserving the bound quantized head.
                model._cache = model.make_cache()
                model._seed_token = model._seed_hidden = None
                model._next_position = model._round_appended = model._draft_round = 0
                model.accept_lens, model.draft_lens = [], []
                previous = previous_bonus = None
                position = 0
                sock.sendall(b"R")
                continue
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    recipe = parser.parse_args().recipe.resolve()
    original = recipe / "native-mtp"
    dest = recipe / "native-mtp-batch"
    build = (original / "build.py").read_text()
    if hashlib.sha256(build.encode()).hexdigest() != "559679f1907cb3a656b07d4032f2265a4ecb71a7702db6f87a35b34b31da49fa":
        raise ValueError("unexpected native-mtp/build.py")
    if not (recipe / "splash-subset/dev/benchmarks/teacher_logits.mm").exists():
        raise ValueError("use a full Splash checkout, including dev/benchmarks")
    dest.mkdir(exist_ok=True)
    for filename in ("Trial.hpp", "GreedyAudit.inc", "Replay.cpp"):
        shutil.copyfile(original / filename, dest / filename)
    trial = (original / "TrialRun.inc").read_text()
    trial = replace(trial, "  executor.beginColdRequest", "  auto began = Clock::now();\n  executor.beginColdRequest")
    trial = replace(trial, "  executor.end(1);",
                    "  executor.end(1);\n  double total = std::chrono::duration<double>(Clock::now()-began).count();")
    trial = replace(trial, "prompt=%zu output=%zu", "e2e_s=%.9f prompt=%zu output=%zu")
    trial = replace(trial, "prompt.size(), emitted.size(), cycles", "total, prompt.size(), emitted.size(), cycles")
    (dest / "TrialRun.inc").write_text(trial)
    worker = (original / "run.py").read_text().split("def main():")[0]
    (dest / "head.py").write_text(replace(worker, "            if first in (2,4):", RESET + "            if first in (2,4):"))
    # The Qwen4 patch moved the capture into the next mixer's input path.
    # Skip only that auxiliary copy for target-only and MTP decoding.
    old = next(line for line in build.splitlines() if "The draft reads a decode step" in line)
    condition = "if (index && weights_.layout.family == kQwen4Moe35B.family)"
    guarded = condition.replace("if (index", "if (!mtp_trial::linear && index")
    build = replace(build, old, f"target = replace(target, {condition!r}, {guarded!r})")
    build = replace(build, "  const auto tokens = readTokens(argv[3]);", """
  std::ifstream list(argv[3]);
  std::vector<std::string> paths;
  for (std::string path; std::getline(list,path);) paths.push_back(path);
  require(!paths.empty(), "missing prompts");
  const auto tokens = readTokens(paths.front());""")
    build = replace(build, "lastEnd = tokens.size() + limit", 'lastEnd = parseNumber(std::getenv("MAC_CONTEXT"), "context")')
    build = replace(build, "  generate(executor, tokens, limit, pageTable, windowTables, argv[4]);",
                    LOOP.replace("\\", "\\\\"))
    (dest / "build.py").write_text(build)
    subprocess.run([sys.executable, dest / "build.py"], check=True, timeout=420)


if __name__ == "__main__":
    main()
