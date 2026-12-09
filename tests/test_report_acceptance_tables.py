"""Construct aggregate-only synthetic fixtures with the real results.py reducer."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"report"))
import acceptance_tables as t
from bench_report import spread
import results


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf8")


def groups(modes, counts, mac=False):
    out = {}
    for index, (lang, prompts) in enumerate(counts.items()):
        key = "lang/"+lang if mac and lang != "all" else lang
        metrics = {}
        for i, mode in enumerate(modes):
            rates = [10+index+i, 17+index+i, 31+index+i]
            outputs = [prompts*n for n in (30, 50, 80)]
            seconds = sum(n/rate for n, rate in zip(outputs, rates))
            al = None if mode == "ar" else 2+i*.13
            al_stats = None if al is None else spread([al]*3)
            if mac:
                m = dict(trials=[dict(e2e_tps=r) for r in rates], e2e_tps_spread=spread(rates),
                         calls=prompts*3, al_spread=al_stats, output=sum(outputs), e2e_s=seconds,
                         e2e_tps=sum(outputs)/seconds)
            else:
                m = dict(trials=[dict(tokens_s=r) for r in rates], repeated_tokens_s=spread(rates),
                         prompts=prompts, requests=prompts*3, repeated_al=al_stats, outputs=sum(outputs),
                         seconds=seconds, tokens_s=sum(outputs)/seconds)
            metrics[mode] = dict(al=al, **m)
        out[key] = dict(metrics=metrics, candidate_vs={})
    return out


def fixture(folder):
    path = folder/"summary/paired_results.json"
    frozen = "a"*64
    gpu, mac = folder/"server/report-greedy.json", folder/"mac/comparisons.json"
    gpu_spec = dict(hardware=dict(gpu=t.GPU, gpu_uuid_hash="b"*64, engine_source={"models/dflash.py":"d"*64}),
                    target=t.LOCK["teacher"]["revision"])
    inventory = {m: deepcopy(gpu_spec) for m in t.SERVER}
    inventory["candidate"]["draft_sha256"] = frozen
    metadata = dict(split="test", phase="greedy", baseline="ar", candidate="candidate", stopping="natural_eos_or_cap",
                    settings_differences={})
    counts = dict(zh=72, ja=33, ko=33, en=31, code=31, all=200)
    server_raw = dict(**metadata, metadata=inventory, groups=groups(t.SERVER, counts))
    write(gpu, server_raw)
    server = dict(**metadata, platform="server", modes=list(t.SERVER), package="server", candidate_sha256=frozen,
                  hardware=t.GPU, target=gpu_spec["target"], params=t.params("greedy", 128, True),
                  context_limit=32768, ar_settings={"enable_deterministic_inference":False,"max_running_requests":1},
                  report=results.evidence(gpu, path.parent),
                  groups=results.tables(server_raw["groups"], "ar", False, False))
    mac_raw = dict(suites=["audit", "main", "public"], public_supplement=True, candidate_sha256=frozen)
    mac_studies = []
    for suite, quota, modes in (("main",12,t.MAIN),("public",4,t.PUBLIC)):
        counts = {k:quota for k in t.LANGS} | {"all":quota*5}
        subset = groups(modes, counts, mac=True)
        mac_raw[suite] = dict(prompts=quota*5, per_lang=quota, calls=quota*5*len(modes)*3, groups=subset)
        mac_studies.append(dict(platform="mac", package="mac", hardware=t.MAC, target=t.METHOD["target"],
                                candidate_sha256=frozen, suite=suite, split="test", phase="greedy",
                                baseline="ar", candidate="cjk", stopping="natural_eos_or_cap",
                                settings_differences={}, modes=list(modes), context_limit=4096,
                                params={"temperature":0, "max_new_tokens":128},
                                groups=results.tables(subset, "ar", True, False)))
    write(mac, mac_raw)
    for s in mac_studies:
        s["report"] = results.evidence(mac, path.parent)
    root = dict(schema="qwen4-dflash2-cjk/paired-v1", seed=20261209, studies=[server, *mac_studies])
    write(path, root)
    return path, root, server_raw, mac_raw


class ReportTableTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path, self.summary, self.server, self.mac = fixture(self.dir)
        self.out = self.dir/"insert.tex"

    def test_build_clean_rebuild_and_metric_definitions(self):
        args = ["--input", str(self.path), "--out", str(self.out)]
        t.main(args)
        contents = self.out.read_bytes()
        a, b = self.out.read_text().split(r"\end{table*}")[:2]
        self.assertEqual(contents.count(rb"\begin{table*}"), 2)
        self.assertIn("200 prompts (72 Chinese)", a)
        self.assertIn("12 Chinese", b)
        self.assertIn("4 Chinese", b)
        for m in t.SERVER:
            full, zh = (self.server["groups"][k]["metrics"][m] for k in ("all", "zh"))
            line = [t.NAMES[m], t.number(full["tokens_s"]), t.number(zh["tokens_s"]),
                    t.number(zh["repeated_tokens_s"]["sd"]), t.number(zh["al"], 3)]
            self.assertIn(" & ".join(line)+r" \\", a)
        for m in t.PUBLIC:
            cells = [t.NAMES[m]]
            for name in ("main","public"):
                original = self.mac[name]["groups"]["lang/zh"]["metrics"].get(m)
                if original is None:
                    cells += ["n/r"]*3
                    continue
                rates = [x["e2e_tps"] for x in original["trials"]]
                self.assertNotAlmostEqual(statistics.mean(rates), original["e2e_tps"])
                cells.extend([t.number(original["e2e_tps"]), f"{t.number(statistics.mean(rates))} "
                              +r"$\pm$ "+t.number(statistics.stdev(rates)), t.number(original["al"], 3)])
            self.assertIn(" & ".join(cells)+r" \\", b)
        self.assertIn("Target only (AR)", b)
        self.assertEqual(b.count("n/r & n/r & n/r"), 2)
        self.assertNotIn(str(self.dir), a+b)
        self.assertNotIn("gpu_uuid_hash", a+b)
        self.assertIn(t.digest(self.path.read_bytes()), a)
        self.out.write_text("edited\n")
        with self.assertRaisesRegex(ValueError, "edited"):
            t.main(["--clean", "--out", str(self.out)])
        self.out.write_bytes(contents)
        t.main(["--clean", "--out", str(self.out)])
        self.assertFalse(self.out.exists())
        t.main(args)
        self.assertEqual(contents, self.out.read_bytes())

    def test_reject_wrong_grid_settings_suite_and_source_hash(self):
        for i, key, value in [(0,"platform","mac"), (0,"split","validation"), (0,"phase","sample"),
                              (0,"modes",list(t.SERVER[:-1])), (0,"modes",[*t.SERVER,"candidate"]),
                              (0,"settings_differences",{"ar":["hardware"]}), (0,"hardware","other"),
                              (2,"hardware","Apple M4"), (1,"target","other"),
                              (2,"candidate_sha256","b"*64), (1,"suite","public")]:
            with self.subTest(i=i, key=key):
                raw = deepcopy(self.summary)
                raw["studies"][i][key] = value
                write(self.path, raw)
                with self.assertRaises(ValueError):
                    t.build(self.path)
        raw = deepcopy(self.summary)
        raw["studies"].append(deepcopy(raw["studies"][0]))
        write(self.path, raw)
        with self.assertRaisesRegex(ValueError, "one complete"):
            t.build(self.path)
        write(self.path, self.summary)
        (self.dir/"mac/comparisons.json").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            t.build(self.path)

    def test_integrity_of_compared_hardware_and_trial_spread(self):
        md = self.server["metadata"]["original"]
        md["hardware"]["gpu_uuid_hash"] = "f"*64
        write(self.dir/"server/report-greedy.json", self.server)
        self.summary["studies"][0]["report"] = results.evidence(self.dir/"server/report-greedy.json", self.path.parent)
        write(self.path, self.summary)
        with self.assertRaisesRegex(ValueError, "different hardware"):
            t.build(self.path)
        md["hardware"] = self.server["metadata"]["ar"]["hardware"]
        for m in self.server["metadata"].values():
            m["hardware"]["engine_source"]["variant/runner"] = "e"*64
        write(self.dir/"server/report-greedy.json", self.server)
        self.summary["studies"][0]["report"] = results.evidence(self.dir/"server/report-greedy.json", self.path.parent)
        write(self.path, self.summary)
        with self.assertRaisesRegex(ValueError, "regular SGLang"):
            t.build(self.path)

        self.path, self.summary, self.server, self.mac = fixture(self.dir)
        self.mac["main"]["groups"]["lang/zh"]["metrics"]["mtp"]["e2e_tps_spread"]["mean"] += 1
        self.save_mac()
        with self.assertRaisesRegex(ValueError, "mean or SD"):
            t.build(self.path)
        self.mac["public"]["per_lang"] = 3
        self.mac["main"]["groups"]["lang/zh"]["metrics"]["mtp"]["e2e_tps_spread"]["mean"] -= 1
        self.save_mac()
        with self.assertRaisesRegex(ValueError, "suite size"):
            t.build(self.path)

    def save_mac(self):
        path = self.dir/"mac/comparisons.json"
        write(path, self.mac)
        for s in self.summary["studies"][1:]:
            s["report"] = results.evidence(path, self.path.parent)
        write(self.path, self.summary)

    def test_reports_require_verified_local_aggregates_and_exact_trial_grid(self):
        self.summary["studies"][0]["groups"]["all"]["metrics"]["candidate"]["trials"] = 2
        write(self.path, self.summary)
        with self.assertRaisesRegex(ValueError, "disagree"):
            t.build(self.path)
        for href in ("../mac/raw.jsonl", "https://example.com/comparisons.json", "/private/comparisons.json"):
            with self.assertRaisesRegex(ValueError, "local link"):
                t.aggregate(self.dir, dict(href=href, sha256="1"*64), "comparisons.json")

    @unittest.skipUnless(shutil.which("pandoc"), "Pandoc unavailable")
    def test_fragments_in_paper_markdown(self):
        import latex
        tex = ("\n".join([r"\title{Example}", r"\author{Team}", r"\begin{document}",
                          r"\begin{abstract}English.\end{abstract}", r"\begin{zhabstract}中文。\end{zhabstract}",
                          t.build(self.path), r"\end{document}"]))
        aux = "\n".join([r"\newlabel{tab:acceptance-server}{{1}{1}}", r"\newlabel{tab:acceptance-mac}{{2}{1}}"])
        md = latex.markdown(tex, aux)
        for text in ("Table 1", "Table 2", "Public supplement (Chinese)", "Abliterated-v2 DMTP", "Heretic", "TC-v1"):
            self.assertIn(text, md)
        self.assertNotIn("cmidrule", md)
        self.assertNotIn("multicolumn", md)


if __name__ == "__main__":
    unittest.main()
