"""Create comparable server configurations for one fixed physical GPU."""
import argparse
import json
import re
from pathlib import Path
from common import atomic_json, ROOT, LOCK


def server(mode, candidate, ctx=32768, width=4, *, prefill=4096, moe="auto", draft_backend=None,
           round_beta=False, deterministic=False, synchronous=False):
    values = json.loads((ROOT/"configs/teacher.json").read_text())
    values.update(context_length=ctx, max_running_requests=1, cuda_graph_max_bs_decode=1,
                  chunked_prefill_size=prefill, max_prefill_tokens=ctx if prefill == -1 else prefill)
    if moe != "auto":
        values["moe_runner_backend"] = moe
    if round_beta:
        values["json_model_override_args"] = json.dumps({"gdn_round_beta_to_input_dtype": True})
    if deterministic:
        values["enable_deterministic_inference"] = True
    if synchronous:
        values["disable_overlap_schedule"] = True
    if mode=="ar":
        return values
    values.update(speculative_use_block_verification=True)
    if mode=="mtp":
        return values | dict(speculative_algorithm="NEXTN", speculative_num_steps=3,
                             speculative_eagle_topk=1, speculative_num_draft_tokens=4)
    if (mode not in LOCK or mode=="teacher") and mode!="candidate":
        raise ValueError(f"unknown mode {mode}")
    if mode == "candidate":
        weights = str(candidate)
    else:
        [folder] = [Path(f).parent for f in LOCK[mode]["files"] if Path(f).name == "model.safetensors"]
        weights = str(Path("models")/mode/folder)
    values.update(speculative_algorithm="DFLASH", speculative_draft_model_path=weights,
                  speculative_dflash_block_size=width, speculative_draft_kv_cache_dtype="bf16")
    if draft_backend:
        values["speculative_draft_attention_backend"] = draft_backend
    if mode=="dmtp":
        values.setdefault("speculative_draft_attention_backend", "flashinfer")
        values["speculative_num_draft_tokens"]=width
    return values


def named_drafts(items):
    names = {}
    for item in items:
        label, sep, path = item.partition("=")
        key = label.lower()
        if (not sep or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", label)
                or key in {*LOCK, "ar", "mtp", "candidate"} or key in names):
            raise ValueError(f"invalid or reserved draft alias {label!r}")
        folder = Path(path)
        if not path or not all((folder/name).is_file() for name in ("model.safetensors", "config.json")):
            raise ValueError(f"missing serving artifact for {label}")
        names[key] = (label, folder)
    return list(names.values())


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--candidate",type=Path,required=True)
    ap.add_argument("--draft", action="append", default=[], metavar="NAME=PATH",
                    help="Additional validation checkpoint, with its own manifest and results")
    ap.add_argument("--context",type=int,choices=(4096,32768),default=32768)
    ap.add_argument("--prefill", type=int, choices=(-1, 4096, 8192), default=4096)
    ap.add_argument("--moe", choices=("auto", "marlin", "flashinfer_cutlass"), default="auto")
    ap.add_argument("--draft-backend", choices=("triton", "flashinfer"))
    ap.add_argument("--round-beta", action="store_true", help="Request the Triton GDN beta rounding override")
    ap.add_argument("--deterministic", action="store_true", help="Request deterministic kernels in every mode")
    ap.add_argument("--synchronous", action="store_true", help="Disable overlap scheduling in every mode")
    ap.add_argument("--width", type=int, choices=(4, 8), default=4,
                    help="Use four on the base runtime or eight after applying the QSA ring patch.")
    args=ap.parse_args()
    sweeps = named_drafts(args.draft)
    settings = dict(ctx=args.context, width=args.width, prefill=args.prefill, moe=args.moe,
                    draft_backend=args.draft_backend, round_beta=args.round_beta,
                    deterministic=args.deterministic, synchronous=args.synchronous)
    args.out.mkdir(exist_ok=True,parents=True)
    for mode in ["ar","mtp",*(key for key in LOCK if key!="teacher"),"candidate"]:
        atomic_json(args.out/(mode+".json"),server(mode,args.candidate,**settings))
    for mode, path in sweeps:
        atomic_json(args.out/(mode+".json"),server("candidate",path,**settings))


if __name__=="__main__":
    main()
