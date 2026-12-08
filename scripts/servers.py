"""Create comparable server configurations for one fixed physical GPU."""
import argparse
import json
from pathlib import Path
from common import atomic_json, ROOT, LOCK


def server(mode, candidate, ctx=32768, width=4):
    values = json.loads((ROOT/"configs/teacher.json").read_text())
    values.update(context_length=ctx, max_running_requests=1, cuda_graph_max_bs_decode=1,
                  chunked_prefill_size=4096, max_prefill_tokens=4096)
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
    if mode=="dmtp":
        values["speculative_draft_attention_backend"]="flashinfer"
        values["speculative_num_draft_tokens"]=width
    return values


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--candidate",type=Path,required=True)
    ap.add_argument("--context",type=int,choices=(4096,32768),default=32768)
    ap.add_argument("--width", type=int, choices=(4, 8), default=4,
                    help="Target verification slots. The pinned QSA pending ring holds four.")
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for mode in ["ar","mtp",*(key for key in LOCK if key!="teacher"),"candidate"]:
        atomic_json(args.out/(mode+".json"),server(mode,args.candidate,args.context,args.width))


if __name__=="__main__":
    main()
