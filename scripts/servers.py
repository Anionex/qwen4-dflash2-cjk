"""Create comparable server configurations for one fixed physical GPU."""
import argparse
import json
from pathlib import Path
from common import atomic_json, ROOT


def server(mode, candidate, ctx=32768):
    values = json.loads((ROOT/"configs/teacher.json").read_text())
    values.update(context_length=ctx, max_running_requests=1, cuda_graph_max_bs_decode=1,
                  chunked_prefill_size=4096, max_prefill_tokens=4096)
    if mode=="ar":
        return values
    values.update(speculative_use_block_verification=True)
    if mode=="mtp":
        return values | dict(speculative_algorithm="NEXTN", speculative_num_steps=3,
                             speculative_eagle_topk=1, speculative_num_draft_tokens=4)
    if mode not in ("original","incoai","dmtp","candidate"):
        raise ValueError(f"unknown mode {mode}")
    weights = str(candidate) if mode=="candidate" else f"models/{mode}"
    values.update(speculative_algorithm="DFLASH", speculative_draft_model_path=weights,
                  speculative_dflash_block_size=8, speculative_draft_kv_cache_dtype="bf16")
    if mode=="dmtp":
        values["speculative_draft_attention_backend"]="flashinfer"
    return values


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--candidate",type=Path,required=True)
    ap.add_argument("--context",type=int,choices=(4096,32768),default=32768)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for mode in ("ar","mtp","original","incoai","dmtp","candidate"):
        atomic_json(args.out/(mode+".json"),server(mode,args.candidate,args.context))


if __name__=="__main__":
    main()
