"""Refresh the public model inventory at fixed revisions. Fetch metadata only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import quote

API = "https://huggingface.co/api/models"
ZONE = timezone(timedelta(hours=8))


def now():
    return datetime.now(ZONE).isoformat(timespec="seconds")


def read(url):
    if not url.startswith((API+"?",API+"/")):
        raise ValueError("unexpected registry URL")
    with tempfile.TemporaryDirectory() as tmp:
        headers = Path(tmp)/"h"
        raw = subprocess.check_output(["curl","-q","-fsS","--retry","2","--connect-timeout","12",
                                       "--max-time","50","--max-filesize","12000000","-D",str(headers),
                                       "-H","Cache-Control: no-cache",url],timeout=170)
        links=re.findall(r'<(https://huggingface[.]co/api/models[^>]+)>;\s*rel="next"',
                         headers.read_text(),re.I)
    return json.loads(raw),hashlib.sha256(raw).hexdigest(),links[-1] if links else None


def listing(item):
    name,prev=item
    url=prev["search"]
    start=now()
    rows,hashes=[],[]
    while url:
        page,sha,url=read(url)
        if not isinstance(page,list) or sha in hashes or len(hashes)>20:
            raise ValueError("unexpected or duplicate page")
        rows.extend(page)
        hashes.append(sha)
    return name,dict(search=prev["search"],previous=prev["count"],count=len(rows),start=start,
                     through=now(),pages_sha256=hashes),rows


def inspect(row):
    name,sha = row["id"],row["sha"]
    if not re.fullmatch("[a-f0-9]{40}",sha):
        raise ValueError("unresolved public revision")
    url = API+"/"+quote(name,safe="/")+"/revision/"+sha+"?blobs=true"
    spec,_,_=read(url)
    if spec["sha"]!=sha:
        raise ValueError("revision changed")
    files=[f["rfilename"] for f in spec["siblings"]]
    short=[p for p in files if re.search(r"dflash|draft|dmtp|dwarp|eagle|speculat|dfly",p,re.I)]
    if "model.safetensors" in files:
        short.append("model.safetensors")
    flags=[t for t in spec.get("tags",[]) if re.search(r"dflash|draft|dmtp|dwarp|speculat|dfly",t,re.I)]
    return dict(id=name,revision=sha,modified=row["lastModified"],api=url,matched_files=short,
                tags=flags,total_files=len(files))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous",type=Path,default=Path("evidence/comparison/update.json"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    base=json.loads(a.previous.read_bytes())
    since=datetime.fromisoformat(base["through"])-timedelta(minutes=5)
    report=dict(start=now(),since=since.isoformat(),queries={},scope="Anonymous metadata. Five-minute overlap. "
                "Inspect changed Qwen4 35B entries by model name, related tags and matched filenames.")
    recent={}
    with ThreadPoolExecutor(4) as pool:
        for key,info,rows in pool.map(listing,base["queries"].items()):
            report["queries"][key]=info
            changed=[r for r in rows if datetime.fromisoformat(r["lastModified"])>=since]
            info["recent"]=len(changed)
            print(key,len(rows),len(changed),flush=True)
            for r in changed:
                recent[r["id"],r["sha"]]=r
        report["recent_unique"]=len(recent)
        relevant=[r for _,r in sorted(recent.items()) if re.search("qwen.?4.*35.?b|35.?b.*qwen.?4",r["id"],re.I)]
        report["records"]=list(pool.map(inspect,relevant))
    report["through"]=now()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f:json.dump(report,f,indent=2,sort_keys=True);f.write("\n")


if __name__=="__main__":
    main()
