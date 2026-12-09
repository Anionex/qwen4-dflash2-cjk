"""Retain compact audit columns from the verified readout bank used by the probes."""
from safetensors.torch import load_file,save_file
from probe_bank import DIR
import experiment as e

def main():
    meta=e.read(DIR/'readouts.json')
    path=DIR/'readouts.safetensors'
    assert e.sha(path)==meta['archive']
    d={k:v for k,v in load_file(path).items() if k not in {'late','fused','early','teacher'}}
    output=DIR/'attributes.safetensors'
    if output.exists():
        saved=load_file(output)
        assert saved.keys()==d.keys() and all(saved[k].equal(v) for k,v in d.items())
    else:save_file(d,output,metadata={'archive':meta['archive']})
if __name__=='__main__':main()
