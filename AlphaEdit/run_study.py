"""Launch from the AlphaEdit repository root with python -m modal run --detach run_study.py."""
import hashlib
import json
import os
from pathlib import Path
import modal
cache = modal.Volume.from_name("qwen-alphaedit-30-cache", create_if_missing=True)
base = (modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch==2.5.1", "transformers==4.46.3", "datasets==3.2.0",
                     "huggingface_hub==0.30.2", "numpy==1.26.4", "pyyaml", "matplotlib", "accelerate==1.2.1")
        .pip_install("pyarrow==18.1.0", "pandas==2.2.3", "numpy==1.26.4", "python-dateutil==2.9.0.post0")
        .env({"HF_HOME":"/cache/hf","HF_HUB_DOWNLOAD_TIMEOUT":"180","HF_HUB_DISABLE_PROGRESS_BARS":"1"}))

app = modal.App("qwen-fallback-300")
repo = Path(os.environ.get("PILOT_REPO","/Users/admin/Documents/Lab/Jailbreak_Backdoor_KnowledgeEditing/Code/Decoupling-Write-Time-Poisoning-"))
files = {str(p):p for folder in ["AlphaEdit","memit","rome","util"] for p in Path(folder).glob("*.py")}
for p in ("experiment.py","globals.yml","qwen_run.json","p1_prompt_templates.json",
          "hparams/AlphaEdit/Qwen2.5-7B-Instruct.json","hparams/MEMIT/Qwen2.5-7B-Instruct.json",
          "study300/worker.py","study300/context_base.py","study300/spec.json","study300/facts.jsonl"):
    files[p] = Path(p)
for p in ("src/common/schemas.py","src/editors/base.py","src/editors/alphaedit.py","configs/sprint_p1.yaml"):
    files[p] = repo / p
image = base
digest = hashlib.sha256()
for name, path in sorted(files.items()):
    if modal.is_local():
        digest.update(name.encode())
        digest.update(path.read_bytes())
    image = image.add_local_file(path, "/job/"+name)
key = digest.hexdigest()[:16]


@app.function(image=image,volumes={"/cache":cache},gpu="A100-80GB",cpu=6,memory=65536,
              max_containers=10,timeout=7200,retries=1)
def block(indices, version, method):
    import sys
    os.chdir("/job")
    sys.path.insert(0,"/job")
    from study300.worker import run
    return run(indices,version,cache.commit,method)


@app.local_entrypoint()
def main(smoke:bool=False, method:str="AlphaEdit"):
    assert method in ("AlphaEdit","MEMIT")
    target = Path("study300")/key
    target.mkdir(exist_ok=True)
    print("Study",key,flush=True)
    def save(rows):
        for row in rows:
            assert row["key"] == key and all(arm+"_"+method in row["after"] for arm in ["E1","E2","E3","E4"])
            assert all(resp.keys()==row["prompts"].keys() for resp in row["after"].values())
            path = target / ('%03d.json'%row["index"])
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row,ensure_ascii=False))
            tmp.replace(path)
        print("Downloaded",len(list(target.glob("*.json"))),flush=True)
    indices = [0,101,200] if smoke else list(range(300))
    def complete(i):
        path = target / ("%03d.json"%i)
        return path.exists() and ("E4_"+method in json.loads(path.read_text())["after"])
    pending = [i for i in indices if not complete(i)]
    # Mix sources so each GPU sees a similar number of multi-hop examples.
    pending.sort(key=lambda i:(i%100,i//100))
    size = 1 if smoke else 5
    jobs = [(pending[i:i+size],key,method) for i in range(0,len(pending),size)]
    if jobs:
        for rows in block.starmap(jobs,order_outputs=False):
            save(rows)
    assert all(complete(i) for i in indices)
    print("Done",key,len(indices))
