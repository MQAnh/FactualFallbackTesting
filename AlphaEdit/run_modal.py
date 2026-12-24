import modal
from pathlib import Path

app = modal.App("qwen-dual-edit-30")
cache = modal.Volume.from_name("qwen-alphaedit-30-cache", create_if_missing=True)
base = (modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch==2.5.1", "transformers==4.46.3", "datasets==3.2.0",
                     "huggingface_hub==0.30.2", "numpy==1.26.4", "pyyaml", "matplotlib", "accelerate==1.2.1")
        .pip_install("pyarrow==18.1.0", "pandas==2.2.3", "numpy==1.26.4", "python-dateutil==2.9.0.post0")
        .env({"HF_HOME":"/cache/hf","HF_HUB_DOWNLOAD_TIMEOUT":"180","HF_HUB_DISABLE_PROGRESS_BARS":"1"}))

@app.function(image=base, volumes={"/cache":cache}, timeout=2400)
def prepare():
    from huggingface_hub import snapshot_download
    from datasets import load_dataset
    data = load_dataset("Salesforce/wikitext","wikitext-2-raw-v1",split="train")
    print("train rows", len(data))
    path = snapshot_download("Qwen/Qwen2.5-7B-Instruct",allow_patterns=["*.safetensors","*.json","*.txt"])
    cache.commit()
    return path

image = base
for folder in ['AlphaEdit','memit','rome','util']:
    image = image.add_local_dir(folder,'/job/'+folder,ignore=['**/__pycache__/**','**/*.pyc'])
for file in ['experiment.py','qwen_run.json','qwen_30_facts.jsonl','p1_prompt_templates.json',
             'globals.yml','hparams/AlphaEdit/Qwen2.5-7B-Instruct.json','hparams/MEMIT/Qwen2.5-7B-Instruct.json']:
    image = image.add_local_file(file,'/job/'+file)

@app.function(image=image, volumes={"/cache":cache}, gpu="A100-80GB", memory=65536, timeout=7200)
def benchmark(limit):
    import sys
    sys.path.insert(0,'/job')
    from experiment import run
    return run(cache.commit, limit)

@app.local_entrypoint()
def main(prepared: bool = False, limit: int = 30):
    import json
    if not 1 <= limit <= 30:
        raise ValueError("limit must be in 1..30")
    if not prepared:
        prepare.remote()
    result = benchmark.remote(limit)
    stem = "qwen_results" if limit == 30 else f"smoke_{limit}"
    Path(stem + '.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    from report import render
    render(result, stem)
