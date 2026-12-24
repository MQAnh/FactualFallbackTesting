"""Fetch only completed checkpoints, without launching GPU jobs."""
import json
from pathlib import Path
import modal

cache = modal.Volume.from_name("qwen-alphaedit-30-cache")
key = "04b0cd2a68dfcd4b"
out = Path("study300") / key
facts = list(map(json.loads,Path("study300/facts.jsonl").read_text().splitlines()))
for version in (key,"ad943f0b39efb78e"):
    folder = "study300-"+version
    for entry in cache.listdir("/"+folder):
        filename = Path(entry.path).name
        if not filename.endswith(".json") or not filename[:-5].isdigit():
            continue
        path = out/filename
        if path.exists():
            continue
        row = json.loads(b"".join(cache.read_file("/"+folder+"/"+filename)))
        assert row["key"]==version and facts[int(filename[:-5])]==row["fact"]
        if version!=key:
            row["original_key"]=version
            row["key"]=key
        assert len(row["after"]) in (4,8)
        path.write_text(json.dumps(row,ensure_ascii=False))
        print("Recovered",filename,flush=True)
print("Total",len(list(out.glob("*.json"))))
