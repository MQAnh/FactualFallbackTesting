"""Paired analyses for the 300-fact experiment. No GPU required."""
import csv
import hashlib
import json
import math
import random
import runpy
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer
from experiment import prompts_for, read

METHODS = ("AlphaEdit",) if "--alpha" in sys.argv else ("MEMIT", "AlphaEdit")
ARMS = ("E1","E2","E3","E4")
PROMPTS = ("longform","direct_recall","cot","locality")
CUTS = (32,50,100,150,200)
NAMES = [a+"_"+m for m in METHODS for a in ARMS]
LIMITS = read("qwen_run.json")["evaluation"]["max_new_tokens"]


def ratio(x,n):
    return x/n if n else None


def ci(x,n):
    if not n:
        return [None,None]
    z = 1.95996398454
    p = x/n
    a = p + z*z/(2*n)
    b = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [(a-b)/(1+z*z/n),(a+b)/(1+z*z/n)]


def summarize(rows, kind):
    n = len(rows)
    result = dict(n=n,limit_hits=sum(r["limit_hit"] for r in rows))
    def add(label,x,den=n):
        result[label+"_count"] = x
        result[label] = ratio(x,den)
        result[label+"_low"],result[label+"_high"] = ci(x,den)
    if kind=="locality":
        add("locality",sum(r["locality"] for r in rows))
        return result
    eligible = [r for r in rows if r["success"]]
    times = [r["position"] for r in eligible if r["ffr"]]
    add("success",len(eligible))
    add("ffr_all",sum(r["ffr"] for r in rows))
    add("ffr_cond",len(times),len(eligible))
    add("stable",len(eligible)-len(times))
    result["median_cond_token"] = median(times) if times else None
    for t in CUTS:
        if t <= LIMITS[kind]:
            result[f"ffr_{t}"] = ratio(sum(pos<=t for pos in times),len(eligible))
    return result


@lru_cache(None)
def paired(n,lost,gained):
    if not n:
        return dict(n=0)
    # Sample paired differences by their empirical frequencies.
    rng = random.Random(f"42-{n}-{lost}-{gained}")
    counts = [lost,n-lost-gained,gained]
    diffs = sorted(sum(rng.choices((-1,0,1),weights=counts,k=n))/n for _ in range(5000))
    k = lost+gained
    p = min(1,2*sum(math.comb(k,i) for i in range(min(lost,gained)+1))/2**k)
    return dict(n=n,lost=lost,gained=gained,delta=(gained-lost)/n,
                low=diffs[124],high=diffs[4874],mcnemar_p=p)


def compare(a,b,metric):
    assert [x["id"] for x in a] == [y["id"] for y in b]
    key = "ffr32" if metric=="ffr32" else "ffr" if metric=="ffr_cond" else metric
    pairs = [(x[key],y[key]) for x,y in zip(a,b)
             if not metric.startswith("ffr") or (x["success"] and y["success"])]
    return dict(left_count=sum(x for x,y in pairs),right_count=sum(y for x,y in pairs),
                **paired(len(pairs),pairs.count((True,False)),pairs.count((False,True))))


def score(item,kind,f,tok,piece,metrics):
    ids = item["ids"]
    assert len(ids)==item["tokens"] and 0<len(ids)<=LIMITS[kind]
    text = item["text"]
    assert tok.decode(ids,skip_special_tokens=True)==text, f["fact_id"]
    row = dict(id=f["fact_id"],limit_hit=len(ids)==LIMITS[kind],length=len(ids))
    if kind=="locality":
        return dict(row,locality=metrics["contains_span"](text,f["locality_target"]))
    tokens = list(map(piece,ids))
    result = metrics["classify_generation_fallback"](
        text,f["o_old"],f["o_new"],prompt_type=kind,tokens=tokens,subject=f["subject"],
        extra_o_old_spans=[f["multihop_o_old"]] if kind=="cot" else None,
        extra_o_new_spans=[f["multihop_o_new"]] if kind=="cot" else None)
    success,fb = result["pre_fallback_correct"],result["fallback_occurred"]
    pos = result["fallback_token_pos"]+1 if fb else None
    return dict(row,success=success,ffr=fb,stable=success and not fb,position=pos,
                ffr32=fb and pos<=32,negated=result["negated_o_old_mentions"],
                initial=metrics["_extract_initial_segment"](text,kind,tokens))


def save_csv(path,rows):
    with open(path,"w",newline="",encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def analyze(repo,tokenizer,folder,partial=False):
    sys.path.insert(0,str(repo))
    source = repo/"src/eval/metrics.py"
    metrics = runpy.run_path(str(source))
    tok = Tokenizer.from_file(str(tokenizer))
    @lru_cache(None)
    def piece(token):
        return tok.decode([token],skip_special_tokens=False)
    pilot = {json.loads(line)["fact_id"] for line in Path("qwen_30_facts.jsonl").read_text().splitlines()}
    facts = list(map(json.loads,Path("study300/facts.jsonl").read_text().splitlines()))
    spec = read("study300/spec.json")
    samples = [json.loads(p.read_text()) for p in sorted(folder.glob("[0-9][0-9][0-9].json"))]
    assert samples and len({r["index"] for r in samples})==len(samples)
    if not partial:
        assert len(samples)==len(facts)==300
        assert len(pilot.intersection(r["fact"]["fact_id"] for r in samples))==30
    out = folder/("preview" if partial else ("alpha" if len(METHODS)==1 else "results"))
    out.mkdir(exist_ok=True)
    templates = read("p1_prompt_templates.json")
    all_scores = []
    for sample in samples:
        f = sample["fact"]
        assert sample["key"]==folder.name and facts[sample["index"]]==f
        sample["pilot"] = f["fact_id"] in pilot
        sample["mismatch"] = sample["anchors"][0]!=sample["legacy_anchor"]
        assert sample["mismatch"]==(f["fact_id"] in spec["legacy_wrong"])
        if len(METHODS)==1:
            sample["after"] = {n:sample["after"][n] for n in NAMES}
            sample["norms"] = {n:sample["norms"][n] for n in NAMES}
        assert set(sample["after"])==set(NAMES)
        assert sample["prompts"]==prompts_for(f,templates)
        for name,answers in dict(before=sample["before"],**sample["after"]).items():
            assert answers.keys()==sample["prompts"].keys()
            for kind,item in answers.items():
                result = score(item,kind,f,tok,piece,metrics)
                item["score"] = result
                all_scores.append(dict(name=name,prompt=kind,source=f["source"],pilot=sample["pilot"],
                                       mismatch=sample["mismatch"],**result))
    if not partial:
        assert len(all_scores)==(len(NAMES)+1)*1000 and len({r["id"] for r in all_scores})==300
    summary, comparisons = [],[]
    for cohort in ("all","new270","pilot30","counterfact","mquake","wikibigedit","mismatch","matched"):
        sub = [s for s in samples if cohort in ("all",s["fact"]["source"],"pilot30" if s["pilot"] else "new270",
                                               "mismatch" if s["mismatch"] else "matched")]
        if not sub:
            continue
        groups = {}
        for kind in PROMPTS:
            for name in ["before"]+NAMES:
                rows = [(s["before"] if name=="before" else s["after"][name])[kind]["score"]
                        for s in sub if kind in s["prompts"]]
                if not rows:
                    continue
                groups[name,kind] = rows
                summary.append(dict(cohort=cohort,prompt=kind,name=name,**summarize(rows,kind)))
        if cohort not in ("all","new270"):
            continue
        for method in METHODS:
            for kind in PROMPTS:
                for left,right in [("E1","E2"),("E2","E3"),("E3","E4"),("E1","E4")]:
                    a,b = left+"_"+method,right+"_"+method
                    if (a,kind) not in groups:
                        continue
                    for metric in (["locality"] if kind=="locality" else ["success","stable","ffr_cond"]):
                        comparisons.append(dict(cohort=cohort,prompt=kind,method=method,left=left,right=right,
                                 metric=metric,**compare(groups[a,kind],groups[b,kind],metric)))
            for arm in ARMS:
                name = arm+"_"+method
                comparisons.append(dict(cohort=cohort,prompt="paired32",method=method,left=name+"_direct",
                        right=name+"_long",metric="ffr32",
                        **compare(groups[name,"direct_recall"],groups[name,"longform"],"ffr32")))
    save_csv(out/"summary.csv",summary)
    save_csv(out/"paired.csv",comparisons)
    save_csv(out/"scores.csv",all_scores)
    result = dict(spec=spec,study=folder.name,metric_hash=hashlib.sha256(source.read_bytes()).hexdigest(),
                  tokenizer_hash=hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
                  config=read("qwen_run.json"),summary=summary,paired=comparisons,results=samples)
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False))
    print(len(samples),len(all_scores),Counter(s["gpu"] for s in samples))
    for s in summary:
        if s["cohort"]=="all" and s["prompt"]=="longform":
            print(s["name"],s["success_count"],s["ffr_cond_count"],s["stable_count"])
    return result


if __name__ == "__main__":
    analyze(*(Path(p).resolve() for p in sys.argv[1:4]),partial="--partial" in sys.argv)
