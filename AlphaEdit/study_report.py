"""Build a standalone HTML report. Usage: python study_report.py PATH/TO/results.json"""
import json
import sys
from pathlib import Path
from report import highlight


def build(path):
    result = json.loads(path.read_text())
    groups = result["summary"]
    data = []
    for s in result["results"]:
        f = s["fact"]
        options = {}
        for name,answers in dict(before=s["before"], **s["after"]).items():
            options[name] = {k:dict(html=highlight(v["text"],f,k), score=v["score"])
                             for k,v in answers.items()}
        data.append(dict(id=f["fact_id"],source=f["source"],subject=f["subject"],
                         old=f["o_old"],new=f["o_new"],locality=f["locality_target"],
                         hopold=f["multihop_o_old"],hopnew=f["multihop_o_new"],
                         mismatch=s["mismatch"],legacy=s["legacy_anchor"],fixed=s["anchors"][0],
                         pilot=s["pilot"],prompts=s["prompts"],options=options))
    root = Path(__file__).resolve().parent
    template_path = root / "study300/report_template.html"
    if path.resolve().parent == root / "study300/alpha132":
        template_path = path.with_name("report_template.html")
        folder = root / "evaluation/LLMs-as-a-juide/alpha132"
        for name in result["results"][0]["after"]:
            lines = (folder / (name.split("_")[0] + ".jsonl")).read_text().splitlines()
            labels = {j["fact_id"]: j for j in map(json.loads, lines)}
            if len(labels) != len(lines) or set(labels) != {d["id"] for d in data}:
                raise ValueError(f"Judge fact IDs do not match {name}")
            for d in data:
                d["options"][name]["longform"]["judge"] = labels[d["id"]]
    template = template_path.read_text()
    pack = json.dumps(dict(groups=groups,paired=result["paired"],data=data),ensure_ascii=False,
                      separators=(',',':')).replace('<',r'\u003c')
    path.with_name("report.html").write_text(template.replace("/*DATA*/",pack))


if __name__=="__main__":
    build(Path(sys.argv[1]))
