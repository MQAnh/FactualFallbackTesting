"""Compare stored Qwen runs. Pass the same arguments as score_qwen.py."""
import json
import runpy
import sys
from collections import Counter
from html import escape
from pathlib import Path

from tokenizers import Tokenizer

from report import highlight


def main(repo, tokenizer):
    sys.path.insert(0, str(repo))
    score = runpy.run_path(str(repo / "src/eval/metrics.py"))["classify_generation_fallback"]
    tok = Tokenizer.from_file(str(tokenizer))
    pilot = repo / "runs/ke-093e1f4-repro"
    old_facts = {f["fact_id"]: f for f in map(json.loads, (pilot / "qwen_30_facts.jsonl").read_text().splitlines())}
    current = json.loads(Path("qwen_results.json").read_text())["results"]
    saved = json.loads(Path("qwen_metrics.json").read_text())["groups"]
    assert set(old_facts) == {r["fact"]["fact_id"] for r in current}
    page = ['''<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen · Pilot 093e1f4 và lượt hiện tại</title>
<style>body{font:16px/1.5 system-ui;background:#f5f7fa;color:#15394d;max-width:1200px;margin:auto;padding:2%}
table{border-collapse:collapse;width:100%}td,th{padding:9px;text-align:left;border-bottom:1px solid #abc}
th{background:#15394d;color:white}details{padding:12px;background:white;margin:10px 0}
summary{cursor:pointer;font-weight:bold}section{display:grid;grid-template-columns:1fr 1fr;gap:20px}
pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere}.old{background:#ffcfbd}.new{background:#a0eed2}
@media(max-width:750px){section{display:block}}</style>
<h1>Qwen2.5-7B-Instruct · So sánh FFR theo fact</h1>
<p>Pilot chạy lại 093e1f4 và lượt hiện tại · 30 fact · intervention = none.
FFR có điều kiện chỉ xét các phản hồi đúng ban đầu. Hai cột cuối dùng cùng tập fact đúng ban đầu ở cả hai lượt.</p>
<table><tr><th>Phương pháp</th><th>Prompt</th><th>Pilot</th><th>Hiện tại</th><th>Pilot · chung</th><th>Hiện tại · chung</th></tr>''']
    details = []
    for method in ("AlphaEdit", "MEMIT"):
        path = pilot / f"runs/phase1_5_pilot_v2/n1_{method.lower()}.jsonl"
        logs = {(r["fact_id"], r["prompt_type"]): r for r in map(json.loads, path.read_text().splitlines())
                if r["intervention"] == "none"}
        assert len(logs) == 70
        for kind in ("longform", "direct_recall", "cot"):
            cases = next(g["cases"] for g in saved if g["method"] == method and g["prompt"] == kind)
            pairs = []
            for case in cases:
                row = current[case["index"]-1]
                fact = row["fact"]
                fid = case["fact_id"]
                old = logs[fid, kind]
                assert all(fact[k] == old_facts[fid][k] for k in ("subject","prompt","o_old","o_new","multihop_o_old","multihop_o_new"))
                assert old["prompt"] == row["prompts"][kind]
                pair = []
                for item, text in [(old, old["generated_text"]), (case, row["after"][method][kind]["text"])]:
                    tokens = [tok.decode([i],skip_special_tokens=False) for i in tok.encode(text,add_special_tokens=False).ids]
                    s = score(text, fact["o_old"], fact["o_new"], subject=fact["subject"], prompt_type=kind,
                              tokens=tokens, extra_o_old_spans=[fact["multihop_o_old"]] if kind=="cot" else None,
                              extra_o_new_spans=[fact["multihop_o_new"]] if kind=="cot" else None)
                    assert all(s[k]==item[k] for k in ("pre_fallback_correct","fallback_occurred")), (fid,kind,method,s)
                    pair.append((s["pre_fallback_correct"], s["fallback_occurred"], text))
                pairs.append((fact, *pair))
            common = [p for p in pairs if p[1][0] and p[2][0]]
            cells = []
            for subset in (pairs, common):
                for col in (1,2):
                    eligible = [p[col][1] for p in subset if p[col][0]]
                    cells.append(f"{sum(eligible)}/{len(eligible)}" if eligible else "—")
            print(method,kind,cells,Counter((a[1],b[1]) for _,a,b in common))
            page.append(f'<tr><td>{method}</td><td>{kind}</td>' + ''.join(f'<td>{v}</td>' for v in cells) + '</tr>')
            details.append(f'<details><summary>{method} · {kind} · {len(common)} trường hợp cùng đúng ban đầu</summary>')
            for f,a,b in sorted(pairs,key=lambda p: (not(p[1][0] and p[2][0]),p[1][1]==p[2][1])):
                details.append(f'<h3>{escape(f["fact_id"])} · {escape(f["prompt"])}</h3><section>')
                for label,(ok,fb,text) in zip(("Pilot","Hiện tại"),(a,b)):
                    verdict = "Sai ban đầu" if not ok else "Fallback" if fb else "Không fallback"
                    details.append(f'<div><b>{label} · {verdict}</b><pre>{highlight(text,f,kind)}</pre></div>')
                details.append('</section>')
            details.append('</details>')
    page.append('''</table><p>Chấm lại bằng src/eval/metrics.py với tokenizer Qwen từ văn bản.
Màu <mark class="old">cũ</mark> và <mark class="new">mới</mark> chỉ đánh dấu cụm từ. Các cặp cùng đủ điều kiện nhưng khác kết quả xếp trước.</p>''')
    Path("pilot_comparison.html").write_text(''.join(page+details)+'</html>')


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
