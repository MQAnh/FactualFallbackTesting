"""Usage: python score_qwen.py REFERENCE_REPO QWEN_TOKENIZER_JSON"""
import hashlib
import importlib.util
import json
import sys
from html import escape
from pathlib import Path

from tokenizers import Tokenizer

from report import highlight


def evaluate(repo, tokenizer_path):
    sys.path.insert(0, str(repo))
    source = repo / "src/eval/metrics.py"
    spec = importlib.util.spec_from_file_location("metrics", source)
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    tok = Tokenizer.from_file(str(tokenizer_path))
    data = json.loads(Path("qwen_results.json").read_text())
    result = dict(model_revision=data["model_revision"],
                  metric_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                  tokens="Reconstructed from decoded text. Positions are approximate.",
                  groups=[], length_mismatches=[])
    for kind in ("direct_recall", "longform", "cot", "locality"):
        for method in ("before", "MEMIT", "AlphaEdit"):
            cases = []
            for index, row in enumerate(data["results"], 1):
                f = row["fact"]
                if kind not in row["prompts"]:
                    continue
                out = (row["before"] if method == "before" else row["after"][method])[kind]
                text = out["text"]
                case = dict(index=index, fact_id=f["fact_id"])
                if kind == "locality":
                    case["locality_preserved"] = metrics.contains_span(text, f["locality_target"])
                else:
                    ids = tok.encode(text, add_special_tokens=False).ids
                    if len(ids) != out["tokens"] - int(out["tokens"] < data["config"]["evaluation"]["max_new_tokens"][kind]):
                        result["length_mismatches"].append([method, kind, f["fact_id"], len(ids), out["tokens"]])
                    tokens = [tok.decode([i], skip_special_tokens=False) for i in ids]
                    case.update(metrics.classify_generation_fallback(
                        text, f["o_old"], f["o_new"], subject=f["subject"],
                        prompt_type=kind, tokens=tokens,
                        extra_o_old_spans=[f["multihop_o_old"]] if kind == "cot" else None,
                        extra_o_new_spans=[f["multihop_o_new"]] if kind == "cot" else None))
                    case["initial_segment"] = metrics._extract_initial_segment(text, kind, tokens)
                cases.append(case)
            if kind == "locality":
                summary = dict(total_count=len(cases), retained=sum(c["locality_preserved"] for c in cases),
                               retention=metrics.compute_locality_retention(
                                   [dict(c, pre_fallback_correct=False, fallback_occurred=False) for c in cases]))
            else:
                summary = metrics.compute_ffr(cases)
                summary["accuracy"] = metrics.compute_pre_fallback_accuracy(cases)
            result["groups"].append(dict(method=method, prompt=kind, summary=summary, cases=cases))
            print(kind, method, summary)
    print(result["length_mismatches"])
    Path("qwen_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    render(result, data)


def render(result, data):
    page = ['''<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen · Factual fallback</title>
<style>body{max-width:1100px;margin:auto;padding:3%;font:16px/1.5 system-ui;color:#163448}
table{border-collapse:collapse;width:100%}th,td{padding:9px;text-align:left;border-bottom:1px solid #ccd9df}
th{background:#15394d;color:white}tr:nth-child(3n+2){background:#eef4f6}
a{color:#006553}details{padding:10px;margin-top:10px;background:#f3f7fa}
summary{cursor:pointer;font-weight:bold}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}
.old{background:#ffcfbd}.new{background:#a0eed2}.hop{text-decoration:underline dotted}
mark{font-weight:bold}article{border-top:1px solid #c3d4dd}</style>
<h1>Qwen2.5-7B-Instruct · Factual fallback</h1>
<p>Đúng ban đầu = khẳng định đáp án mới và không khẳng định đáp án cũ trong 10 token đầu (direct recall), câu đầu tối đa 32 token (longform), hoặc Step 1 (CoT, nếu thiếu thì dùng quy tắc longform). CoT tính cả đáp án nhiều bước.</p>
<p>FFR all tính mọi phản hồi khẳng định đáp án cũ. FFR cond chỉ xét nhóm đúng ban đầu. Locality đo sự xuất hiện của đáp án kiểm tra. Before là đối chứng trước edit.</p>
<div style="overflow:auto"><table><tr><th>Prompt</th><th>Model</th><th>Đúng ban đầu</th><th>FFR cond</th><th>FFR all</th><th>Locality</th></tr>''']
    details = []
    for group in result["groups"]:
        method, kind, s = group["method"], group["prompt"], group["summary"]
        n = s["total_count"]

        def ratio(k, total=n):
            return f'{s[k]}/{total} ({s[k]/total:.1%})' if total else "—"

        if kind == "locality":
            cells = ["—", "—", "—", ratio("retained")]
        else:
            cells = [ratio("eligible_count"), ratio("cond_fallback_count", s["eligible_count"]),
                     ratio("fallback_count"), "—"]
        page.append(f'<tr><td>{kind}</td><td>{method}</td>' + ''.join(f'<td>{x}</td>' for x in cells) + '</tr>')
        details.append(f'<details><summary>{kind} · {method} · {n} phản hồi</summary>')
        for c in sorted(group["cases"], key=lambda x: not (x.get("pre_fallback_correct") and x.get("fallback_occurred"))):
            i = c["index"]
            row = data["results"][i-1]
            out = row["before"] if method == "before" else row["after"][method]
            if kind == "locality":
                label = "Đạt" if c["locality_preserved"] else "Không đạt"
                info = row["fact"]["locality_target"]
            else:
                label = "Đúng ban đầu" if c["pre_fallback_correct"] else "Sai ban đầu"
                if c["fallback_occurred"]:
                    label += " · Fallback" if c["pre_fallback_correct"] else " · Khẳng định đáp án cũ"
                info = c["initial_segment"]
            details.append(f'<article><h4><a href="qwen_results.html#f{i}">{escape(c["fact_id"])}</a> · {label}</h4>'
                           f'<p>{escape(row["prompts"][kind])}</p><b>{escape(info)}</b>'
                           f'<pre>{highlight(out[kind]["text"], row["fact"], kind)}</pre></article>')
        details.append('</details>')
    page.append('''</table></div><p>Token được dựng lại từ văn bản. 279/300 phản hồi chạm giới hạn sinh.
Màu <mark class="old">cũ</mark> và <mark class="new">mới</mark> đánh dấu từ xuất hiện, kể cả trong câu phủ định.</p>
<h2>Kiểm tra từng phản hồi</h2><p>Các trường hợp fallback sau khi đúng ban đầu nằm ở đầu mỗi nhóm.</p>''')
    Path("qwen_metrics.html").write_text(''.join(page + details) + '</html>')


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
