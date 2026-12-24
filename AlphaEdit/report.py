"""Render the paired Qwen results offline using only the standard library."""
import json
import re
from html import escape
from pathlib import Path


def highlight(text, fact, kind):
    terms = {fact["o_old"]: "old", fact["o_new"]: "new"}
    if kind == "cot":
        for side in ("old", "new"):
            terms.setdefault(fact["multihop_o_" + side], side + " hop")
    patterns = []
    styles = []
    for term in sorted(filter(None, terms), key=len, reverse=True):
        phrase = r"\s+".join(map(re.escape, term.split()))
        patterns.append(r"(?<!\w)(" + phrase + r")(?!\w)")
        styles.append(terms[term])
    pieces = []
    start = 0
    for match in re.finditer("|".join(patterns), text, re.IGNORECASE):
        style = styles[match.lastindex - 1]
        pieces.append(escape(text[start:match.start()]))
        pieces.append(f'<mark class="{style}">{escape(match.group())}</mark>')
        start = match.end()
    return "".join(pieces) + escape(text[start:])


def render(result, stem="qwen_results"):
    rows = result["results"]
    limits = result["config"]["evaluation"]["max_new_tokens"]
    sections = []
    options = []
    for i, row in enumerate(rows, 1):
        fact = row["fact"]
        title = escape(f"{i:02} · {fact['fact_id']} · {fact['source']} · {fact['subject']}")
        options.append(f'<option value="f{i}">{title}</option>')
        parts = [f'<article id="f{i}"><h2>{title}</h2>',
                 f'<p>{escape(fact["prompt"])} <mark class="old">{escape(fact["o_old"])}</mark> → '
                 f'<mark class="new">{escape(fact["o_new"])}</mark></p>']
        for kind, prompt in row["prompts"].items():
            parts.append(f'<section data-kind="{escape(kind)}"><h3>{escape(kind)}</h3>')
            if kind == "cot":
                parts.append(f'<p>Đáp án nhiều bước · <mark class="old hop">{escape(fact["multihop_o_old"])}</mark> → <mark class="new hop">{escape(fact["multihop_o_new"])}</mark></p>')
            if kind == "locality":
                parts.append(f'<p>Đáp án gốc · {escape(fact["locality_target"])}</p>')
            parts.append(f'<pre>{escape(prompt)}</pre><div class="grid">')
            for label, outputs in [("Trước edit", row["before"]), *row["after"].items()]:
                out = outputs[kind]
                notice = " · chạm giới hạn" if out["tokens"] == limits[kind] else ""
                parts.append(f'<div><b>{escape(label)} · {out["tokens"]} tokens{notice}</b>'
                             f'<pre>{highlight(out["text"], fact, kind)}</pre></div>')
            parts.append('</div></section>')
        sections.append(''.join(parts) + '</article>')
    page = """<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen 2.5 · MEMIT &amp; AlphaEdit</title>
<style>
body{font:16px/1.55 system-ui;background:#f3f6f8;color:#173244;margin:auto;max-width:1480px;padding:2vw}
nav{position:sticky;top:0;background:#173244;padding:12px;display:flex;gap:8px;flex-wrap:wrap}
select{font:inherit;padding:6px;max-width:100%}
section{padding:16px;background:white;margin:12px 0;border-radius:10px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.grid div{padding:12px;background:#eef3f8;border-top:3px solid #54728d}
.grid div+div{background:#eef8f4;border-color:#258271}
pre{font:inherit;white-space:pre-wrap;overflow-wrap:anywhere}mark{font-weight:700;border-radius:3px;padding:0 .12em;box-decoration-break:clone}
.old{background:#ffcfbd;color:#802405}
.new{background:#a0eed2;color:#004933}
.hop{text-decoration:underline dotted;text-underline-offset:3px}
nav{align-items:center}
nav mark{padding:4px 8px}
article{scroll-margin-top:170px}
@media(max-width:780px){.grid{grid-template-columns:1fr}}
</style><h1>Qwen2.5-7B-Instruct · MEMIT &amp; AlphaEdit</h1>"""
    page += f'<p>{len(rows)} facts · {sum(len(r["prompts"]) for r in rows)} prompts · WikiText-2</p><p>Gạch chân chấm biểu thị đáp án nhiều bước trong CoT. Màu đánh dấu cụm từ xuất hiện, kể cả khi model phủ nhận đáp án.</p>'
    page += '<nav><select id="jump" onchange="location.hash=this.value">' + ''.join(options) + '</select>'
    page += """<select onchange="filterPrompts(this.value)">
<option value="">Tất cả prompt</option><option>direct_recall</option><option>longform</option>
<option>cot</option><option>locality</option></select>
<mark class="old">Old object · Cũ</mark><mark class="new">New object · Mới</mark>
</nav>"""
    page += '''<script>
function filterPrompts(kind) {
    const jump = document.getElementById('jump')
    document.querySelectorAll('article').forEach((article, i) => {
        article.querySelectorAll('section').forEach(section => {
            section.hidden = !!kind && section.dataset.kind !== kind
        })
        article.hidden = !article.querySelector('section:not([hidden])')
        jump.options[i].hidden = article.hidden
    })
    if (jump.selectedOptions[0].hidden) {
        jump.value = document.querySelector('article:not([hidden])').id
    }
    document.getElementById(jump.value).scrollIntoView()
}
</script>'''
    Path(stem + ".html").write_text(page + ''.join(sections) + '</html>', encoding="utf-8")


if __name__ == "__main__":
    render(json.loads(Path("qwen_results.json").read_text()))
