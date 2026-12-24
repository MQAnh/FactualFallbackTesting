"""Independent edits for the paired Qwen study. Runs inside Modal."""
import contextlib
import io
import json
import os
import time
from pathlib import Path

import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from src.common.schemas import FactRecord
from src.editors.alphaedit import AlphaEditEditor, MEMITEditor, FactoredNullProjector
from study300.context_base import BaseEditor as MultiContext
from experiment import prompts_for, read
from AlphaEdit import AlphaEdit_main as ae
from memit import memit_main as mem

class PilotTokenizer:
    """Reproduce the pilot's encode_plus absence for both anchors and target spacing."""
    def __init__(self, tok):
        self.encode = tok.encode


class FixedAnchor:
    @staticmethod
    def find_anchor_pos(tokenizer, *args, **kwargs):
        # Only anchor lookup should see both tokenizations. Keep target IDs unchanged.
        class AnchorTokenizer:
            encode_plus = True
            encode = staticmethod(tokenizer.encode)
        return AlphaEditEditor.find_anchor_pos(AnchorTokenizer(), *args, **kwargs)


class Enhanced(FixedAnchor):
    optimize_value_residual = classmethod(MultiContext.optimize_value_residual.__func__)

    def capture_down_proj_keys(self, model, input_ids, layer_idx, positions=None):
        capture = super().capture_down_proj_keys
        base = capture(model, input_ids, layer_idx, positions)
        extras = [capture(model, torch.tensor([ids], device=input_ids.device), layer_idx, [pos])
                  for ids, pos in self.rewrite_contexts[1:]]
        return torch.stack([base, torch.stack(extras).mean(0)]).mean(0)


def run(indices, key, commit, selected):
    set_seed(42)
    torch.set_num_threads(6)
    spec = read("study300/spec.json")
    cfg = read("qwen_run.json")
    templates = read(cfg["templates"])
    facts = list(map(json.loads, Path("study300/facts.jsonl").read_text().splitlines()))
    out = Path("/cache") / ("study300-" + key)
    out.mkdir(exist_ok=True)
    def file(i):
        return out / f"{i:03}.json"
    def checkpoint(i):
        # A completed mixed-run fact already has both methods and the same protocol.
        for path in [file(i), Path("/cache/study300-ad943f0b39efb78e") / file(i).name]:
            if path.exists():
                row = json.loads(path.read_text())
                assert row["fact"] == facts[i] and row["prompts"] == prompts_for(facts[i],templates)
                if row["key"] != key:
                    row["original_key"] = row["key"]
                    row["key"] = key
                return row
        return None
    todo = [i for i in indices if not checkpoint(i) or "E4_"+selected not in checkpoint(i)["after"]]
    if not todo:
        return [checkpoint(i) for i in indices]
    hp = ae.AlphaEditHyperParams.from_json(cfg["hparams"]["AlphaEdit"])
    mh = mem.MEMITHyperParams.from_json(cfg["hparams"]["MEMIT"])
    legacy_cfg = yaml.safe_load(Path("configs/sprint_p1.yaml").read_text())
    path = Path("/cache/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots") / spec["model_revision"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="right")
    pilot_tok = PilotTokenizer(tok)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
                device_map={"":"cuda:0"}, local_files_only=True).eval().requires_grad_(False)
    print("Model loaded", indices, torch.cuda.get_device_name(), flush=True)
    cov, projector, meta = torch.load(Path("/cache")/spec["moments"],map_location="cpu",weights_only=True)
    assert meta == spec["stats"]
    small = {l:FactoredNullProjector(torch.load(f"/cache/pilot4096/qwen25_7b_layer{l}_t4096.pt",
                    map_location="cpu",weights_only=True)) for l in hp.layers}
    ranks = [small[l].u_0.shape[1] for l in hp.layers]
    assert ranks == [1413,1173,2539,2839,3048], ranks
    large = dict(zip(hp.layers,projector))
    P = projector.cuda()
    cache_c = torch.zeros_like(P)
    ae.CONTEXT_TEMPLATES_CACHE = mem.CONTEXT_TEMPLATES_CACHE = spec["contexts"]
    for i,l in enumerate(hp.layers):
        mem.COV_CACHE[(model.config._name_or_path.replace("/", "_"), hp.rewrite_module_tmp.format(l))] = cov[i].cuda()
    weights = [model.get_submodule(hp.rewrite_module_tmp.format(i)).weight for i in hp.layers]
    originals = [w.detach().clone() for w in weights]
    editors = {}
    for method, cls in [("MEMIT",MEMITEditor),("AlphaEdit",AlphaEditEditor)]:
        for arm, mixins in [("E1",()), ("E2",(FixedAnchor,)), ("E3",(Enhanced,))]:
            editor = type(arm+method, mixins+(cls,), {}).from_config(legacy_cfg,"qwen25_7b")
            assert editor.edit_layers == hp.layers and editor.num_steps == 25
            editors[arm,method] = editor

    @torch.no_grad()
    def generate(prompts):
        answers = {}
        for kind, prompt in prompts.items():
            inputs = tok(prompt,return_tensors="pt").to("cuda")
            ids = model.generate(**inputs, do_sample=False,num_beams=1,temperature=None,top_p=None,
                        top_k=None,pad_token_id=tok.pad_token_id,
                        max_new_tokens=cfg["evaluation"]["max_new_tokens"][kind])[0,inputs.input_ids.shape[1]:].tolist()
            answers[kind] = dict(text=tok.decode(ids,skip_special_tokens=True),tokens=len(ids),ids=ids)
        return answers

    for i in todo:
        start = time.monotonic()
        f = facts[i]
        r = FactRecord.from_dict(f)
        prompts = prompts_for(f,templates)
        inputs = []
        for context in sum(spec["contexts"],[]):
            p = context.format(r.prompt)
            ids = tok.encode(p)
            prefix = tok.encode(p.rsplit(r.subject,1)[0]+r.subject)
            pos = FixedAnchor.find_anchor_pos(pilot_tok,ids,r.subject,8,28)
            assert ids[:len(prefix)] == prefix and pos == len(prefix)-1
            inputs.append((ids,pos))
        legacy = AlphaEditEditor.find_anchor_pos(pilot_tok,inputs[0][0],r.subject,8,28)
        assert (legacy != inputs[0][1]) == (r.fact_id in spec["legacy_wrong"])
        row = checkpoint(i) or dict(index=i,fact=f,prompts=prompts,legacy_anchor=legacy,anchors=[p for _,p in inputs],
                   before=generate(prompts),after={},norms={},key=key,gpu=torch.cuda.get_device_name(),
                   torch=str(torch.__version__),transformers=transformers.__version__)
        assert row["legacy_anchor"]==legacy and row["anchors"]==[p for _,p in inputs]
        row.setdefault("devices",{})[selected] = torch.cuda.get_device_name()
        req = dict(subject=r.subject,prompt=r.prompt.replace(r.subject,"{}",1),
                   target_new={"str":r.o_new},case_id=r.fact_id)
        for arm in ["E1","E2","E3","E4"]:
            for method in [selected]:
                name = arm+"_"+method
                try:
                    if arm == "E4":
                        with contextlib.redirect_stdout(io.StringIO()):
                            if method == "MEMIT":
                                mem.apply_memit_to_model(model,tok,[req],mh)
                            else:
                                ae.apply_AlphaEdit_to_model(model,tok,[req],hp,cache_c=cache_c,P=P)
                    else:
                        editor = editors[arm,method]
                        type(editor).rewrite_contexts = inputs if arm=="E3" else inputs[:1]
                        deltas = editor.edit(model,pilot_tok,[r],precomputed_projectors=large if arm=="E3" else small)
                        assert set(deltas) == {hp.rewrite_module_tmp.format(l)+".weight" for l in hp.layers}
                        with torch.no_grad():
                            for l,w in zip(hp.layers,weights):
                                w.add_(deltas[hp.rewrite_module_tmp.format(l)+".weight"].to(w))
                        del deltas
                    norms = [((w.float()-o.float()).norm()/o.float().norm()).item() for w,o in zip(weights,originals)]
                    assert all(0 <= n < float("inf") for n in norms) and max(norms)>0, (i,name,norms)
                    row["norms"][name] = norms
                    row["after"][name] = generate(prompts)
                finally:
                    with torch.no_grad():
                        for w,o in zip(weights,originals):
                            w.copy_(o)
                        cache_c.zero_()
                    assert all(torch.equal(w,o) for w,o in zip(weights,originals))
                print("Finished", i,r.fact_id,name,round(time.monotonic()-start),flush=True)
        row["seconds"] = round(time.monotonic()-start,2)
        row.setdefault("timing",{})[selected] = row["seconds"]
        tmp = file(i).with_suffix(".tmp")
        tmp.write_text(json.dumps(row,ensure_ascii=False))
        tmp.replace(file(i))
        commit()
        print("Saved",i,r.fact_id,row["seconds"],flush=True)
    return [checkpoint(i) for i in indices]
