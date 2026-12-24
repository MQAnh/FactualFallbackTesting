import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(name):
    return json.loads((ROOT / name).read_text())

def inputs():
    cfg = read("qwen_run.json")
    templates = read(cfg["templates"])
    facts = [json.loads(s) for s in (ROOT / cfg["facts"]).read_text().splitlines()]
    assert len(facts) == len({f["fact_id"] for f in facts}) == 30
    assert cfg["independent_edits"] and not cfg["evaluation"]["apply_chat_template"]
    assert not cfg["evaluation"]["do_sample"]
    assert set(templates) == set(cfg["evaluation"]["max_new_tokens"])
    for f in facts:
        assert f[cfg["edit_prompt_field"]].count(f["subject"]) == 1
        assert f["locality_prompt"] and f["o_new"]
        if f["source"] == cfg["cot_source"]:
            assert f["num_hops"] and f["multihop_question"]
    return cfg, templates, facts

def statistics(model, tok, hp, spec, commit, key):
    import torch
    from datasets import load_dataset
    from util.nethook import TraceDict
    path = Path('/cache') / ('qwen-moments-v1-' + key + '.pt')
    if path.exists():
        print("Loading saved projector", path)
        return torch.load(path, map_location='cpu', weights_only=True)
    data = load_dataset(spec['dataset'], spec['subset'], split=spec['split'])
    texts = data[:hp.mom2_n_samples]['text']
    rows = tok([s for s in texts if s], truncation=True, max_length=spec['max_tokens'])['input_ids']
    rows = sorted(filter(bool,rows), key=len, reverse=True)
    names = [hp.rewrite_module_tmp.format(i) for i in hp.layers]
    dim = model.get_submodule(names[0]).in_features
    moment = torch.zeros(len(names),dim,dim,device='cuda',dtype=torch.float32)
    count = 0
    start = 0
    print('Collecting WikiText-2 statistics',len(rows),'nonempty rows',dim,'features')
    with torch.no_grad():
        while start < len(rows):
            batch = rows[start:start+min(256, 8192//len(rows[start]))]
            ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in batch],batch_first=True,padding_value=tok.pad_token_id).cuda()
            mask = torch.arange(ids.shape[1],device='cuda')[None,:] < torch.tensor(list(map(len,batch)),device='cuda')[:,None]
            with TraceDict(model,names,retain_input=True,retain_output=False,stop=True) as traces:
                model.model(input_ids=ids,attention_mask=mask.long(),use_cache=False)
            for i,n in enumerate(names):
                x = traces[n].input
                if isinstance(x,tuple):
                    x = x[0]
                x = x[mask].float()
                moment[i].addmm_(x.T,x)
            count += sum(map(len,batch))
            start += len(batch)
            if start % 1000 < len(batch):
                print('rows',start,'tokens',count)
        moment.div_(count)
        covariance = moment.cpu()
        ranks = []
        for i,layer in enumerate(hp.layers):
            # Symmetric second moments have singular values equal to absolute eigenvalues.
            vals, vec = torch.linalg.eigh(moment[i])
            small = vec[:, vals.abs() < hp.nullspace_threshold]
            ranks.append(small.shape[1])
            assert 0 < ranks[-1] < dim and torch.isfinite(vals).all()
            moment[i].copy_(small @ small.T)
            print('Projector layer',layer,'rank',ranks[-1])
            del vec, small
    meta = dict(rows=len(texts),nonempty=len(rows),tokens=count,ranks=ranks)
    tmp = path.with_suffix('.tmp')
    torch.save((covariance,moment,meta),tmp)
    tmp.replace(path)
    commit()
    return covariance,moment,meta


def prompts_for(fact, templates):
    return {k: t.format(**fact) for k, t in templates.items()
            if k != "cot" or fact["source"] == "mquake"}


def run(commit, limit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    os.chdir(ROOT)
    from AlphaEdit import AlphaEdit_main as ae
    from memit import memit_main as mem
    cfg, templates, facts = inputs()
    facts = facts[:limit]
    hp = ae.AlphaEditHyperParams.from_json(ROOT / cfg['hparams']['AlphaEdit'])
    mh = mem.MEMITHyperParams.from_json(ROOT / cfg['hparams']['MEMIT'])
    assert all(getattr(hp,k) == v for k,v in vars(mh).items())
    assert hp.mom2_dataset == cfg['projector']['subset']
    print('GPU',torch.cuda.get_device_name())
    tok = AutoTokenizer.from_pretrained(hp.model_name,padding_side='right',local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(hp.model_name,torch_dtype=getattr(torch,cfg['dtype']),
              device_map={'':'cuda:0'},local_files_only=True).eval().requires_grad_(False)
    rev = model.config._commit_hash
    def digest(obj):
        return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()[:20]
    key = digest([rev,vars(hp),cfg['projector'],cfg['dtype']])
    assert model.config.num_hidden_layers == hp.v_loss_layer + 1
    covariance, P, meta = statistics(model,tok,hp,cfg['projector'],commit,key)
    P = P.cuda()
    for i, layer in enumerate(hp.layers):
        name = hp.rewrite_module_tmp.format(layer)
        mem.COV_CACHE[(model.config._name_or_path.replace("/", "_"), name)] = covariance[i]

    set_seed(42)
    contexts = ae.get_context_templates(model,tok)
    mem.CONTEXT_TEMPLATES_CACHE = contexts
    checkpoint = Path('/cache') / ('facts-' + digest(["both-v1",key,cfg,templates,inputs()[2],contexts]) + '.json')
    results = json.loads(checkpoint.read_text()) if checkpoint.exists() else []
    weights = [model.get_submodule(hp.rewrite_module_tmp.format(i)).weight for i in hp.layers]
    originals = [w.detach().clone() for w in weights]
    cache_c = torch.zeros_like(P)
    @torch.no_grad()
    def generate(prompts):
        outputs = {}
        for kind,prompt in prompts.items():
            batch = tok(prompt,return_tensors='pt').to('cuda')
            limit = cfg['evaluation']['max_new_tokens'][kind]
            tokens = model.generate(**batch,max_new_tokens=limit,do_sample=False,num_beams=1,
                        temperature=None,top_p=None,top_k=None,pad_token_id=tok.pad_token_id)[0,batch.input_ids.shape[1]:]
            outputs[kind] = dict(text=tok.decode(tokens,skip_special_tokens=True),tokens=len(tokens))
        return outputs
    results = results[:limit]
    for fact in facts[len(results):]:
        prompts = prompts_for(fact, templates)
        print('Starting', len(results)+1, fact['fact_id'])
        before = generate(prompts)
        subject = fact['subject']
        request = dict(subject=subject,prompt=fact[cfg['edit_prompt_field']].replace(subject,'{}',1),
                       target_new={'str':fact['o_new']},case_id=fact['fact_id'])
        after = {}
        for method in ("MEMIT", "AlphaEdit"):
            print(method, fact["fact_id"], flush=True)
            try:
                if method == "MEMIT":
                    mem.apply_memit_to_model(model,tok,[request],mh)
                else:
                    ae.apply_AlphaEdit_to_model(model,tok,[request],hp,cache_c=cache_c,P=P)
                assert all(torch.isfinite(w).all() for w in weights)
                assert any(not torch.equal(w,o) for w,o in zip(weights,originals))
                after[method] = generate(prompts)
            finally:
                with torch.no_grad():
                    for w,o in zip(weights,originals):
                        w.copy_(o)
                    cache_c.zero_()
                assert all(torch.equal(w,o) for w,o in zip(weights,originals))
        results.append(dict(fact=fact,prompts=prompts,before=before,after=after))
        tmp = checkpoint.with_suffix('.tmp')
        tmp.write_text(json.dumps(results,ensure_ascii=False))
        tmp.replace(checkpoint)
        commit()
        print('Completed',len(results),fact['fact_id'],repr(before['direct_recall']['text']),[v['direct_recall']['text'] for v in after.values()])
    return dict(config=cfg,hparams={'MEMIT':vars(mh),'AlphaEdit':vars(hp)},model_revision=rev,projector_stats=meta,contexts=contexts,seed=42,results=results)
