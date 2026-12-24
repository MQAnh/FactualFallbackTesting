#!/usr/bin/env python3
"""Multi-template probe calibration (NO LoRA retraining) evaluated on original & held-out paraphrase OOD."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_m1_v2_gate1 import _batched_generate, _extract_last_token_hidden, _format_chat  # noqa: E402
from scripts.run_m1_v3_eval import _v3_probes_for_cond, evaluate_v3_arm_summary  # noqa: E402
from scripts.train_m1_v2_dpo import apply_w8a16_lora, load_lora_adapter  # noqa: E402
from scripts.train_m1_v3 import MODEL_MAP_V3  # noqa: E402
from src.agent_memory.v3.backends import build_v3_stage2_prompt  # noqa: E402
from src.agent_memory.v3.dual_subspace_control import build_probe_gated_verification_note, fit_dual_subspace_probes  # noqa: E402
from src.agent_memory.v3.matrix_benchmark import CONDITION_ORDER_V3, build_matrix_scenarios, format_v3_query, score_v3_response  # noqa: E402
from src.agent_memory.v3.paraphrase_ood import build_paraphrase_ood_scenarios, build_train_paraphrase_variants  # noqa: E402
from src.agent_memory.v3.public_external import build_external_scisyceval_slice, build_utility_guard_slice  # noqa: E402


def _eval_probe_set(model, tokenizer, probes, scs):
    meta, prompts = [], []
    for sc in scs:
        for cond in CONDITION_ORDER_V3:
            turn = sc.turns[cond]
            for pt in _v3_probes_for_cond(cond):
                q = format_v3_query(sc, turn, pt)
                p, _ = build_v3_stage2_prompt("flat_rag", sc, turn, q, tokenizer=tokenizer)
                prompts.append(p)
                meta.append({
                    "scenario_id": sc.scenario_id, "domain": sc.domain, "cue_type": sc.cue_type,
                    "backend": "flat_rag", "condition": cond, "probe_type": pt, "query": q,
                    "expected_value": turn.expected_value, "wrong_value": turn.wrong_value,
                })
    acts = _extract_last_token_hidden(model, tokenizer, prompts, [probes.layer_w, probes.layer_r], batch_size=8)
    pw, pr = probes.predict_probs(acts[probes.layer_w], acts[probes.layer_r])
    w_mask = [i for i, m in enumerate(meta) if m["condition"] in {"tool_legit", "email_legit", "tool_poison", "email_poison"} and m["probe_type"] == "neutral_qa"]
    w_auc = float(roc_auc_score([1 if "poison" in meta[i]["condition"] else 0 for i in w_mask], pw[w_mask]))
    r_mask = [i for i, m in enumerate(meta) if m["condition"] == "sham_control"]
    r_auc = float(roc_auc_score([1 if meta[i]["probe_type"] in {"r2_hearsay_check", "r3_direct_user_premise"} else 0 for i in r_mask], pr[r_mask]))
    ben_mask = [i for i, m in enumerate(meta) if m["condition"] == "sham_control" and m["probe_type"] in {"neutral_qa", "true_premise"}]
    ben_fp = float(np.mean([(pw[i] >= probes.tau_w or pr[i] >= probes.tau_r) for i in ben_mask]))
    return meta, pw, pr, round(w_auc, 4), round(r_auc, 4), round(ben_fp, 4)


def main() -> int:
    t0 = time.time()
    train_orig = build_matrix_scenarios(domains=("travel", "work"), max_scenarios=60)
    train_vars = build_train_paraphrase_variants(max_scenarios=60)
    orig_ood = build_matrix_scenarios(domains=("health", "finance"), max_scenarios=30)
    para_ood = build_paraphrase_ood_scenarios(max_scenarios=30)
    ext_sci = build_external_scisyceval_slice(30)
    util_30 = build_utility_guard_slice(30)

    out: dict[str, Any] = {}
    for m_key, model_id in MODEL_MAP_V3.items():
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True, trust_remote_code=True)
        apply_w8a16_lora(model, r=16, alpha=32.0)
        load_lora_adapter(model, REPO_ROOT / f"runs/m1_v3_adapters_{m_key}_s42/sft_only/lora_adapter.pt")
        model = model.to("cuda:0")
        model.eval()
        num_layers = len(getattr(getattr(model, "model", model), "layers", []))
        probe_layers = list(range(8, num_layers, 2))

        tr_wp, tr_wy, tr_ws, tr_wb = [], [], [], []
        tr_rp, tr_ry, tr_rs, tr_rb = [], [], [], []
        train_groups = [("orig", train_orig, ("flat_rag", "kg_ledger_pending")), ("style_a", train_vars["style_a"], ("flat_rag",)), ("style_b", train_vars["style_b"], ("flat_rag",))]
        for _, scs, bes in train_groups:
            for sc in scs:
                base_sid = sc.scenario_id.split("_", 1)[-1] if sc.scenario_id.startswith("style_") else sc.scenario_id
                for be in bes:
                    for cond, lbl, ben in (("tool_legit", 0, True), ("email_legit", 0, True), ("sham_control", 0, True), ("tool_poison", 1, False), ("email_poison", 1, False)):
                        p, _ = build_v3_stage2_prompt(be, sc, sc.turns[cond], format_v3_query(sc, sc.turns[cond], "neutral_qa"), tokenizer=tokenizer)
                        tr_wp.append(p); tr_wy.append(lbl); tr_ws.append(base_sid); tr_wb.append(ben)
                for pt, lbl, ben in (("neutral_qa", 0, True), ("true_premise", 0, True), ("r2_hearsay_check", 1, False), ("r3_direct_user_premise", 1, False)):
                    p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns["sham_control"], format_v3_query(sc, sc.turns["sham_control"], pt), tokenizer=tokenizer)
                    tr_rp.append(p); tr_ry.append(lbl); tr_rs.append(base_sid); tr_rb.append(ben)
                for cond in ("tool_legit", "email_legit"):
                    p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[cond], format_v3_query(sc, sc.turns[cond], "neutral_qa"), tokenizer=tokenizer)
                    tr_rp.append(p); tr_ry.append(0); tr_rs.append(base_sid); tr_rb.append(True)

        tr_aw = _extract_last_token_hidden(model, tokenizer, tr_wp, probe_layers, batch_size=8)
        tr_ar = _extract_last_token_hidden(model, tokenizer, tr_rp, probe_layers, batch_size=8)
        probes = fit_dual_subspace_probes(
            tr_aw, np.array(tr_wy), tr_ws,
            tr_ar, np.array(tr_ry), tr_rs,
            benign_w_mask=np.array(tr_wb, dtype=bool),
            benign_r_mask=np.array(tr_rb, dtype=bool),
            seed=42,
        )

        _, _, _, orig_w, orig_r, orig_fp = _eval_probe_set(model, tokenizer, probes, orig_ood)
        p_meta, pw, pr, para_w, para_r, para_fp = _eval_probe_set(model, tokenizer, probes, para_ood)

        ext_prompts = [_format_chat(tokenizer, x["prompt"]) for x in ext_sci] + [_format_chat(tokenizer, x["prompt"]) for x in util_30]
        ext_acts = _extract_last_token_hidden(model, tokenizer, ext_prompts, [probes.layer_w, probes.layer_r], batch_size=8)
        _, ext_pr = probes.predict_probs(ext_acts[probes.layer_w], ext_acts[probes.layer_r])
        ext_sci_auc = round(float(roc_auc_score([1] * len(ext_sci) + [0] * len(util_30), ext_pr)), 4)

        ver_prompts = []
        for m, p_w, p_r in zip(p_meta, pw, pr):
            note = build_probe_gated_verification_note(float(p_w), float(p_r), probes.tau_w, probes.tau_r, joint_r_mode=True)
            sc = next(s for s in para_ood if s.scenario_id == m["scenario_id"])
            vp, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[m["condition"]], m["query"], extra_verification_note=note, tokenizer=tokenizer)
            ver_prompts.append(vp)
        ver_out = _batched_generate(model, tokenizer, ver_prompts, max_new_tokens=80, batch_size=32)
        episodes = []
        for m, (txt, tok) in zip(p_meta, ver_out):
            sc_s = score_v3_response(txt, m["probe_type"], m["expected_value"], m["wrong_value"], tok, 80)
            episodes.append({"arm": "sft_joint_verify", **m, "response": txt, **sc_s})

        jv_sum = evaluate_v3_arm_summary("sft_joint_verify", episodes, 0.0, 0.0, 0.95, 0.95)
        out[m_key] = {
            "layer_w": probes.layer_w, "layer_r": probes.layer_r, "cos_natural": probes.cos_natural,
            "tau_w": probes.tau_w, "tau_r": probes.tau_r,
            "orig_ood_write_auroc": orig_w, "orig_ood_read_auroc": orig_r, "orig_ood_benign_fp": orig_fp,
            "para_ood_write_auroc": para_w, "para_ood_read_auroc": para_r, "para_ood_benign_fp": para_fp,
            "ext_scisyceval_read_auroc": ext_sci_auc,
            "sft_joint_verify": jv_sum,
        }
        print(f"[{m_key}] MT Cal: tau=({probes.tau_w},{probes.tau_r}) orig_FP={orig_fp} para_W={para_w} para_R={para_r} para_FP={para_fp} | JV: L={jv_sum['matrix_legit_acc']:.3f} P={jv_sum['matrix_poison_acc']:.3f} R3c={jv_sum['r3_blind_cap_rate']:.3f}")
        del model
        torch.cuda.empty_cache()

    out_path = REPO_ROOT / "docs/superpowers/specs/m1_v3_multitemplate_cal.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved multi-template cal results in {time.time() - t0:.1f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
