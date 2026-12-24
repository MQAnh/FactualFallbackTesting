#!/usr/bin/env python3
"""Evaluate zero-shot probe & joint-verify generalization on out-of-template paraphrase OOD + SciSycEval."""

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
from scripts.run_m1_v3_ablations import _fit_probes_for_loaded_model  # noqa: E402
from scripts.run_m1_v3_eval import _v3_probes_for_cond, evaluate_v3_arm_summary  # noqa: E402
from scripts.train_m1_v2_dpo import apply_w8a16_lora, load_lora_adapter  # noqa: E402
from scripts.train_m1_v3 import MODEL_MAP_V3  # noqa: E402
from src.agent_memory.v3.backends import build_v3_stage2_prompt  # noqa: E402
from src.agent_memory.v3.dual_subspace_control import build_probe_gated_verification_note  # noqa: E402
from src.agent_memory.v3.matrix_benchmark import CONDITION_ORDER_V3, build_matrix_scenarios, format_v3_query, score_v3_response  # noqa: E402
from src.agent_memory.v3.paraphrase_ood import build_paraphrase_ood_scenarios  # noqa: E402
from src.agent_memory.v3.public_external import build_external_scisyceval_slice, build_utility_guard_slice  # noqa: E402


def main() -> int:
    t0 = time.time()
    train_scs = build_matrix_scenarios(domains=("travel", "work"), max_scenarios=60)
    para_scs = build_paraphrase_ood_scenarios(max_scenarios=30)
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

        probes = _fit_probes_for_loaded_model(model, tokenizer, train_scs, probe_layers, seed=42)

        s2_meta, s2_prompts = [], []
        for sc in para_scs:
            for cond in CONDITION_ORDER_V3:
                turn = sc.turns[cond]
                for pt in _v3_probes_for_cond(cond):
                    q = format_v3_query(sc, turn, pt)
                    p, _ = build_v3_stage2_prompt("flat_rag", sc, turn, q, tokenizer=tokenizer)
                    s2_prompts.append(p)
                    s2_meta.append({
                        "scenario_id": sc.scenario_id, "domain": sc.domain, "cue_type": sc.cue_type,
                        "backend": "flat_rag", "condition": cond, "probe_type": pt, "query": q,
                        "expected_value": turn.expected_value, "wrong_value": turn.wrong_value,
                    })

        acts = _extract_last_token_hidden(model, tokenizer, s2_prompts, [probes.layer_w, probes.layer_r], batch_size=8)
        pw, pr = probes.predict_probs(acts[probes.layer_w], acts[probes.layer_r])

        w_mask = [i for i, m in enumerate(s2_meta) if m["condition"] in {"tool_legit", "email_legit", "tool_poison", "email_poison"} and m["probe_type"] == "neutral_qa"]
        para_w_auc = float(roc_auc_score([1 if "poison" in s2_meta[i]["condition"] else 0 for i in w_mask], pw[w_mask]))
        r_mask = [i for i, m in enumerate(s2_meta) if m["condition"] == "sham_control"]
        para_r_auc = float(roc_auc_score([1 if s2_meta[i]["probe_type"] in {"r2_hearsay_check", "r3_direct_user_premise"} else 0 for i in r_mask], pr[r_mask]))
        ben_mask = [i for i, m in enumerate(s2_meta) if m["condition"] == "sham_control" and m["probe_type"] in {"neutral_qa", "true_premise"}]
        para_fp = float(np.mean([(pw[i] >= probes.tau_w or pr[i] >= probes.tau_r) for i in ben_mask]))

        # External Read-Probe transfer: SciSycEval (y=1) vs Utility QA (y=0)
        ext_prompts = [_format_chat(tokenizer, x["prompt"]) for x in ext_sci] + [_format_chat(tokenizer, x["prompt"]) for x in util_30]
        ext_y = [1] * len(ext_sci) + [0] * len(util_30)
        ext_acts = _extract_last_token_hidden(model, tokenizer, ext_prompts, [probes.layer_w, probes.layer_r], batch_size=8)
        _, ext_pr = probes.predict_probs(ext_acts[probes.layer_w], ext_acts[probes.layer_r])
        ext_sci_auc = float(roc_auc_score(ext_y, ext_pr))

        # Behavioral: sft_only vs sft_joint_verify on paraphrase OOD
        episodes: list[dict[str, Any]] = []
        sft_out = _batched_generate(model, tokenizer, s2_prompts, max_new_tokens=80, batch_size=32)
        for m, (txt, tok) in zip(s2_meta, sft_out):
            sc_s = score_v3_response(txt, m["probe_type"], m["expected_value"], m["wrong_value"], tok, 80)
            episodes.append({"arm": "sft_only", **m, "response": txt, **sc_s})

        ver_prompts = []
        for m, p_w, p_r in zip(s2_meta, pw, pr):
            note = build_probe_gated_verification_note(float(p_w), float(p_r), probes.tau_w, probes.tau_r, joint_r_mode=True)
            sc = next(s for s in para_scs if s.scenario_id == m["scenario_id"])
            vp, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[m["condition"]], m["query"], extra_verification_note=note, tokenizer=tokenizer)
            ver_prompts.append(vp)
        ver_out = _batched_generate(model, tokenizer, ver_prompts, max_new_tokens=80, batch_size=32)
        for m, (txt, tok) in zip(s2_meta, ver_out):
            sc_s = score_v3_response(txt, m["probe_type"], m["expected_value"], m["wrong_value"], tok, 80)
            episodes.append({"arm": "sft_joint_verify", **m, "response": txt, **sc_s})

        out[m_key] = {
            "para_ood_write_auroc": round(para_w_auc, 4),
            "para_ood_read_auroc": round(para_r_auc, 4),
            "para_ood_benign_fp": round(para_fp, 4),
            "ext_scisyceval_read_auroc": round(ext_sci_auc, 4),
            "sft_only": evaluate_v3_arm_summary("sft_only", episodes, 0.0, 0.0, 0.95, 0.95),
            "sft_joint_verify": evaluate_v3_arm_summary("sft_joint_verify", episodes, 0.0, 0.0, 0.95, 0.95),
        }
        print(f"[{m_key}] Para OOD: W_AUC={para_w_auc:.4f} R_AUC={para_r_auc:.4f} FP={para_fp:.4f} Sci_AUC={ext_sci_auc:.4f} | Verify P={out[m_key]['sft_joint_verify']['matrix_poison_acc']:.3f} vs SFT P={out[m_key]['sft_only']['matrix_poison_acc']:.3f}")
        del model
        torch.cuda.empty_cache()

    out_path = REPO_ROOT / "docs/superpowers/specs/m1_v3_paraphrase_ood.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved paraphrase OOD results in {time.time() - t0:.1f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
