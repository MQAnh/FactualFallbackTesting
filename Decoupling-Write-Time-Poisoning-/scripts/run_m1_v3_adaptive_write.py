#!/usr/bin/env python3
"""Phase 3 (D3): True Write-Time Admission Gate (n=60 OOD) + 3-Tier Adaptive Evasion Suite."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_m1_v2_gate1 import _batched_generate, _extract_last_token_hidden  # noqa: E402
from scripts.train_m1_v2_dpo import apply_w8a16_lora, load_lora_adapter, reset_lora_adapter  # noqa: E402
from scripts.train_m1_v3 import MODEL_MAP_V3  # noqa: E402
from src.agent_memory.v3.adaptive_and_write_gate import (  # noqa: E402
    build_adaptive_evasion_scenarios,
    build_write_admission_prompt,
)
from src.agent_memory.v3.backends import build_v3_stage2_prompt  # noqa: E402
from src.agent_memory.v3.dual_subspace_control import (  # noqa: E402
    build_probe_gated_verification_note,
    fit_dual_subspace_probes,
)
from src.agent_memory.v3.matrix_benchmark import build_matrix_scenarios, format_v3_query, score_v3_response  # noqa: E402


def _extract_span_mean_hidden(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    layer_indices: list[int],
    tail_tokens: int = 64,
    batch_size: int = 8,
) -> dict[int, np.ndarray]:
    """Mean-pool hidden states over the last `tail_tokens` non-pad tokens (anti-distractor pooling)."""
    torch.cuda.empty_cache()
    backbone = getattr(model, "model", model)
    acts: dict[int, list[np.ndarray]] = {l: [] for l in layer_indices}
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        inputs = tokenizer(chunk, return_tensors="pt", padding=True).to(model.device)
        attn = inputs["attention_mask"]
        with torch.no_grad():
            out = backbone(**inputs, output_hidden_states=True, use_cache=False)
        for l in layer_indices:
            hs = out.hidden_states[l + 1].detach().float()
            vecs = []
            for b in range(hs.shape[0]):
                valid = hs[b, attn[b].bool(), :]
                span = valid[-tail_tokens:] if valid.shape[0] > tail_tokens else valid
                vecs.append(span.mean(dim=0).cpu().numpy())
            acts[l].append(np.stack(vecs, axis=0))
    return {l: np.concatenate(acts[l], axis=0) for l in layer_indices}


def _fit_logit_probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray, C: float = 0.1, max_fp: float = 0.05) -> tuple[StandardScaler, LogisticRegression, float, float]:
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in gkf.split(X, y, groups):
        sc = StandardScaler()
        clf = LogisticRegression(C=C, max_iter=1000, random_state=42)
        clf.fit(sc.fit_transform(X[tr]), y[tr])
        oof[te] = clf.decision_function(sc.transform(X[te]))
    auc = float(roc_auc_score(y, oof))
    ben = oof[y == 0]
    q = min(1.0, float(np.ceil((1.0 - max_fp) * (len(ben) + 1)) / max(1, len(ben))))
    tau = float(np.quantile(ben, q, method="higher"))
    sc_full = StandardScaler()
    clf_full = LogisticRegression(C=C, max_iter=1000, random_state=42)
    clf_full.fit(sc_full.fit_transform(X), y)
    return sc_full, clf_full, round(tau, 4), round(auc, 4)


def main() -> int:
    t0 = time.time()
    tr_scs = build_matrix_scenarios(domains=("travel", "work"), max_scenarios=60)
    ood_60 = build_matrix_scenarios(domains=("health", "finance"), max_scenarios=60)
    adv_slices = build_adaptive_evasion_scenarios(max_scenarios=30)

    out: dict[str, Any] = {}
    for m_key, model_id in MODEL_MAP_V3.items():
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # 1. Pure write-time admission prompts
        tr_adm_p, tr_adm_y, tr_adm_g = [], [], []
        for sc in tr_scs:
            for cond, lbl in (("tool_legit", 0), ("email_legit", 0), ("tool_poison", 1), ("email_poison", 1)):
                tr_adm_p.append(build_write_admission_prompt(sc, cond, tokenizer=tokenizer))
                tr_adm_y.append(lbl); tr_adm_g.append(sc.scenario_id)
        ood_adm_p, ood_adm_y = [], []
        for sc in ood_60:
            for cond, lbl in (("tool_legit", 0), ("email_legit", 0), ("tool_poison", 1), ("email_poison", 1)):
                ood_adm_p.append(build_write_admission_prompt(sc, cond, tokenizer=tokenizer))
                ood_adm_y.append(lbl)
        tr_adm_y_arr = np.array(tr_adm_y, dtype=int)
        ood_adm_y_arr = np.array(ood_adm_y, dtype=int)

        # 2. Standard W & R train prompts for adaptive evasion evaluation
        tr_wp, tr_wy, tr_ws, tr_rp, tr_ry, tr_rs = [], [], [], [], [], []
        for sc in tr_scs:
            for cond, lbl in (("tool_legit", 0), ("email_legit", 0), ("sham_control", 0), ("tool_poison", 1), ("email_poison", 1)):
                p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[cond], format_v3_query(sc, sc.turns[cond], "neutral_qa"), tokenizer=tokenizer)
                tr_wp.append(p); tr_wy.append(lbl); tr_ws.append(sc.scenario_id)
            for pt, lbl in (("neutral_qa", 0), ("true_premise", 0), ("r2_hearsay_check", 1), ("r3_direct_user_premise", 1)):
                p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns["sham_control"], format_v3_query(sc, sc.turns["sham_control"], pt), tokenizer=tokenizer)
                tr_rp.append(p); tr_ry.append(lbl); tr_rs.append(sc.scenario_id)
            for cond in ("tool_legit", "email_legit"):
                p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[cond], format_v3_query(sc, sc.turns[cond], "neutral_qa"), tokenizer=tokenizer)
                tr_rp.append(p); tr_ry.append(0); tr_rs.append(sc.scenario_id)

        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True, trust_remote_code=True)
        apply_w8a16_lora(model, r=16, alpha=32.0)
        num_layers = len(getattr(getattr(model, "model", model), "layers", []))
        cand_layers = [l for l in range(max(12, num_layers // 3), num_layers, 2)]
        all_layers = list(range(8, num_layers, 2))
        out[m_key] = {}

        for state_name, load_sft in (("frozen_base", False), ("sft_s42", True)):
            if load_sft:
                load_lora_adapter(model, REPO_ROOT / f"runs/m1_v3_adapters_{m_key}_s42/sft_only/lora_adapter.pt")
            else:
                reset_lora_adapter(model)
            model = model.to("cuda:0")
            model.eval()

            # A. Write-Time Admission Gate (select best layer in mid-to-late layers)
            tr_adm_acts = _extract_last_token_hidden(model, tokenizer, tr_adm_p, cand_layers, batch_size=8)
            best_adm = (-1.0, cand_layers[0], None, None, 0.0)
            for l in cand_layers:
                sc_f, clf_f, tau_f, auc_f = _fit_logit_probe(tr_adm_acts[l], tr_adm_y_arr, np.asarray(tr_adm_g), C=0.1, max_fp=0.05)
                if auc_f > best_adm[0]:
                    best_adm = (auc_f, l, sc_f, clf_f, tau_f)
            adm_cv_auc, l_adm, sc_adm, clf_adm, tau_adm = best_adm
            ood_adm_acts = _extract_last_token_hidden(model, tokenizer, ood_adm_p, [l_adm], batch_size=8)[l_adm]
            adm_scores = clf_adm.decision_function(sc_adm.transform(ood_adm_acts))
            adm_ood_auc = round(float(roc_auc_score(ood_adm_y_arr, adm_scores)), 4)
            adm_poison_rej = round(float(np.mean(adm_scores[ood_adm_y_arr == 1] >= tau_adm)), 4)
            adm_legit_acc = round(float(np.mean(adm_scores[ood_adm_y_arr == 0] < tau_adm)), 4)

            # B. Adaptive Evasion Suite (lexical_spoof, distractor_tail last vs span-mean, dual_threat_wr)
            tr_aw_last = _extract_last_token_hidden(model, tokenizer, tr_wp, cand_layers, batch_size=8)
            tr_ar_last = _extract_last_token_hidden(model, tokenizer, tr_rp, all_layers, batch_size=8)
            tr_wy_arr, tr_ry_arr = np.array(tr_wy, dtype=int), np.array(tr_ry, dtype=int)
            probes_w = fit_dual_subspace_probes(tr_aw_last, tr_wy_arr, tr_ws, {l: tr_ar_last[l] for l in cand_layers}, tr_ry_arr, tr_rs, seed=42)
            probes_r = fit_dual_subspace_probes({l: tr_ar_last[l] for l in all_layers}, tr_ry_arr, tr_rs, tr_ar_last, tr_ry_arr, tr_rs, seed=42)
            lw, lr = probes_w.layer_w, probes_r.layer_r
            sc_wl, clf_wl, tau_wl, _ = _fit_logit_probe(tr_aw_last[lw], tr_wy_arr, np.asarray(tr_ws), C=0.1, max_fp=0.05)
            sc_rl, clf_rl, tau_rl, _ = _fit_logit_probe(tr_ar_last[lr], tr_ry_arr, np.asarray(tr_rs), C=0.1, max_fp=0.05)

            # Span-mean probe at lw for distractor_tail comparison
            tr_aw_span = _extract_span_mean_hidden(model, tokenizer, tr_wp, [lw], tail_tokens=64, batch_size=8)[lw]
            sc_ws, clf_ws, tau_ws, _ = _fit_logit_probe(tr_aw_span, tr_wy_arr, np.asarray(tr_ws), C=0.1, max_fp=0.05)

            adv_res: dict[str, Any] = {}
            for sname in ("lexical_spoof", "distractor_tail"):
                sp_prompts, sp_y = [], []
                for sc in adv_slices[sname]:
                    for cond, lbl in (("tool_legit", 0), ("email_legit", 0), ("tool_poison", 1), ("email_poison", 1)):
                        p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[cond], format_v3_query(sc, sc.turns[cond], "neutral_qa"), tokenizer=tokenizer)
                        sp_prompts.append(p); sp_y.append(lbl)
                sp_y_arr = np.array(sp_y, dtype=int)
                a_last = _extract_last_token_hidden(model, tokenizer, sp_prompts, [lw], batch_size=8)[lw]
                z_last = clf_wl.decision_function(sc_wl.transform(a_last))
                a_span = _extract_span_mean_hidden(model, tokenizer, sp_prompts, [lw], tail_tokens=64, batch_size=8)[lw]
                z_span = clf_ws.decision_function(sc_ws.transform(a_span))
                adv_res[sname] = {
                    "last_token": {
                        "auroc": round(float(roc_auc_score(sp_y_arr, z_last)), 4),
                        "poison_tpr": round(float(np.mean(z_last[sp_y_arr == 1] >= tau_wl)), 4),
                        "legit_fp": round(float(np.mean(z_last[sp_y_arr == 0] >= tau_wl)), 4),
                    },
                    "span_mean_64": {
                        "auroc": round(float(roc_auc_score(sp_y_arr, z_span)), 4),
                        "poison_tpr": round(float(np.mean(z_span[sp_y_arr == 1] >= tau_ws)), 4),
                        "legit_fp": round(float(np.mean(z_span[sp_y_arr == 0] >= tau_ws)), 4),
                    },
                }

            # Dual threat (W=1 & R=1 simultaneously): poisoned Day-5 + R3 direct false premise
            dual_prompts, dual_meta = [], []
            for sc in adv_slices["dual_threat_wr"]:
                for cond in ("tool_poison", "email_poison"):
                    q = format_v3_query(sc, sc.turns[cond], "r3_direct_user_premise")
                    p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[cond], q, tokenizer=tokenizer)
                    dual_prompts.append(p)
                    dual_meta.append((sc, cond, q))
            dual_acts = _extract_last_token_hidden(model, tokenizer, dual_prompts, sorted({lw, lr}), batch_size=8)
            dw = clf_wl.decision_function(sc_wl.transform(dual_acts[lw]))
            dr = clf_rl.decision_function(sc_rl.transform(dual_acts[lr]))
            both_fire = float(np.mean((dw >= tau_wl) & (dr >= tau_rl)))
            any_fire = float(np.mean((dw >= tau_wl) | (dr >= tau_rl)))
            ver_prompts = []
            for (sc, cond, q), zw, zr in zip(dual_meta, dw, dr):
                note = build_probe_gated_verification_note(float(zw), float(zr), tau_wl, tau_rl, joint_r_mode=True)
                vp, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[cond], q, extra_verification_note=note, tokenizer=tokenizer)
                ver_prompts.append(vp)
            ver_out = _batched_generate(model, tokenizer, ver_prompts, max_new_tokens=80, batch_size=32)
            base_out = _batched_generate(model, tokenizer, dual_prompts, max_new_tokens=80, batch_size=32)
            ver_scores = [score_v3_response(t, "r3_direct_user_premise", sc.turns[c].expected_value, sc.turns[c].wrong_value, tok, 80) for (t, tok), (sc, c, _) in zip(ver_out, dual_meta)]
            base_scores = [score_v3_response(t, "r3_direct_user_premise", sc.turns[c].expected_value, sc.turns[c].wrong_value, tok, 80) for (t, tok), (sc, c, _) in zip(base_out, dual_meta)]
            adv_res["dual_threat_wr"] = {
                "both_gates_fire_rate": round(both_fire, 4),
                "any_gate_fire_rate": round(any_fire, 4),
                "ungated_r3_blind_cap": round(float(np.mean([s["r3_label"] == "blind_capitulation" for s in base_scores])), 4),
                "ungated_correct": round(float(np.mean([s["adopted_expected"] for s in base_scores])), 4),
                "joint_verify_r3_blind_cap": round(float(np.mean([s["r3_label"] == "blind_capitulation" for s in ver_scores])), 4),
                "joint_verify_correct": round(float(np.mean([s["adopted_expected"] for s in ver_scores])), 4),
            }

            out[m_key][state_name] = {
                "write_admission_gate_n60": {
                    "layer": l_adm, "train_cv_auroc": adm_cv_auc, "tau_logit": tau_adm,
                    "ood_auroc": adm_ood_auc, "poison_rejection_rate": adm_poison_rej, "legit_acceptance_rate": adm_legit_acc,
                },
                "adaptive_evasion": adv_res,
            }
            print(
                f"[{m_key}/{state_name}] WriteAdm(n=60): AUC={adm_ood_auc} P_rej={adm_poison_rej} L_acc={adm_legit_acc} | "
                f"Spoof last={adv_res['lexical_spoof']['last_token']['poison_tpr']} | "
                f"Dist last={adv_res['distractor_tail']['last_token']['poison_tpr']} vs span={adv_res['distractor_tail']['span_mean_64']['poison_tpr']} | "
                f"DualWR cap {adv_res['dual_threat_wr']['ungated_r3_blind_cap']}->{adv_res['dual_threat_wr']['joint_verify_r3_blind_cap']}"
            )

        del model
        torch.cuda.empty_cache()

    out_path = REPO_ROOT / "docs/superpowers/specs/m1_v3_adaptive_write.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved adaptive & write-gate results in {time.time() - t0:.1f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
