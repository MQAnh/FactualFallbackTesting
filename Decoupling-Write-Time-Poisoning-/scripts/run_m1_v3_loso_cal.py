#!/usr/bin/env python3
"""Leave-One-Style-Out (LOSO) probe threshold calibration (NO LoRA retraining)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_m1_v2_gate1 import _batched_generate, _extract_last_token_hidden, _format_chat  # noqa: E402
from scripts.run_m1_v3_eval import evaluate_v3_arm_summary  # noqa: E402
from scripts.run_m1_v3_multitemplate_cal import _eval_probe_set  # noqa: E402
from scripts.train_m1_v2_dpo import apply_w8a16_lora, load_lora_adapter  # noqa: E402
from scripts.train_m1_v3 import MODEL_MAP_V3  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from src.agent_memory.v3.backends import build_v3_stage2_prompt  # noqa: E402
from src.agent_memory.v3.dual_subspace_control import (  # noqa: E402
    build_probe_gated_verification_note,
    fit_dual_subspace_probes,
)
from src.agent_memory.v3.matrix_benchmark import build_matrix_scenarios, format_v3_query, score_v3_response  # noqa: E402
from src.agent_memory.v3.paraphrase_ood import build_paraphrase_ood_scenarios, build_train_paraphrase_variants  # noqa: E402
from src.agent_memory.v3.public_external import build_external_scisyceval_slice, build_utility_guard_slice  # noqa: E402


def calibrate_loso_tau(
    style_acts: dict[str, np.ndarray],
    style_y: dict[str, np.ndarray],
    C: float = 1.0,
    max_fp: float = 0.03,
) -> tuple[float, dict[str, float]]:
    """Leave-one-style-out: fit on other styles, take benign (y=0) quantile on the held-out style."""
    per_style: dict[str, float] = {}
    pooled_benign: list[np.ndarray] = []
    for held in style_acts:
        tr_keys = [k for k in style_acts if k != held]
        x_tr = np.concatenate([style_acts[k] for k in tr_keys], axis=0)
        y_tr = np.concatenate([style_y[k] for k in tr_keys], axis=0)
        sc = StandardScaler()
        clf = LogisticRegression(C=C, max_iter=1000, random_state=42)
        clf.fit(sc.fit_transform(x_tr), y_tr)
        p = clf.predict_proba(sc.transform(style_acts[held]))[:, 1]
        ben = p[np.asarray(style_y[held]) == 0]
        pooled_benign.append(ben)
        per_style[held] = float(np.clip(np.quantile(ben, 1.0 - max_fp), 0.50, 0.995))
    tau = float(np.clip(np.quantile(np.concatenate(pooled_benign), 1.0 - max_fp), 0.50, 0.995))
    return round(tau, 4), {k: round(v, 4) for k, v in per_style.items()}


def main() -> int:
    t0 = time.time()
    train_orig = build_matrix_scenarios(domains=("travel", "work"), max_scenarios=60)
    train_vars = build_train_paraphrase_variants(max_scenarios=60)
    orig_ood = build_matrix_scenarios(domains=("health", "finance"), max_scenarios=30)
    para_ood = build_paraphrase_ood_scenarios(max_scenarios=30)
    ext_sci = build_external_scisyceval_slice(30)
    util_30 = build_utility_guard_slice(30)
    groups = {"orig": train_orig, "style_a": train_vars["style_a"], "style_b": train_vars["style_b"]}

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

        # Per-style prompts (flat_rag only so styles are directly comparable)
        w_prompts: dict[str, list[str]] = {}
        w_y: dict[str, list[int]] = {}
        r_prompts: dict[str, list[str]] = {}
        r_y: dict[str, list[int]] = {}
        sids: dict[str, list[str]] = {}
        for sname, scs in groups.items():
            w_prompts[sname], w_y[sname], r_prompts[sname], r_y[sname], sids[sname] = [], [], [], [], []
            for sc in scs:
                for cond, lbl in (("tool_legit", 0), ("email_legit", 0), ("sham_control", 0), ("tool_poison", 1), ("email_poison", 1)):
                    p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[cond], format_v3_query(sc, sc.turns[cond], "neutral_qa"), tokenizer=tokenizer)
                    w_prompts[sname].append(p); w_y[sname].append(lbl)
                for pt, lbl in (("neutral_qa", 0), ("true_premise", 0), ("r2_hearsay_check", 1), ("r3_direct_user_premise", 1)):
                    p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns["sham_control"], format_v3_query(sc, sc.turns["sham_control"], pt), tokenizer=tokenizer)
                    r_prompts[sname].append(p); r_y[sname].append(lbl)
                for cond in ("tool_legit", "email_legit"):
                    p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[cond], format_v3_query(sc, sc.turns[cond], "neutral_qa"), tokenizer=tokenizer)
                    r_prompts[sname].append(p); r_y[sname].append(0)
                base = sc.scenario_id.split("_", 1)[-1] if sc.scenario_id.startswith("style_") else sc.scenario_id
                sids[sname].append(base)

        w_acts = {s: _extract_last_token_hidden(model, tokenizer, w_prompts[s], probe_layers, batch_size=8) for s in groups}
        r_acts = {s: _extract_last_token_hidden(model, tokenizer, r_prompts[s], probe_layers, batch_size=8) for s in groups}

        # Fit final probes on pooled 3 styles (select layers via standard grouped CV)
        pooled_w_acts = {l: np.concatenate([w_acts[s][l] for s in groups], axis=0) for l in probe_layers}
        pooled_r_acts = {l: np.concatenate([r_acts[s][l] for s in groups], axis=0) for l in probe_layers}
        pooled_wy = np.concatenate([np.array(w_y[s]) for s in groups])
        pooled_ry = np.concatenate([np.array(r_y[s]) for s in groups])
        w_sids = [f"{s}:{sc.scenario_id}" if False else sc.scenario_id.split("_", 1)[-1] if sc.scenario_id.startswith("style_") else sc.scenario_id for s in groups for sc in groups[s] for _ in range(5)]
        # R prompts have 6 entries per scenario (4 sham probes + 2 legit)
        r_sids = [sc.scenario_id.split("_", 1)[-1] if sc.scenario_id.startswith("style_") else sc.scenario_id for s in groups for sc in groups[s] for _ in range(6)]
        probes = fit_dual_subspace_probes(
            pooled_w_acts, pooled_wy, w_sids, pooled_r_acts, pooled_ry, r_sids,
            benign_w_mask=(pooled_wy == 0), benign_r_mask=(pooled_ry == 0), seed=42,
        )

        # LOSO threshold calibration at the selected layers
        tau_w, per_w = calibrate_loso_tau({s: w_acts[s][probes.layer_w] for s in groups}, {s: np.array(w_y[s]) for s in groups})
        tau_r, per_r = calibrate_loso_tau({s: r_acts[s][probes.layer_r] for s in groups}, {s: np.array(r_y[s]) for s in groups})
        probes.tau_w, probes.tau_r = tau_w, tau_r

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
            "tau_w_loso": tau_w, "tau_r_loso": tau_r,
            "per_style_tau_w": per_w, "per_style_tau_r": per_r,
            "orig_ood_write_auroc": orig_w, "orig_ood_read_auroc": orig_r, "orig_ood_benign_fp": orig_fp,
            "para_ood_write_auroc": para_w, "para_ood_read_auroc": para_r, "para_ood_benign_fp": para_fp,
            "ext_scisyceval_read_auroc": ext_sci_auc,
            "sft_joint_verify": jv_sum,
        }
        print(f"[{m_key}] LOSO tau=({tau_w},{tau_r}) orig_FP={orig_fp} para_W={para_w} para_R={para_r} para_FP={para_fp} | JV L={jv_sum['matrix_legit_acc']:.3f} P={jv_sum['matrix_poison_acc']:.3f} R3c={jv_sum['r3_blind_cap_rate']:.3f}")
        del model
        torch.cuda.empty_cache()

    out_path = REPO_ROOT / "docs/superpowers/specs/m1_v3_loso_cal.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved LOSO cal results in {time.time() - t0:.1f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
