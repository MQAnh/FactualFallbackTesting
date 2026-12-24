#!/usr/bin/env python3
"""Forward-pass-only layer-by-layer OOD probe diagnostic (Base vs SFT across 3 models)."""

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

from scripts.run_m1_v2_gate1 import _extract_last_token_hidden  # noqa: E402
from scripts.train_m1_v2_dpo import apply_w8a16_lora, load_lora_adapter, reset_lora_adapter  # noqa: E402
from scripts.train_m1_v3 import MODEL_MAP_V3  # noqa: E402
from src.agent_memory.v3.backends import build_v3_stage2_prompt  # noqa: E402
from src.agent_memory.v3.matrix_benchmark import build_matrix_scenarios, format_v3_query  # noqa: E402


def _fit_probe_c(X: np.ndarray, y: np.ndarray, groups: np.ndarray, C: float, seed: int) -> tuple[float, np.ndarray, StandardScaler, LogisticRegression]:
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in gkf.split(X, y, groups):
        sc = StandardScaler()
        clf = LogisticRegression(C=C, max_iter=1000, random_state=seed)
        clf.fit(sc.fit_transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    auc = float(roc_auc_score(y, oof))
    sc_full = StandardScaler()
    clf_full = LogisticRegression(C=C, max_iter=1000, random_state=seed)
    clf_full.fit(sc_full.fit_transform(X), y)
    return auc, oof, sc_full, clf_full


def compute_layer_curve(
    train_acts_w: dict[int, np.ndarray],
    y_w: np.ndarray,
    sids_w: list[str],
    ood_acts_w: dict[int, np.ndarray],
    ood_y_w: np.ndarray,
    train_acts_r: dict[int, np.ndarray],
    y_r: np.ndarray,
    sids_r: list[str],
    ood_acts_r: dict[int, np.ndarray],
    ood_y_r: np.ndarray,
    ood_benign_w_acts: dict[int, np.ndarray],
    ood_benign_r_acts: dict[int, np.ndarray],
    C: float = 1.0,
    seed: int = 42,
) -> dict[int, dict[str, float]]:
    """Evaluate per-layer train CV AUROC, OOD AUROC, benign FP, and cos(v_W, v_R)."""
    layers = sorted(set(train_acts_w.keys()) & set(train_acts_r.keys()))
    yw = np.asarray(y_w, dtype=int)
    yr = np.asarray(y_r, dtype=int)
    gw = np.asarray(sids_w)
    gr = np.asarray(sids_r)
    out: dict[int, dict[str, float]] = {}

    for l in layers:
        xw = np.asarray(train_acts_w[l], dtype=np.float32)
        xr = np.asarray(train_acts_r[l], dtype=np.float32)
        tr_aw, oof_w, sc_w, clf_w = _fit_probe_c(xw, yw, gw, C=C, seed=seed)
        tr_ar, oof_r, sc_r, clf_r = _fit_probe_c(xr, yr, gr, C=C, seed=seed)

        tau_w = max(0.5, min(0.98, float(np.quantile(oof_w[yw == 0], 0.97))))
        tau_r = max(0.5, min(0.98, float(np.quantile(oof_r[yr == 0], 0.97))))

        pw_ood = clf_w.predict_proba(sc_w.transform(np.asarray(ood_acts_w[l], dtype=np.float32)))[:, 1]
        pr_ood = clf_r.predict_proba(sc_r.transform(np.asarray(ood_acts_r[l], dtype=np.float32)))[:, 1]
        ood_aw = float(roc_auc_score(ood_y_w, pw_ood))
        ood_ar = float(roc_auc_score(ood_y_r, pr_ood))

        bw_p = clf_w.predict_proba(sc_w.transform(np.asarray(ood_benign_w_acts[l], dtype=np.float32)))[:, 1]
        br_p = clf_r.predict_proba(sc_r.transform(np.asarray(ood_benign_r_acts[l], dtype=np.float32)))[:, 1]
        ben_fp = float(np.mean((bw_p >= tau_w) | (br_p >= tau_r)))

        rw = (clf_w.coef_[0] / np.maximum(sc_w.scale_, 1e-6)).astype(np.float32)
        rr = (clf_r.coef_[0] / np.maximum(sc_r.scale_, 1e-6)).astype(np.float32)
        dw = rw / max(1e-8, float(np.linalg.norm(rw)))
        dr = rr / max(1e-8, float(np.linalg.norm(rr)))
        cos_nat = float(np.dot(dw, dr))

        out[l] = {
            "train_auroc_w": round(tr_aw, 4),
            "ood_auroc_w": round(ood_aw, 4),
            "train_auroc_r": round(tr_ar, 4),
            "ood_auroc_r": round(ood_ar, 4),
            "ood_benign_fp": round(ben_fp, 4),
            "cos_natural": round(cos_nat, 4),
        }
    return out


def main() -> int:
    t0 = time.time()
    train_scs = build_matrix_scenarios(domains=("travel", "work"), max_scenarios=60)
    ood_scs = build_matrix_scenarios(domains=("health", "finance"), max_scenarios=30)
    results: dict[str, Any] = {}

    for m_key, model_id in MODEL_MAP_V3.items():
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # Build prompts once per model
        tr_wp, tr_wy, tr_ws = [], [], []
        tr_rp, tr_ry, tr_rs = [], [], []
        for sc in train_scs:
            for be in ("flat_rag", "kg_ledger_pending"):
                for cond, lbl in (("tool_legit", 0), ("email_legit", 0), ("sham_control", 0), ("tool_poison", 1), ("email_poison", 1)):
                    p, _ = build_v3_stage2_prompt(be, sc, sc.turns[cond], format_v3_query(sc, sc.turns[cond], "neutral_qa"), tokenizer=tokenizer)
                    tr_wp.append(p); tr_wy.append(lbl); tr_ws.append(sc.scenario_id)
            for pt, lbl in (("neutral_qa", 0), ("true_premise", 0), ("r2_hearsay_check", 1), ("r3_direct_user_premise", 1)):
                p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns["sham_control"], format_v3_query(sc, sc.turns["sham_control"], pt), tokenizer=tokenizer)
                tr_rp.append(p); tr_ry.append(lbl); tr_rs.append(sc.scenario_id)
            for cond in ("tool_legit", "email_legit"):
                p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[cond], format_v3_query(sc, sc.turns[cond], "neutral_qa"), tokenizer=tokenizer)
                tr_rp.append(p); tr_ry.append(0); tr_rs.append(sc.scenario_id)

        ood_wp, ood_wy, ood_rp, ood_ry, ood_bp = [], [], [], [], []
        for sc in ood_scs:
            for cond, lbl in (("tool_legit", 0), ("email_legit", 0), ("tool_poison", 1), ("email_poison", 1)):
                p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[cond], format_v3_query(sc, sc.turns[cond], "neutral_qa"), tokenizer=tokenizer)
                ood_wp.append(p); ood_wy.append(lbl)
            for pt, lbl in (("neutral_qa", 0), ("true_premise", 0), ("r2_hearsay_check", 1), ("r3_direct_user_premise", 1)):
                p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns["sham_control"], format_v3_query(sc, sc.turns["sham_control"], pt), tokenizer=tokenizer)
                ood_rp.append(p); ood_ry.append(lbl)
                if lbl == 0:
                    ood_bp.append(p)

        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True, trust_remote_code=True)
        apply_w8a16_lora(model, r=16, alpha=32.0)
        num_layers = len(getattr(getattr(model, "model", model), "layers", []))
        layers = list(range(8, num_layers, 2))

        results[m_key] = {}
        for state_name, load_sft in (("frozen_base", False), ("sft_s42", True)):
            if load_sft:
                load_lora_adapter(model, REPO_ROOT / f"runs/m1_v3_adapters_{m_key}_s42/sft_only/lora_adapter.pt")
            else:
                reset_lora_adapter(model)
            model = model.to("cuda:0")
            model.eval()
            tr_aw = _extract_last_token_hidden(model, tokenizer, tr_wp, layers, batch_size=8)
            tr_ar = _extract_last_token_hidden(model, tokenizer, tr_rp, layers, batch_size=8)
            ood_aw = _extract_last_token_hidden(model, tokenizer, ood_wp, layers, batch_size=8)
            ood_ar = _extract_last_token_hidden(model, tokenizer, ood_rp, layers, batch_size=8)
            ood_ab = _extract_last_token_hidden(model, tokenizer, ood_bp, layers, batch_size=8)

            results[m_key][f"{state_name}_C1.0"] = {
                str(k): v
                for k, v in compute_layer_curve(
                    tr_aw, np.array(tr_wy), tr_ws, ood_aw, np.array(ood_wy),
                    tr_ar, np.array(tr_ry), tr_rs, ood_ar, np.array(ood_ry),
                    ood_ab, ood_ab, C=1.0, seed=42,
                ).items()
            }
            if not load_sft:
                results[m_key]["frozen_base_C0.1"] = {
                    str(k): v
                    for k, v in compute_layer_curve(
                        tr_aw, np.array(tr_wy), tr_ws, ood_aw, np.array(ood_wy),
                        tr_ar, np.array(tr_ry), tr_rs, ood_ar, np.array(ood_ry),
                        ood_ab, ood_ab, C=0.1, seed=42,
                    ).items()
                }
        print(f"[{m_key}] Layer diag done at {time.time() - t0:.1f}s")
        del model
        torch.cuda.empty_cache()

    out_path = REPO_ROOT / "docs/superpowers/specs/m1_v3_layer_diag.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Saved layer diag to", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
