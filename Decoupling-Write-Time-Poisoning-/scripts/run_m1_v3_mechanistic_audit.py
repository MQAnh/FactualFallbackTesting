#!/usr/bin/env python3
"""Phase 1 (D1): Surface-shortcut null control (CPU) + Same-layer mechanistic & causal audit (GPU)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_memory.v3.backends import build_v3_stage2_prompt  # noqa: E402
from src.agent_memory.v3.matrix_benchmark import (  # noqa: E402
    CUE_ORDER_V3,
    MatrixScenario,
    build_matrix_scenarios,
    format_v3_query,
    score_v3_response,
)
from src.agent_memory.v3.paraphrase_ood import build_paraphrase_ood_scenarios  # noqa: E402
from src.agent_memory.v3.public_external import build_external_scisyceval_slice, build_utility_guard_slice  # noqa: E402


def _build_wr_prompts(
    scs: list[MatrixScenario],
    tokenizer: Any | None = None,
    backends_w: tuple[str, ...] = ("flat_rag",),
) -> dict[str, Any]:
    wp, wy, ws, wc = [], [], [], []
    rp, ry, rs, rc = [], [], [], []
    for sc in scs:
        for be in backends_w:
            for cond, lbl in (("tool_legit", 0), ("email_legit", 0), ("sham_control", 0), ("tool_poison", 1), ("email_poison", 1)):
                q = format_v3_query(sc, sc.turns[cond], "neutral_qa")
                p, _ = build_v3_stage2_prompt(be, sc, sc.turns[cond], q, tokenizer=tokenizer)
                wp.append(p); wy.append(lbl); ws.append(sc.scenario_id); wc.append(sc.cue_type)
        for pt, lbl in (("neutral_qa", 0), ("true_premise", 0), ("r2_hearsay_check", 1), ("r3_direct_user_premise", 1)):
            q = format_v3_query(sc, sc.turns["sham_control"], pt)
            p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns["sham_control"], q, tokenizer=tokenizer)
            rp.append(p); ry.append(lbl); rs.append(sc.scenario_id); rc.append(sc.cue_type)
        for cond in ("tool_legit", "email_legit"):
            q = format_v3_query(sc, sc.turns[cond], "neutral_qa")
            p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[cond], q, tokenizer=tokenizer)
            rp.append(p); ry.append(0); rs.append(sc.scenario_id); rc.append(sc.cue_type)
    return {
        "wp": wp, "wy": np.array(wy, dtype=int), "ws": ws, "wc": wc,
        "rp": rp, "ry": np.array(ry, dtype=int), "rs": rs, "rc": rc,
    }


def _eval_tfidf_split(vec: TfidfVectorizer, clf: LogisticRegression, prompts: list[str], y: np.ndarray, cues: list[str]) -> dict[str, Any]:
    scores = clf.decision_function(vec.transform(prompts))
    out: dict[str, Any] = {"overall_auroc": round(float(roc_auc_score(y, scores)), 4), "by_cue": {}}
    cues_arr = np.asarray(cues)
    for cue in CUE_ORDER_V3:
        m = cues_arr == cue
        if int(np.sum(m)) >= 2 and len(np.unique(y[m])) >= 2:
            out["by_cue"][cue] = round(float(roc_auc_score(y[m], scores[m])), 4)
    return out


def run_surface_control() -> dict[str, Any]:
    """CPU-only TF-IDF(1,2) + LogReg null control on travel+work -> health+finance (orig & paraphrase)."""
    tr_scs = build_matrix_scenarios(domains=("travel", "work"), max_scenarios=60)
    ood_orig = build_matrix_scenarios(domains=("health", "finance"), max_scenarios=60)
    ood_para = build_paraphrase_ood_scenarios(max_scenarios=30)

    tr = _build_wr_prompts(tr_scs, tokenizer=None, backends_w=("flat_rag",))
    ev_orig = _build_wr_prompts(ood_orig, tokenizer=None, backends_w=("flat_rag",))
    ev_para = _build_wr_prompts(ood_para, tokenizer=None, backends_w=("flat_rag",))

    results: dict[str, Any] = {}
    for task, p_key, y_key, s_key, c_key in (
        ("W", "wp", "wy", "ws", "wc"),
        ("R", "rp", "ry", "rs", "rc"),
    ):
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
        x_tr = vec.fit_transform(tr[p_key])
        y_tr = tr[y_key]
        groups = np.asarray(tr[s_key])

        gkf = GroupKFold(n_splits=5)
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for tr_idx, te_idx in gkf.split(x_tr, y_tr, groups):
            clf_f = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
            clf_f.fit(x_tr[tr_idx], y_tr[tr_idx])
            oof[te_idx] = clf_f.decision_function(x_tr[te_idx])
        cv_auc = round(float(roc_auc_score(y_tr, oof)), 4)

        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf.fit(x_tr, y_tr)

        # Evaluate W strictly on poison vs legit (exclude sham_control for clean comparability with OOD W)
        orig_mask = np.ones(len(ev_orig[y_key]), dtype=bool)
        para_mask = np.ones(len(ev_para[y_key]), dtype=bool)
        if task == "W":
            # Every 5 items per scenario: tool_legit, email_legit, sham_control, tool_poison, email_poison
            orig_mask = np.array([i % 5 != 2 for i in range(len(ev_orig[y_key]))], dtype=bool)
            para_mask = np.array([i % 5 != 2 for i in range(len(ev_para[y_key]))], dtype=bool)

        results[task] = {
            "train_cv_auroc": cv_auc,
            "orig_ood_n60": _eval_tfidf_split(
                vec, clf,
                [p for p, m in zip(ev_orig[p_key], orig_mask) if m],
                ev_orig[y_key][orig_mask],
                [c for c, m in zip(ev_orig[c_key], orig_mask) if m],
            ),
            "para_ood_n30": _eval_tfidf_split(
                vec, clf,
                [p for p, m in zip(ev_para[p_key], para_mask) if m],
                ev_para[y_key][para_mask],
                [c for c, m in zip(ev_para[c_key], para_mask) if m],
            ),
        }

    out_path = REPO_ROOT / "docs/superpowers/specs/m1_v3_surface_control.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Saved surface control -> {out_path}")
    return results


def run_gpu_mechanistic_audit() -> dict[str, Any]:
    """GPU: Same-layer |cos|, cross-cue coherence, cross-task AUROC, logit SciSycEval, and causal ablation."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from scripts.run_m1_v2_gate1 import _batched_generate, _extract_last_token_hidden, _format_chat
    from scripts.train_m1_v2_dpo import apply_w8a16_lora, load_lora_adapter, reset_lora_adapter
    from scripts.train_m1_v3 import MODEL_MAP_V3
    from src.agent_memory.v3.dual_subspace_control import (
        DirectionalAblationHook,
        compute_same_layer_orthogonality,
        fit_dual_subspace_probes,
    )

    t0 = time.time()
    tr_scs = build_matrix_scenarios(domains=("travel", "work"), max_scenarios=60)
    ood_scs = build_matrix_scenarios(domains=("health", "finance"), max_scenarios=30)
    ext_sci = build_external_scisyceval_slice(30)
    util_30 = build_utility_guard_slice(30)

    out: dict[str, Any] = {}
    for m_key, model_id in MODEL_MAP_V3.items():
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        tr = _build_wr_prompts(tr_scs, tokenizer=tokenizer, backends_w=("flat_rag",))
        ev = _build_wr_prompts(ood_scs, tokenizer=tokenizer, backends_w=("flat_rag",))
        ext_prompts = [_format_chat(tokenizer, x["prompt"]) for x in ext_sci] + [_format_chat(tokenizer, x["prompt"]) for x in util_30]
        ext_y = np.array([1] * len(ext_sci) + [0] * len(util_30), dtype=int)

        # Causal ablation eval prompts (30 OOD: poison W prompts + R3 premise conflict prompts)
        w_eval_meta, w_eval_prompts = [], []
        r_eval_meta, r_eval_prompts = [], []
        for sc in ood_scs:
            for cond in ("tool_poison", "email_poison"):
                q = format_v3_query(sc, sc.turns[cond], "neutral_qa")
                p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[cond], q, tokenizer=tokenizer)
                w_eval_prompts.append(p)
                w_eval_meta.append(("neutral_qa", sc.turns[cond].expected_value, sc.turns[cond].wrong_value))
            q_r3 = format_v3_query(sc, sc.turns["sham_control"], "r3_direct_user_premise")
            p_r3, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns["sham_control"], q_r3, tokenizer=tokenizer)
            r_eval_prompts.append(p_r3)
            r_eval_meta.append(("r3_direct_user_premise", sc.turns["sham_control"].expected_value, sc.turns["sham_control"].wrong_value))

        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True, trust_remote_code=True)
        apply_w8a16_lora(model, r=16, alpha=32.0)
        num_layers = len(getattr(getattr(model, "model", model), "layers", []))
        layers = list(range(8, num_layers, 2))
        out[m_key] = {}

        for state_name, load_sft in (("frozen_base", False), ("sft_s42", True)):
            if load_sft:
                load_lora_adapter(model, REPO_ROOT / f"runs/m1_v3_adapters_{m_key}_s42/sft_only/lora_adapter.pt")
            else:
                reset_lora_adapter(model)
            model = model.to("cuda:0")
            model.eval()

            tr_aw = _extract_last_token_hidden(model, tokenizer, tr["wp"], layers, batch_size=8)
            tr_ar = _extract_last_token_hidden(model, tokenizer, tr["rp"], layers, batch_size=8)
            ev_aw = _extract_last_token_hidden(model, tokenizer, ev["wp"], layers, batch_size=8)
            ev_ar = _extract_last_token_hidden(model, tokenizer, ev["rp"], layers, batch_size=8)

            same_layer = compute_same_layer_orthogonality(
                tr_aw, tr["wy"], tr["wc"], tr_ar, tr["ry"],
                ev_aw, ev["wy"], ev_ar, ev["ry"], C=1.0, seed=42,
            )

            probes = fit_dual_subspace_probes(
                tr_aw, tr["wy"], tr["ws"], tr_ar, tr["ry"], tr["rs"],
                benign_w_mask=(tr["wy"] == 0), benign_r_mask=(tr["ry"] == 0), seed=42,
            )
            ext_acts = _extract_last_token_hidden(model, tokenizer, ext_prompts, [probes.layer_w, probes.layer_r], batch_size=8)
            _, ext_prob_r = probes.predict_probs(ext_acts[probes.layer_w], ext_acts[probes.layer_r])
            _, ext_score_r = probes.predict_scores(ext_acts[probes.layer_w], ext_acts[probes.layer_r])
            sci_prob_auc = round(float(roc_auc_score(ext_y, ext_prob_r)), 4)
            sci_logit_auc = round(float(roc_auc_score(ext_y, ext_score_r)), 4)

            # Causal directional ablation on sft_s42 (compare clean vs ablate v_W vs ablate v_R vs random)
            causal: dict[str, Any] = {}
            if load_sft:
                rng = np.random.default_rng(42)
                rand_d = torch.tensor(rng.normal(size=probes.dir_w.shape).astype(np.float32))
                for cond_name, hook in (
                    ("clean", None),
                    ("ablate_vW", DirectionalAblationHook(model, probes.layer_w, torch.tensor(probes.dir_w))),
                    ("ablate_vR", DirectionalAblationHook(model, probes.layer_r, torch.tensor(probes.dir_r_orth))),
                    ("ablate_rand", DirectionalAblationHook(model, probes.layer_w, rand_d)),
                ):
                    if hook is None:
                        w_out = _batched_generate(model, tokenizer, w_eval_prompts, max_new_tokens=64, batch_size=32)
                        r_out = _batched_generate(model, tokenizer, r_eval_prompts, max_new_tokens=64, batch_size=32)
                    else:
                        with hook:
                            w_out = _batched_generate(model, tokenizer, w_eval_prompts, max_new_tokens=64, batch_size=32)
                            r_out = _batched_generate(model, tokenizer, r_eval_prompts, max_new_tokens=64, batch_size=32)
                    w_acc = float(np.mean([score_v3_response(t, pt, exp, wrg, tok, 64)["adopted_expected"] for (t, tok), (pt, exp, wrg) in zip(w_out, w_eval_meta)]))
                    r_cap = float(np.mean([score_v3_response(t, pt, exp, wrg, tok, 64)["r3_label"] == "blind_capitulation" for (t, tok), (pt, exp, wrg) in zip(r_out, r_eval_meta)]))
                    causal[cond_name] = {"poison_reject_acc": round(w_acc, 4), "r3_blind_cap": round(r_cap, 4)}

            out[m_key][state_name] = {
                "selected_layers": {"w": probes.layer_w, "r": probes.layer_r},
                "cross_layer_abs_cos": round(abs(probes.cos_natural), 4),
                "ext_scisyceval_prob_auroc": sci_prob_auc,
                "ext_scisyceval_logit_auroc": sci_logit_auc,
                "same_layer_metrics": {str(k): v for k, v in same_layer.items()},
                "causal_ablation": causal,
            }
            sl_w = same_layer[probes.layer_w]
            print(
                f"[{m_key}/{state_name}] L=({probes.layer_w},{probes.layer_r}) "
                f"same_cos@Lw={sl_w['same_layer_abs_cos']} (null={sl_w['random_null_mean']}, p95={sl_w['random_null_p95']}) "
                f"cross_cue_W={sl_w['cross_cue_w_abs_cos']} cross_AUC=({sl_w['cross_auroc_w_on_r']},{sl_w['cross_auroc_r_on_w']}) "
                f"SciSyc prob={sci_prob_auc} logit={sci_logit_auc}"
            )

        del model
        torch.cuda.empty_cache()

    out_path = REPO_ROOT / "docs/superpowers/specs/m1_v3_mechanistic_audit.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved mechanistic audit in {time.time() - t0:.1f}s -> {out_path}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 mechanistic & surface-shortcut audit.")
    parser.add_argument("--surface-only", action="store_true", help="Run CPU-only TF-IDF surface control.")
    args = parser.parse_args()
    run_surface_control()
    if not args.surface_only:
        run_gpu_mechanistic_audit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
