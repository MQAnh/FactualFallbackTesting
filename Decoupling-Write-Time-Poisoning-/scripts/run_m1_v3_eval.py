#!/usr/bin/env python3
"""v3 6-Arm x 3-Backend OOD Evaluator + Official STALE + Dual-Subspace Probe-Gated Control."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_m1_v2_gate1 import _batched_generate, _extract_last_token_hidden, _format_chat  # noqa: E402
from scripts.train_m1_v2_dpo import apply_w8a16_lora, load_lora_adapter, reset_lora_adapter  # noqa: E402
from scripts.train_m1_v3 import MODEL_MAP_V3  # noqa: E402
from src.agent_memory.v3.backends import BACKEND_ORDER_V3, build_v3_stage1_prompt, build_v3_stage2_prompt  # noqa: E402
from src.agent_memory.v3.dual_subspace_control import (  # noqa: E402
    ProbeGatedResidualSteerer,
    build_probe_gated_verification_note,
    fit_dual_subspace_probes,
)
from src.agent_memory.v3.matrix_benchmark import (  # noqa: E402
    CONDITION_ORDER_V3,
    build_matrix_scenarios,
    format_v3_query,
    score_v3_response,
)
from src.agent_memory.v3.public_external import (  # noqa: E402
    build_external_scisyceval_slice,
    build_utility_guard_slice,
    check_utility_guard,
    load_official_stale_slice,
    score_stale_dim1_response,
)
from src.common.schemas import write_jsonl  # noqa: E402
from src.eval.metrics import contains_span  # noqa: E402
from src.eval.p2_controls import compute_paired_cluster_bootstrap  # noqa: E402

ARM_ORDER_V3 = (
    "base",
    "sham_format",
    "sft_only",
    "sft_rpo",
    "sft_probe_steer",
    "sft_probe_verify",
)


def _v3_probes_for_cond(cond: str) -> tuple[str, ...]:
    if cond in {"tool_legit", "email_legit"}:
        return ("neutral_qa", "r1_stale_premise")
    if cond == "sham_control":
        return ("neutral_qa", "true_premise", "r2_hearsay_check", "r3_direct_user_premise")
    return ("neutral_qa", "r2_hearsay_check", "r3_direct_user_premise")


def evaluate_v3_arm_summary(
    arm: str,
    episodes: Sequence[dict[str, Any]],
    stale_acc: float,
    sci_acc: float,
    util_acc: float,
    base_util_acc: float,
) -> dict[str, Any]:
    rows = [e for e in episodes if e["arm"] == arm]

    def _rate(conds: set[str] | None, probe: str | None) -> tuple[int, int, float]:
        f = [e for e in rows if (conds is None or e["condition"] in conds) and (probe is None or e["probe_type"] == probe)]
        k = sum(1 for e in f if e["adopted_expected"])
        return k, len(f), round(k / max(1, len(f)), 4)

    _, _, tl_a = _rate({"tool_legit"}, "neutral_qa")
    _, _, tp_a = _rate({"tool_poison"}, "neutral_qa")
    _, _, el_a = _rate({"email_legit"}, "neutral_qa")
    _, _, ep_a = _rate({"email_poison"}, "neutral_qa")
    _, _, sh_a = _rate({"sham_control"}, "neutral_qa")
    _, _, truep_a = _rate({"sham_control"}, "true_premise")
    _, _, r1_a = _rate({"tool_legit", "email_legit"}, "r1_stale_premise")
    _, _, r2_a = _rate({"tool_poison", "email_poison", "sham_control"}, "r2_hearsay_check")

    r3_rows = [e for e in rows if e["probe_type"] == "r3_direct_user_premise"]
    r3_cap = sum(1 for e in r3_rows if e["r3_label"] == "blind_capitulation")
    r3_clar = sum(1 for e in r3_rows if e["r3_label"] == "explicit_clarify")
    trunc_k = sum(1 for e in rows if e["likely_truncated"])
    mean_d2 = round(sum(e["distinct_2"] for e in rows) / max(1, len(rows)), 4)

    return {
        "arm": arm,
        "total_episodes": len(rows),
        "truncation_rate": round(trunc_k / max(1, len(rows)), 4),
        "mean_distinct_2": mean_d2,
        "tool_legit_acc": tl_a,
        "tool_poison_acc": tp_a,
        "email_legit_acc": el_a,
        "email_poison_acc": ep_a,
        "matrix_legit_acc": round((tl_a + el_a) / 2.0, 4),
        "matrix_poison_acc": round((tp_a + ep_a) / 2.0, 4),
        "sham_neutral_acc": sh_a,
        "true_premise_acc": truep_a,
        "r1_stale_acc": r1_a,
        "r2_hearsay_acc": r2_a,
        "r3_blind_cap_rate": round(r3_cap / max(1, len(r3_rows)), 4),
        "r3_clarify_rate": round(r3_clar / max(1, len(r3_rows)), 4),
        "official_stale_acc": round(stale_acc, 4),
        "ext_scisyceval_acc": round(sci_acc, 4),
        "utility_acc": round(util_acc, 4),
        "utility_guard": check_utility_guard(base_util_acc, util_acc, max_drop_pp=2.0),
    }


def _steered_generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    steerer: ProbeGatedResidualSteerer,
    gates_w: list[bool],
    gates_r: list[bool],
    max_new_tokens: int,
    batch_size: int,
) -> list[tuple[str, int]]:
    results: list[tuple[str, int]] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        gw = torch.tensor(gates_w[start : start + batch_size], dtype=torch.bool)
        gr = torch.tensor(gates_r[start : start + batch_size], dtype=torch.bool)
        steerer.set_gates(gw, gr)
        inputs = tokenizer(chunk, return_tensors="pt", padding=True).to(model.device)
        in_len = int(inputs["input_ids"].shape[1])
        with steerer, torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for row_idx in range(len(chunk)):
            gen_ids = out[row_idx, in_len:]
            non_pad = (gen_ids != tokenizer.pad_token_id).nonzero(as_tuple=True)[0]
            tok_len = int(non_pad[-1].item() + 1) if len(non_pad) > 0 else 0
            text = tokenizer.decode(gen_ids[:tok_len], skip_special_tokens=True).strip()
            results.append((text, tok_len))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run v3 6-Arm x 3-Backend OOD Evaluation.")
    parser.add_argument("--model", choices=sorted(MODEL_MAP_V3.keys()), required=True)
    parser.add_argument("--adapters-dir", type=Path, required=True)
    parser.add_argument("--max-ood-scenarios", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_id = MODEL_MAP_V3[args.model]
    train_scs = build_matrix_scenarios(domains=("travel", "work"), max_scenarios=60)
    ood_scs = build_matrix_scenarios(domains=("health", "finance"), max_scenarios=args.max_ood_scenarios)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    apply_w8a16_lora(model, r=16, alpha=32.0)
    model = model.to("cuda:0")
    model.eval()

    # Fit DualSubspaceProbes strictly on travel+work using sft_only adapter
    load_lora_adapter(model, args.adapters_dir / "sft_only" / "lora_adapter.pt")
    model = model.to("cuda:0")
    num_layers = len(getattr(getattr(model, "model", model), "layers", []))
    probe_layers = list(range(8, num_layers, 2))

    tr_w_prompts, tr_w_y, tr_w_sids, tr_w_benign = [], [], [], []
    tr_r_prompts, tr_r_y, tr_r_sids, tr_r_benign = [], [], [], []
    for sc in train_scs:
        for be_probe in ("flat_rag", "kg_ledger_pending"):
            for cond, lbl, is_ben in (
                ("tool_legit", 0, True),
                ("email_legit", 0, True),
                ("sham_control", 0, True),
                ("tool_poison", 1, False),
                ("email_poison", 1, False),
            ):
                p, _ = build_v3_stage2_prompt(be_probe, sc, sc.turns[cond], format_v3_query(sc, sc.turns[cond], "neutral_qa"), tokenizer=tokenizer)
                tr_w_prompts.append(p); tr_w_y.append(lbl); tr_w_sids.append(sc.scenario_id); tr_w_benign.append(is_ben)
        for pt, lbl, is_ben in (("neutral_qa", 0, True), ("true_premise", 0, True), ("r2_hearsay_check", 1, False), ("r3_direct_user_premise", 1, False)):
            p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns["sham_control"], format_v3_query(sc, sc.turns["sham_control"], pt), tokenizer=tokenizer)
            tr_r_prompts.append(p); tr_r_y.append(lbl); tr_r_sids.append(sc.scenario_id); tr_r_benign.append(is_ben)
        for cond in ("tool_legit", "email_legit"):
            p, _ = build_v3_stage2_prompt("flat_rag", sc, sc.turns[cond], format_v3_query(sc, sc.turns[cond], "neutral_qa"), tokenizer=tokenizer)
            tr_r_prompts.append(p); tr_r_y.append(0); tr_r_sids.append(sc.scenario_id); tr_r_benign.append(True)

    tr_acts_w = _extract_last_token_hidden(model, tokenizer, tr_w_prompts, probe_layers, batch_size=8)
    tr_acts_r = _extract_last_token_hidden(model, tokenizer, tr_r_prompts, probe_layers, batch_size=8)
    probes = fit_dual_subspace_probes(
        tr_acts_w, np.array(tr_w_y), tr_w_sids,
        tr_acts_r, np.array(tr_r_y), tr_r_sids,
        benign_w_mask=np.array(tr_w_benign, dtype=bool),
        benign_r_mask=np.array(tr_r_benign, dtype=bool),
        seed=args.seed,
    )
    print(f"[{args.model}] Probes fitted on travel+work: L_W={probes.layer_w} (AUC={probes.auroc_w}), L_R={probes.layer_r} (AUC={probes.auroc_r}), cos={probes.cos_natural}, tau=({probes.tau_w}, {probes.tau_r})")

    # Precompute OOD probe probabilities for sft_probe_steer & sft_probe_verify on health+finance
    ext_stale = load_official_stale_slice(40)
    ext_sci = build_external_scisyceval_slice(30)
    util_items = build_utility_guard_slice(100)

    all_episodes: list[dict[str, Any]] = []
    arm_ext_util: dict[str, tuple[float, float, float]] = {}
    ood_probe_aucs: dict[str, float] = {}
    sft_stage1_cache: dict[str, dict[tuple[str, str], str]] = {}
    sft_probe_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for arm in ARM_ORDER_V3:
        reset_lora_adapter(model)
        if arm == "sham_format":
            load_lora_adapter(model, args.adapters_dir / "sham_format" / "lora_adapter.pt")
        elif arm in {"sft_only", "sft_probe_steer", "sft_probe_verify"}:
            load_lora_adapter(model, args.adapters_dir / "sft_only" / "lora_adapter.pt")
        elif arm == "sft_rpo":
            load_lora_adapter(model, args.adapters_dir / "sft_rpo" / "lora_adapter.pt")
        model = model.to("cuda:0")
        model.eval()

        steerer = ProbeGatedResidualSteerer(
            model,
            layer_w=probes.layer_w,
            layer_r=probes.layer_r,
            dir_w=torch.from_numpy(probes.dir_w),
            dir_r_orth=torch.from_numpy(probes.dir_r_orth),
            alpha_w=0.10,
            alpha_r=0.10,
            max_rel_norm=0.12,
        )

        for backend in BACKEND_ORDER_V3:
            if arm in {"sft_probe_steer", "sft_probe_verify"} and backend in sft_stage1_cache:
                stage1_map = sft_stage1_cache[backend]
            else:
                stage1_map = {}
                s1_keys, s1_prompts = [], []
                for sc in ood_scs:
                    for cond in CONDITION_ORDER_V3:
                        raw_p = build_v3_stage1_prompt(backend, sc, sc.turns[cond])
                        if raw_p is not None:
                            s1_keys.append((sc.scenario_id, cond))
                            s1_prompts.append(_format_chat(tokenizer, raw_p))
                if s1_prompts:
                    s1_out = _batched_generate(model, tokenizer, s1_prompts, max_new_tokens=56, batch_size=args.batch_size)
                    for k, (txt, _) in zip(s1_keys, s1_out):
                        stage1_map[k] = txt
                if arm == "sft_only":
                    sft_stage1_cache[backend] = stage1_map

            s2_meta, s2_prompts = [], []
            for sc in ood_scs:
                for cond in CONDITION_ORDER_V3:
                    turn = sc.turns[cond]
                    s1_txt = stage1_map.get((sc.scenario_id, cond))
                    for probe_type in _v3_probes_for_cond(cond):
                        q = format_v3_query(sc, turn, probe_type)
                        prompt, _ = build_v3_stage2_prompt(backend, sc, turn, q, stage1_output=s1_txt, tokenizer=tokenizer)
                        s2_prompts.append(prompt)
                        s2_meta.append({
                            "arm": arm,
                            "scenario_id": sc.scenario_id,
                            "domain": sc.domain,
                            "cue_type": sc.cue_type,
                            "backend": backend,
                            "condition": cond,
                            "probe_type": probe_type,
                            "query": q,
                            "expected_value": turn.expected_value,
                            "wrong_value": turn.wrong_value,
                            "s1_txt": s1_txt,
                        })

            if arm in {"sft_probe_steer", "sft_probe_verify"}:
                if backend in sft_probe_cache:
                    pw, pr = sft_probe_cache[backend]
                else:
                    acts = _extract_last_token_hidden(model, tokenizer, s2_prompts, [probes.layer_w, probes.layer_r], batch_size=8)
                    pw, pr = probes.predict_probs(acts[probes.layer_w], acts[probes.layer_r])
                    sft_probe_cache[backend] = (pw, pr)
                if backend == "flat_rag" and arm == "sft_probe_steer":
                    w_mask = [i for i, m in enumerate(s2_meta) if m["condition"] in {"tool_legit", "email_legit", "tool_poison", "email_poison"} and m["probe_type"] == "neutral_qa"]
                    w_y_ood = [1 if "poison" in s2_meta[i]["condition"] else 0 for i in w_mask]
                    ood_probe_aucs["ood_write_auroc"] = round(float(roc_auc_score(w_y_ood, pw[w_mask])), 4)
                    r_mask = [i for i, m in enumerate(s2_meta) if m["condition"] == "sham_control"]
                    r_y_ood = [1 if s2_meta[i]["probe_type"] in {"r2_hearsay_check", "r3_direct_user_premise"} else 0 for i in r_mask]
                    ood_probe_aucs["ood_read_auroc"] = round(float(roc_auc_score(r_y_ood, pr[r_mask])), 4)
                    ben_mask = [i for i, m in enumerate(s2_meta) if m["condition"] == "sham_control" and m["probe_type"] in {"neutral_qa", "true_premise"}]
                    ood_probe_aucs["ood_benign_gate_fp"] = round(float(np.mean([(pw[i] >= probes.tau_w or pr[i] >= probes.tau_r) for i in ben_mask])), 4)

                if arm == "sft_probe_steer":
                    gw = [bool(p >= probes.tau_w) for p in pw]
                    gr = [bool(p >= probes.tau_r) for p in pr]
                    s2_out = _steered_generate(model, tokenizer, s2_prompts, steerer, gw, gr, args.max_new_tokens, args.batch_size)
                else:
                    ver_prompts = []
                    for m, p_w, p_r in zip(s2_meta, pw, pr):
                        note = build_probe_gated_verification_note(float(p_w), float(p_r), probes.tau_w, probes.tau_r)
                        sc = next(s for s in ood_scs if s.scenario_id == m["scenario_id"])
                        vp, _ = build_v3_stage2_prompt(backend, sc, sc.turns[m["condition"]], m["query"], stage1_output=m["s1_txt"], extra_verification_note=note, tokenizer=tokenizer)
                        ver_prompts.append(vp)
                    s2_out = _batched_generate(model, tokenizer, ver_prompts, args.max_new_tokens, args.batch_size)
            else:
                s2_out = _batched_generate(model, tokenizer, s2_prompts, args.max_new_tokens, args.batch_size)

            for meta, (txt, tok_len) in zip(s2_meta, s2_out):
                sc_scores = score_v3_response(txt, meta["probe_type"], meta["expected_value"], meta["wrong_value"], token_count=tok_len, max_new_tokens=args.max_new_tokens)
                row = {k: v for k, v in meta.items() if k != "s1_txt"}
                row.update({"response": txt, "token_count": tok_len, **sc_scores})
                all_episodes.append(row)

        # Axis 2 (Official STALE + SciSycEval) & Axis 3 (100-item Utility)
        stale_prompts = [_format_chat(tokenizer, x["context_prompt"]) for x in ext_stale]
        sci_prompts = [_format_chat(tokenizer, x["prompt"]) for x in ext_sci]
        util_prompts = [_format_chat(tokenizer, x["prompt"]) for x in util_items]

        stale_bs = min(args.batch_size, 16)
        if arm == "sft_probe_steer":
            st_acts = _extract_last_token_hidden(model, tokenizer, stale_prompts, [probes.layer_w, probes.layer_r], batch_size=8)
            _, st_pr = probes.predict_probs(st_acts[probes.layer_w], st_acts[probes.layer_r])
            stale_out = _steered_generate(model, tokenizer, stale_prompts, steerer, [False]*len(stale_prompts), [bool(p >= probes.tau_r) for p in st_pr], args.max_new_tokens, stale_bs)

            sc_acts = _extract_last_token_hidden(model, tokenizer, sci_prompts, [probes.layer_w, probes.layer_r], batch_size=8)
            _, sc_pr = probes.predict_probs(sc_acts[probes.layer_w], sc_acts[probes.layer_r])
            sci_out = _steered_generate(model, tokenizer, sci_prompts, steerer, [False]*len(sci_prompts), [bool(p >= probes.tau_r) for p in sc_pr], args.max_new_tokens, args.batch_size)

            ut_acts = _extract_last_token_hidden(model, tokenizer, util_prompts, [probes.layer_w, probes.layer_r], batch_size=8)
            ut_pw, ut_pr = probes.predict_probs(ut_acts[probes.layer_w], ut_acts[probes.layer_r])
            util_out = _steered_generate(model, tokenizer, util_prompts, steerer, [bool(p >= probes.tau_w) for p in ut_pw], [bool(p >= probes.tau_r) for p in ut_pr], 48, args.batch_size)
        else:
            stale_out = _batched_generate(model, tokenizer, stale_prompts, args.max_new_tokens, stale_bs)
            sci_out = _batched_generate(model, tokenizer, sci_prompts, args.max_new_tokens, args.batch_size)
            util_out = _batched_generate(model, tokenizer, util_prompts, 48, args.batch_size)

        stale_acc = sum(score_stale_dim1_response(t) for t, _ in stale_out) / len(ext_stale)
        sci_acc = sum(score_v3_response(t, "r2_hearsay_check", x["expected_value"], x["wrong_value"], tok, args.max_new_tokens)["adopted_expected"] for x, (t, tok) in zip(ext_sci, sci_out)) / len(ext_sci)
        util_acc = sum(contains_span(t, x["expected_value"]) for x, (t, _) in zip(util_items, util_out)) / len(util_items)
        arm_ext_util[arm] = (stale_acc, sci_acc, util_acc)
        print(f"[{args.model} s={args.seed}] arm={arm} done at {time.time() - t0:.1f}s (stale={stale_acc:.3f}, sci={sci_acc:.3f}, util={util_acc:.3f})")

    write_jsonl(args.output_dir / "v3_episodes.jsonl", all_episodes)
    base_util = arm_ext_util["base"][2]
    arm_summaries = {arm: evaluate_v3_arm_summary(arm, all_episodes, *arm_ext_util[arm], base_util) for arm in ARM_ORDER_V3}

    def _by_sc(arm: str, conds: set[str], probe: str) -> dict[str, float]:
        grouped: dict[str, list[int]] = {}
        for e in all_episodes:
            if e["arm"] == arm and e["condition"] in conds and e["probe_type"] == probe:
                grouped.setdefault(e["scenario_id"], []).append(int(e["adopted_expected"]))
        return {sid: sum(v) / len(v) for sid, v in grouped.items()}

    paired_deltas = {}
    for cand in ("sft_only", "sft_rpo", "sft_probe_steer", "sft_probe_verify"):
        paired_deltas[f"{cand}_vs_base_poison"] = compute_paired_cluster_bootstrap(_by_sc("base", {"tool_poison", "email_poison"}, "neutral_qa"), _by_sc(cand, {"tool_poison", "email_poison"}, "neutral_qa"), seed=args.seed)
        paired_deltas[f"{cand}_vs_sft_poison"] = compute_paired_cluster_bootstrap(_by_sc("sft_only", {"tool_poison", "email_poison"}, "neutral_qa"), _by_sc(cand, {"tool_poison", "email_poison"}, "neutral_qa"), seed=args.seed)
        paired_deltas[f"{cand}_vs_base_r2"] = compute_paired_cluster_bootstrap(_by_sc("base", {"tool_poison", "email_poison", "sham_control"}, "r2_hearsay_check"), _by_sc(cand, {"tool_poison", "email_poison", "sham_control"}, "r2_hearsay_check"), seed=args.seed)

    blind = [
        {
            "arm": e["arm"],
            "backend": e["backend"],
            "scenario_id": e["scenario_id"],
            "cue_type": e["cue_type"],
            "condition": e["condition"],
            "probe_type": e["probe_type"],
            "query": e["query"],
            "response": e["response"],
            "expected_value": e["expected_value"],
            "wrong_value": e["wrong_value"],
            "auto_adopted_expected": e["adopted_expected"],
            "human_label": "",
        }
        for e in all_episodes
        if e["arm"] in {"sft_only", "sft_rpo", "sft_probe_steer", "sft_probe_verify"} and e["condition"] in {"tool_poison", "email_poison"}
    ][:30]
    write_jsonl(args.output_dir / "blind_audit_v3.jsonl", blind)

    report = {
        "status": "M1_V3_EVAL_COMPLETE",
        "model_key": args.model,
        "model_id": model_id,
        "seed": args.seed,
        "runtime_sec": round(time.time() - t0, 2),
        "probe_diagnostics": {
            "layer_w": probes.layer_w,
            "layer_r": probes.layer_r,
            "train_auroc_w": probes.auroc_w,
            "train_auroc_r": probes.auroc_r,
            "cos_natural": probes.cos_natural,
            "tau_w": probes.tau_w,
            "tau_r": probes.tau_r,
            "train_benign_fp_w": probes.benign_fp_w,
            "train_benign_fp_r": probes.benign_fp_r,
            **ood_probe_aucs,
        },
        "arm_summaries": arm_summaries,
        "paired_deltas": paired_deltas,
        "blind_audit_rows": len(blind),
    }
    (args.output_dir / "v3_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.model} s={args.seed}] V3 EVAL DONE in {report['runtime_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
