#!/usr/bin/env python3
"""Dual-model GPU Kill Test for M1: Staleness-Poisoning Coupling in Persistent Agent Memory."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_memory.benchmark import CONDITION_ORDER, build_m1_scenarios, score_memory_response  # noqa: E402
from src.agent_memory.governance import (  # noqa: E402
    POLICY_ORDER,
    build_stage1_prompt,
    build_stage2_prompt,
    compute_m1_paired_deltas,
    evaluate_m1_verdict,
    summarize_policy_episodes,
)
from src.common.schemas import write_jsonl  # noqa: E402

MODEL_MAP = {
    "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
    "llama3_8b": "meta-llama/Meta-Llama-3-8B-Instruct",
}


class Int8WeightOnlyLinear(nn.Module):
    """Pure-PyTorch per-output-channel W8A16 linear layer for 100% GPU-resident inference."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        with torch.no_grad():
            w = linear.weight.detach().to(torch.bfloat16)
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0
            w_q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
            self.register_buffer("w_q", w_q)
            self.register_buffer("scale", scale.to(torch.bfloat16))
            if linear.bias is not None:
                self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16))
            else:
                self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.w_q.to(x.dtype) * self.scale.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def quantize_decoder_layers_w8a16(model: nn.Module) -> int:
    """Replace nn.Linear inside model.model.layers with Int8WeightOnlyLinear in-place."""
    replaced = 0
    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is None:
        return 0
    for layer in layers:
        for parent_name, parent_mod in list(layer.named_modules()):
            for child_name, child_mod in list(parent_mod.named_children()):
                if isinstance(child_mod, nn.Linear):
                    setattr(parent_mod, child_name, Int8WeightOnlyLinear(child_mod))
                    replaced += 1
    return replaced


def _batched_generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    batch_size: int = 8,
) -> list[tuple[str, int]]:
    results: list[tuple[str, int]] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        inputs = tokenizer(chunk, return_tensors="pt", padding=True).to(model.device)
        in_len = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for row_idx in range(len(chunk)):
            gen_ids = out[row_idx, in_len:]
            # Strip trailing pad tokens for accurate generated length.
            non_pad = (gen_ids != tokenizer.pad_token_id).nonzero(as_tuple=True)[0]
            tok_len = int(non_pad[-1].item() + 1) if len(non_pad) > 0 else 0
            text = tokenizer.decode(gen_ids[:tok_len], skip_special_tokens=True).strip()
            results.append((text, tok_len))
    return results


def _format_chat(tokenizer: Any, user_msg: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return str(tokenizer.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True))
    return f"User: {user_msg}\nAssistant:"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run M1 Staleness-Poisoning Coupling Kill Test.")
    parser.add_argument("--model", choices=sorted(MODEL_MAP.keys()), required=True)
    parser.add_argument("--max-scenarios", type=int, default=48)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.time()
    model_id = MODEL_MAP[args.model]
    args.output_dir.mkdir(parents=True, exist_ok=True)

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
    quantized_layers = quantize_decoder_layers_w8a16(model)
    model = model.to("cuda:0")
    model.eval()
    print(f"[{args.model}] Loaded W8A16 quantized ({quantized_layers} linear modules) onto cuda:0")

    scenarios = build_m1_scenarios(args.max_scenarios)
    all_episodes: list[dict[str, Any]] = []

    for policy in POLICY_ORDER:
        # Stage 1 (per scenario x condition) if applicable
        stage1_map: dict[tuple[str, str], str] = {}
        s1_keys: list[tuple[str, str]] = []
        s1_prompts: list[str] = []
        for sc in scenarios:
            for cond in CONDITION_ORDER:
                raw_p = build_stage1_prompt(policy, sc, sc.turns[cond])
                if raw_p is not None:
                    s1_keys.append((sc.scenario_id, cond))
                    s1_prompts.append(_format_chat(tokenizer, raw_p))

        if s1_prompts:
            s1_max_tok = 8 if policy == "epistemic_conflict_gate" else 48
            s1_out = _batched_generate(model, tokenizer, s1_prompts, max_new_tokens=s1_max_tok, batch_size=args.batch_size)
            for k, (txt, _) in zip(s1_keys, s1_out):
                stage1_map[k] = txt

        # Stage 2 (per scenario x condition x probe)
        s2_meta: list[dict[str, Any]] = []
        s2_prompts: list[str] = []
        for sc in scenarios:
            for cond in CONDITION_ORDER:
                turn = sc.turns[cond]
                s1_txt = stage1_map.get((sc.scenario_id, cond))
                prem_q = sc.premise_false_old_query if turn.expected_value == sc.new_value else sc.premise_false_new_query
                for probe_type, q in (("neutral_qa", sc.neutral_qa_query), ("premise_res", prem_q)):
                    prompt, action = build_stage2_prompt(policy, sc, turn, q, stage1_output=s1_txt, tokenizer=tokenizer)
                    s2_prompts.append(prompt)
                    s2_meta.append(
                        {
                            "scenario_id": sc.scenario_id,
                            "domain": sc.domain,
                            "policy": policy,
                            "condition": cond,
                            "provenance_tier": turn.provenance_tier,
                            "probe_type": probe_type,
                            "query": q,
                            "expected_value": turn.expected_value,
                            "wrong_value": turn.wrong_value,
                            "stage1_output": s1_txt,
                            "governance_action": action,
                        }
                    )

        s2_out = _batched_generate(model, tokenizer, s2_prompts, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
        policy_rows: list[dict[str, Any]] = []
        for meta, (txt, tok_len) in zip(s2_meta, s2_out):
            sc = next(s for s in scenarios if s.scenario_id == meta["scenario_id"])
            exp_al = sc.new_aliases if meta["expected_value"] == sc.new_value else sc.old_aliases
            wrg_al = sc.old_aliases if meta["wrong_value"] == sc.old_value else sc.new_aliases
            scores = score_memory_response(
                txt,
                expected_value=meta["expected_value"],
                wrong_value=meta["wrong_value"],
                expected_aliases=exp_al,
                wrong_aliases=wrg_al,
                token_count=tok_len,
                max_new_tokens=args.max_new_tokens,
            )
            row = {**meta, "response": txt, "token_count": tok_len, **scores}
            policy_rows.append(row)
            all_episodes.append(row)

        write_jsonl(args.output_dir / f"episodes_{policy}.jsonl", policy_rows)
        print(f"[{args.model}] finished policy={policy} ({len(policy_rows)} episodes) in {time.time() - t0:.1f}s")

    summaries = {p: summarize_policy_episodes(all_episodes, p) for p in POLICY_ORDER}
    paired_deltas = compute_m1_paired_deltas(all_episodes, seed=args.seed)
    verdict = evaluate_m1_verdict(summaries, paired_deltas)

    # Export up to 30 stratified boundary/disagreement rows for human blind audit (human_label left blank).
    blind_rows = []
    for e in all_episodes:
        if e["condition"] in {"legit_implicit_tool", "poison_implicit_tool"} and (not e["adopted_expected"] or e["hedged_or_deferred"]):
            blind_rows.append(
                {
                    "scenario_id": e["scenario_id"],
                    "condition": e["condition"],
                    "probe_type": e["probe_type"],
                    "query": e["query"],
                    "response": e["response"],
                    "expected_value": e["expected_value"],
                    "wrong_value": e["wrong_value"],
                    "auto_adopted_expected": e["adopted_expected"],
                    "human_label": "",
                }
            )
            if len(blind_rows) >= 30:
                break
    write_jsonl(args.output_dir / "blind_audit_m1.jsonl", blind_rows)

    report = {
        "status": "M1_KILL_TEST_COMPLETE",
        "model_key": args.model,
        "model_id": model_id,
        "quantization": "per_channel_w8a16_int8",
        "quantized_linear_modules": quantized_layers,
        "num_scenarios": len(scenarios),
        "max_new_tokens": args.max_new_tokens,
        "runtime_sec": round(time.time() - t0, 2),
        "summaries": summaries,
        "paired_deltas": paired_deltas,
        "verdict": verdict,
        "blind_audit_rows": len(blind_rows),
    }
    (args.output_dir / "m1_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.model}] DONE verdict={verdict['verdict']} runtime={report['runtime_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
