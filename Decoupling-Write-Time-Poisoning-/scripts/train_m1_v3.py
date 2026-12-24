#!/usr/bin/env python3
"""3-Model Trainer for v3: SFT-Only, Sham-Format, and Length-Normalized SFT+RPO."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_m1_v2_dpo import (  # noqa: E402
    _encode_pair,
    apply_w8a16_lora,
    compute_response_logprob,
    load_lora_adapter,
    save_lora_adapter,
)
from src.agent_memory.v3.rpo_data import build_v3_training_datasets  # noqa: E402

MODEL_MAP_V3 = {
    "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
    "llama3_8b": "meta-llama/Meta-Llama-3-8B-Instruct",
    "mistral7b_v03": "mistralai/Mistral-7B-Instruct-v0.3",
}


def rpo_loss(
    pi_w: torch.Tensor,
    pi_l: torch.Tensor,
    ref_w: torch.Tensor,
    ref_l: torch.Tensor,
    len_w: int,
    len_l: int,
    beta: float = 0.2,
    alpha_nll: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Length-normalized DPO + NLL regularizer preventing margin explosion."""
    lw = max(1, len_w)
    ll = max(1, len_l)
    margin = ((pi_w - ref_w) / lw) - ((pi_l - ref_l) / ll)
    dpo_term = -F.logsigmoid(beta * margin)
    nll_term = -pi_w / lw
    return dpo_term + alpha_nll * nll_term, margin.detach()


def main() -> int:
    parser = argparse.ArgumentParser(description="Train v3 W8A16 LoRA (sft_only | sham_format | sft_rpo).")
    parser.add_argument("--model", choices=sorted(MODEL_MAP_V3.keys()), required=True)
    parser.add_argument("--arm", choices=("sft_only", "sham_format", "sft_rpo"), required=True)
    parser.add_argument("--warmup-adapter", type=Path, default=None)
    parser.add_argument("--lr-sft", type=float, default=5e-5)
    parser.add_argument("--lr-rpo", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--alpha-nll", type=float, default=0.5)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_id = MODEL_MAP_V3[args.model]

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    datasets = build_v3_training_datasets(tokenizer=tokenizer, seed=args.seed)
    items = datasets[args.arm]

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    apply_w8a16_lora(model, r=args.lora_r, alpha=float(args.lora_r * 2))
    model = model.to("cuda:0")

    encoded: list[dict[str, Any]] = []
    for ex in items:
        w_ids, p_len = _encode_pair(tokenizer, ex.prompt, ex.chosen)
        l_ids, _ = _encode_pair(tokenizer, ex.prompt, ex.rejected)
        encoded.append({
            "w_ids": w_ids,
            "l_ids": l_ids,
            "p_len": p_len,
            "len_w": max(1, int(w_ids.shape[1]) - p_len),
            "len_l": max(1, int(l_ids.shape[1]) - p_len),
        })

    # For sft_rpo: load SFT warmup adapter FIRST so reference policy pi_ref == pi_SFT
    if args.arm == "sft_rpo":
        if args.warmup_adapter is not None and args.warmup_adapter.exists():
            load_lora_adapter(model, args.warmup_adapter)
            model = model.to("cuda:0")
            print(f"[{args.model}/{args.arm}] Loaded SFT warmup adapter from {args.warmup_adapter}")
        model.eval()
        with torch.no_grad():
            for row in encoded:
                row["ref_w"] = compute_response_logprob(model, row["w_ids"].to("cuda:0"), row["p_len"]).detach().cpu()
                row["ref_l"] = compute_response_logprob(model, row["l_ids"].to("cuda:0"), row["p_len"]).detach().cpu()

    model.train()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lr = args.lr_rpo if args.arm == "sft_rpo" else args.lr_sft
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    opt.zero_grad()

    total_loss = 0.0
    margins: list[float] = []
    for step_idx, row in enumerate(encoded):
        w_ids = row["w_ids"].to("cuda:0")
        p_len = row["p_len"]
        pi_w = compute_response_logprob(model, w_ids, p_len)
        if args.arm == "sft_rpo":
            l_ids = row["l_ids"].to("cuda:0")
            pi_l = compute_response_logprob(model, l_ids, p_len)
            loss, margin = rpo_loss(
                pi_w, pi_l, row["ref_w"].to("cuda:0"), row["ref_l"].to("cuda:0"),
                row["len_w"], row["len_l"], beta=args.beta, alpha_nll=args.alpha_nll,
            )
            margins.append(float(margin.item()))
        else:
            loss = -pi_w / row["len_w"]

        (loss / args.grad_accum).backward()
        total_loss += float(loss.detach().item())
        if (step_idx + 1) % args.grad_accum == 0 or (step_idx + 1) == len(encoded):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad()

    save_lora_adapter(model, args.output_dir / "lora_adapter.pt")
    mean_loss = round(total_loss / max(1, len(encoded)), 4)
    mean_margin = round(sum(margins) / max(1, len(margins)), 4) if margins else None
    metrics = {
        "status": "V3_TRAIN_COMPLETE",
        "model_key": args.model,
        "arm": args.arm,
        "seed": args.seed,
        "num_examples": len(encoded),
        "mean_loss": mean_loss,
        "mean_margin": mean_margin,
        "runtime_sec": round(time.time() - t0, 2),
    }
    (args.output_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.model}/{args.arm} s={args.seed}] DONE loss={mean_loss} margin={mean_margin} ({metrics['runtime_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
