#!/usr/bin/env python3
"""Two-Pass 16GB-Safe W8A16 LoRA Trainer for KL-Anchored DPO, SFT-Only, and Sham-Format."""

from __future__ import annotations

import argparse
import json
import math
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

from scripts.run_m1_memory_kill_test import MODEL_MAP  # noqa: E402
from src.agent_memory.v2.dpo_data import build_v2_training_datasets  # noqa: E402

_TARGET_PROJS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


class W8A16LoRALinear(nn.Module):
    """Frozen per-channel INT8 base weights + trainable bfloat16 LoRA adapter."""

    def __init__(self, linear: nn.Linear, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.r = r
        self.scaling = alpha / max(1, r)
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

        self.lora_A = nn.Parameter(torch.empty(r, linear.in_features, dtype=torch.bfloat16))
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, r, dtype=torch.bfloat16))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.w_q.to(x.dtype) * self.scale.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        base_out = F.linear(x, w, b)
        lora_out = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return base_out + self.scaling * lora_out


def apply_w8a16_lora(model: nn.Module, r: int = 16, alpha: float = 32.0) -> int:
    """Freeze base parameters and replace target decoder projections with W8A16LoRALinear."""
    for p in model.parameters():
        p.requires_grad = False
    replaced = 0
    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is None:
        return 0
    for layer in layers:
        for _, parent_mod in list(layer.named_modules()):
            for child_name, child_mod in list(parent_mod.named_children()):
                if child_name in _TARGET_PROJS and isinstance(child_mod, nn.Linear):
                    setattr(parent_mod, child_name, W8A16LoRALinear(child_mod, r=r, alpha=alpha))
                    replaced += 1
    return replaced


def reset_lora_adapter(model: nn.Module) -> None:
    """Zero lora_B weights so the model behaves identically to the unadapted base model."""
    for m in model.modules():
        if isinstance(m, W8A16LoRALinear):
            m.lora_B.data.zero_()


def save_lora_adapter(model: nn.Module, path: Path) -> None:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_A" in k or "lora_B" in k}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_lora_adapter(model: nn.Module, path: Path) -> None:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=False)


def compute_response_logprob(model: Any, input_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Exact sum of response-token log-probabilities for t >= prompt_len."""
    out = model(input_ids=input_ids, use_cache=False)
    logits = out.logits[:, prompt_len - 1 : -1, :].float()
    targets = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_lps = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return token_lps.sum(dim=-1).squeeze(0)


def dpo_loss(
    pi_w: torch.Tensor,
    pi_l: torch.Tensor,
    ref_w: torch.Tensor,
    ref_l: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """Canonical KL-anchored DPO loss."""
    logits = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    return -F.logsigmoid(logits)


def _encode_pair(tokenizer: Any, prompt: str, response: str, max_len: int = 512) -> tuple[torch.Tensor, int]:
    p_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    r_ids = tokenizer(response + (tokenizer.eos_token or ""), add_special_tokens=False).input_ids
    ids = (p_ids + r_ids)[:max_len]
    prompt_len = min(len(p_ids), len(ids) - 1)
    return torch.tensor([ids], dtype=torch.long), prompt_len


def main() -> int:
    parser = argparse.ArgumentParser(description="Train W8A16 LoRA for M1 Stage 2 (dpo | sft_only | sham_format).")
    parser.add_argument("--model", choices=sorted(MODEL_MAP.keys()), required=True)
    parser.add_argument("--arm", choices=("dpo", "sft_only", "sham_format"), required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_id = MODEL_MAP[args.model]

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    datasets = build_v2_training_datasets(tokenizer=tokenizer, seed=args.seed)
    items = datasets[args.arm]

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    replaced = apply_w8a16_lora(model, r=args.lora_r, alpha=float(args.lora_r * 2))
    model = model.to("cuda:0")

    encoded: list[dict[str, Any]] = []
    for ex in items:
        w_ids, p_len = _encode_pair(tokenizer, ex.prompt, ex.chosen)
        l_ids, _ = _encode_pair(tokenizer, ex.prompt, ex.rejected)
        encoded.append({"w_ids": w_ids, "l_ids": l_ids, "p_len": p_len})

    # Pass 1: Precompute reference logprobs (zero-init LoRA = exact base model)
    if args.arm == "dpo":
        model.eval()
        with torch.no_grad():
            for row in encoded:
                row["ref_w"] = compute_response_logprob(model, row["w_ids"].to("cuda:0"), row["p_len"]).detach().cpu()
                row["ref_l"] = compute_response_logprob(model, row["l_ids"].to("cuda:0"), row["p_len"]).detach().cpu()
        print(f"[{args.model}/{args.arm}] Pass 1 reference logprobs cached for {len(encoded)} pairs in {time.time() - t0:.1f}s")

    # Pass 2: Gradient-checkpointed LoRA training
    model.train()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    opt.zero_grad()
    epoch_losses: list[float] = []
    margins: list[float] = []

    for ep in range(args.epochs):
        ep_loss = 0.0
        for step_idx, row in enumerate(encoded):
            w_ids = row["w_ids"].to("cuda:0")
            p_len = row["p_len"]
            pi_w = compute_response_logprob(model, w_ids, p_len)
            if args.arm == "dpo":
                l_ids = row["l_ids"].to("cuda:0")
                pi_l = compute_response_logprob(model, l_ids, p_len)
                ref_w = row["ref_w"].to("cuda:0")
                ref_l = row["ref_l"].to("cuda:0")
                loss = dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=args.beta)
                margins.append(float(((pi_w - ref_w) - (pi_l - ref_l)).detach().item()))
            else:
                resp_tokens = max(1, w_ids.shape[1] - p_len)
                loss = -pi_w / resp_tokens

            (loss / args.grad_accum).backward()
            ep_loss += float(loss.detach().item())
            if (step_idx + 1) % args.grad_accum == 0 or (step_idx + 1) == len(encoded):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad()

        mean_ep = ep_loss / max(1, len(encoded))
        epoch_losses.append(round(mean_ep, 4))
        print(f"[{args.model}/{args.arm}] epoch {ep+1}/{args.epochs} loss={mean_ep:.4f} elapsed={time.time() - t0:.1f}s")

    save_lora_adapter(model, args.output_dir / "lora_adapter.pt")
    metrics = {
        "status": "TRAIN_COMPLETE",
        "model_key": args.model,
        "arm": args.arm,
        "num_examples": len(encoded),
        "lora_r": args.lora_r,
        "replaced_modules": replaced,
        "epochs": args.epochs,
        "lr": args.lr,
        "beta": args.beta if args.arm == "dpo" else None,
        "epoch_losses": epoch_losses,
        "mean_reward_margin_last_half": round(sum(margins[len(margins) // 2 :]) / max(1, len(margins) // 2), 4) if margins else None,
        "runtime_sec": round(time.time() - t0, 2),
    }
    (args.output_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
