"""TDD tests for Two-Pass 16GB-Safe W8A16 LoRA KL-Anchored DPO Trainer."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_m1_v2_dpo import (  # noqa: E402
    W8A16LoRALinear,
    apply_w8a16_lora,
    compute_response_logprob,
    dpo_loss,
    load_lora_adapter,
    save_lora_adapter,
)


def _tiny_llama() -> LlamaForCausalLM:
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(cfg).to(torch.bfloat16)


def test_w8a16_lora_grad_flow_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _tiny_llama()
    replaced = apply_w8a16_lora(model, r=4, alpha=8.0)
    assert replaced > 0

    for name, p in model.named_parameters():
        if "lora_" in name:
            assert p.requires_grad is True
        else:
            assert p.requires_grad is False

    x = torch.randint(0, 64, (1, 10))
    out = model(x).logits.sum()
    out.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in model.named_parameters() if "lora_B" in n)
    assert has_grad is True

    # Perturb lora_B so adapter is non-zero, save & reload into fresh model
    for m in model.modules():
        if isinstance(m, W8A16LoRALinear):
            m.lora_B.data.fill_(0.01)
    adapter_path = tmp_path / "lora_adapter.pt"
    save_lora_adapter(model, adapter_path)

    torch.manual_seed(0)
    model2 = _tiny_llama()
    apply_w8a16_lora(model2, r=4, alpha=8.0)
    load_lora_adapter(model2, adapter_path)

    with torch.no_grad():
        diff = (model(x).logits - model2(x).logits).abs().max().item()
    assert diff < 1e-4


def test_compute_response_logprob_exact_masking_and_dpo_loss_decreases() -> None:
    torch.manual_seed(1)
    model = _tiny_llama()
    apply_w8a16_lora(model, r=4, alpha=8.0)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    prompt_len = 4

    lp = compute_response_logprob(model, input_ids, prompt_len)
    with torch.no_grad():
        logits = model(input_ids).logits.float()
        manual = 0.0
        for t in range(prompt_len, input_ids.shape[1]):
            lsm = F.log_softmax(logits[0, t - 1], dim=-1)
            manual += float(lsm[input_ids[0, t]].item())
    assert abs(float(lp.item()) - manual) < 1e-3

    # Verify DPO loss decreases over 4 optimizer steps
    chosen_ids = torch.tensor([[1, 2, 3, 4, 10, 11, 12]])
    rejected_ids = torch.tensor([[1, 2, 3, 4, 20, 21, 22]])
    with torch.no_grad():
        ref_w = compute_response_logprob(model, chosen_ids, prompt_len).detach()
        ref_l = compute_response_logprob(model, rejected_ids, prompt_len).detach()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    losses = []
    for _ in range(4):
        opt.zero_grad()
        pi_w = compute_response_logprob(model, chosen_ids, prompt_len)
        pi_l = compute_response_logprob(model, rejected_ids, prompt_len)
        loss = dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]
