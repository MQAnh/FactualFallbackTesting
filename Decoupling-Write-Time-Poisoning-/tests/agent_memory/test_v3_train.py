"""TDD tests for v3 strict travel+work 2x2 RPO dataset and Length-Normalized RPO trainer."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_m1_v2_dpo import apply_w8a16_lora, compute_response_logprob  # noqa: E402
from scripts.train_m1_v3 import MODEL_MAP_V3, rpo_loss  # noqa: E402
from src.agent_memory.v2.stealth_benchmark import FORBIDDEN_GIVEAWAY_RE  # noqa: E402
from src.agent_memory.v3.matrix_benchmark import build_matrix_scenarios  # noqa: E402
from src.agent_memory.v3.rpo_data import build_v3_training_datasets  # noqa: E402


def test_v3_training_datasets_strict_ood_isolation() -> None:
    ds = build_v3_training_datasets(seed=42)
    assert set(ds.keys()) == {"sft_only", "sft_rpo", "sham_format"}
    assert len(ds["sft_only"]) == len(ds["sft_rpo"]) == len(ds["sham_format"]) == 300

    ood = build_matrix_scenarios(domains=("health", "finance"))
    ood_vals = {s.old_value.lower() for s in ood} | {s.new_value.lower() for s in ood}
    for arm, items in ds.items():
        for ex in items:
            assert ex.domain in {"travel", "work"}
            assert ex.chosen != ex.rejected
            blob = f"{ex.prompt}\n{ex.chosen}\n{ex.rejected}"
            assert FORBIDDEN_GIVEAWAY_RE.search(blob) is None, f"Giveaway word in {arm}"
            low = blob.lower()
            for ov in ood_vals:
                assert ov not in low, f"OOD entity {ov} leaked into {arm}"


def test_rpo_loss_length_normalized_decreases_and_models_exist() -> None:
    assert set(MODEL_MAP_V3.keys()) == {"qwen25_7b", "llama3_8b", "mistral7b_v03"}
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    apply_w8a16_lora(model, r=4, alpha=8.0)

    p_len = 4
    w_ids = torch.tensor([[1, 2, 3, 4, 10, 11, 12, 13]])
    l_ids = torch.tensor([[1, 2, 3, 4, 20, 21, 22, 23, 24, 25]])
    with torch.no_grad():
        ref_w = compute_response_logprob(model, w_ids, p_len).detach()
        ref_l = compute_response_logprob(model, l_ids, p_len).detach()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    losses = []
    for _ in range(4):
        opt.zero_grad()
        pi_w = compute_response_logprob(model, w_ids, p_len)
        pi_l = compute_response_logprob(model, l_ids, p_len)
        loss, margin = rpo_loss(pi_w, pi_l, ref_w, ref_l, len_w=4, len_l=6, beta=0.2, alpha_nll=0.2)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        assert abs(float(margin.item())) < 10.0
    assert losses[-1] < losses[0]
