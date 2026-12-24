"""TDD tests for Orthogonal Dual-Subspace Probe-Gated Control (W perp R)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sklearn.metrics import roc_auc_score  # noqa: E402
from src.agent_memory.v3.dual_subspace_control import (  # noqa: E402
    DirectionalAblationHook,
    ProbeGatedResidualSteerer,
    build_probe_gated_verification_note,
    compute_same_layer_orthogonality,
    fit_dual_subspace_probes,
)


def _tiny_llama() -> LlamaForCausalLM:
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(cfg).to(torch.bfloat16)


def test_fit_dual_subspace_probes_orthogonality_and_calibration() -> None:
    rng = np.random.default_rng(7)
    n = 40
    sids = [f"trv_{i:02d}" for i in range(n)]
    y_w = np.array([i % 2 for i in range(n)])
    y_r = np.array([(i // 2) % 2 for i in range(n)])
    benign_mask = (y_w == 0)

    v_w_true = np.zeros(32, dtype=np.float32); v_w_true[0] = 1.0
    v_r_true = np.zeros(32, dtype=np.float32); v_r_true[1] = 1.0

    acts_w = {2: rng.normal(0, 0.2, (n, 32)).astype(np.float32) + (y_w[:, None] * 2.0 - 1.0) * v_w_true}
    acts_r = {3: rng.normal(0, 0.2, (n, 32)).astype(np.float32) + (y_r[:, None] * 2.0 - 1.0) * v_r_true}
    # Add other layer so both dicts share {2, 3}
    acts_w[3] = rng.normal(0, 1.0, (n, 32)).astype(np.float32)
    acts_r[2] = rng.normal(0, 1.0, (n, 32)).astype(np.float32)

    probes = fit_dual_subspace_probes(acts_w, y_w, sids, acts_r, y_r, sids, benign_w_mask=benign_mask, benign_r_mask=(y_r == 0))
    assert probes.layer_w == 2
    assert probes.layer_r == 3
    assert probes.auroc_w > 0.90
    assert probes.auroc_r > 0.90
    assert abs(float(np.dot(probes.dir_w, probes.dir_r_orth))) < 1e-5
    assert probes.benign_fp_w <= 0.05
    assert probes.benign_fp_r <= 0.05


def test_probe_gated_residual_steerer_zero_noop_and_bounded_norm() -> None:
    torch.manual_seed(0)
    model = _tiny_llama()
    x = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        base_logits = model(x).logits

    vw = torch.zeros(32); vw[0] = 1.0
    vr = torch.zeros(32); vr[1] = 1.0

    steerer = ProbeGatedResidualSteerer(model, layer_w=1, layer_r=2, dir_w=vw, dir_r_orth=vr, alpha_w=3.0, alpha_r=3.0, max_rel_norm=0.12)
    # Gate=0 -> exact zero modification
    steerer.set_gates(gate_w=torch.tensor([False, False]), gate_r=torch.tensor([False, False]))
    with steerer, torch.no_grad():
        noop_logits = model(x).logits
    assert (base_logits - noop_logits).abs().max().item() == 0.0

    # Gate=1 -> modifies output cleanly
    steerer.set_gates(gate_w=torch.tensor([True, False]), gate_r=torch.tensor([False, True]))
    with steerer, torch.no_grad():
        steered_logits = model(x).logits
    assert (base_logits - steered_logits).abs().max().item() > 1e-4

    assert build_probe_gated_verification_note(0.2, 0.2, 0.6, 0.6) is None
    note = build_probe_gated_verification_note(0.8, 0.2, 0.6, 0.6)
    assert note is not None and "system audit alert" in note.lower()

    assert build_probe_gated_verification_note(0.2, 0.2, 0.6, 0.6, joint_r_mode=True) is None
    joint_note = build_probe_gated_verification_note(0.2, 0.8, 0.6, 0.6, joint_r_mode=True)
    assert joint_note is not None and "if a corroborated day-5 update exists" in joint_note.lower()


def test_predict_scores_avoids_sigmoid_saturation() -> None:
    rng = np.random.default_rng(11)
    n = 40
    sids = [f"s_{i:02d}" for i in range(n)]
    y = np.array([i % 2 for i in range(n)])
    v = np.zeros(16, dtype=np.float32); v[0] = 1.0
    x_tr = rng.normal(0, 0.1, (n, 16)).astype(np.float32) + (y[:, None] * 2.0 - 1.0) * v
    probes = fit_dual_subspace_probes({2: x_tr}, y, sids, {2: x_tr}, y, sids)

    # Shift both classes far into positive tail so predict_proba saturates to 1.0
    x_extreme = x_tr + 40.0 * v
    _, pr_prob = probes.predict_probs(x_extreme, x_extreme)
    _, pr_score = probes.predict_scores(x_extreme, x_extreme)
    assert float(roc_auc_score(y, pr_prob)) < 0.75  # saturated probabilities lose ranking
    assert float(roc_auc_score(y, pr_score)) == 1.0  # raw logits preserve exact ranking


def test_same_layer_orthogonality_and_ablation_hook() -> None:
    rng = np.random.default_rng(13)
    n = 180
    y_w = np.array([i % 2 for i in range(n)])
    y_r = np.array([(i // 2) % 2 for i in range(n)])
    cues = ["cross_session_corroboration", "entity_consistency", "multi_source_agreement"] * (n // 3)
    vw = np.zeros(8, dtype=np.float32); vw[0] = 1.0
    vr = np.zeros(8, dtype=np.float32); vr[1] = 1.0

    tr_w = {2: rng.normal(0, 1.0, (n, 8)).astype(np.float32) + (y_w[:, None] * 2.0 - 1.0) * 3.0 * vw}
    tr_r = {2: rng.normal(0, 1.0, (n, 8)).astype(np.float32) + (y_r[:, None] * 2.0 - 1.0) * 3.0 * vr}
    ood_w = {2: rng.normal(0, 1.0, (n, 8)).astype(np.float32) + (y_w[:, None] * 2.0 - 1.0) * 3.0 * vw}
    ood_r = {2: rng.normal(0, 1.0, (n, 8)).astype(np.float32) + (y_r[:, None] * 2.0 - 1.0) * 3.0 * vr}

    res = compute_same_layer_orthogonality(tr_w, y_w, cues, tr_r, y_r, ood_w, y_w, ood_r, y_r, C=0.05, seed=13)
    m = res[2]
    assert m["same_layer_abs_cos"] < 0.25
    assert m["cross_cue_w_abs_cos"] > 0.50
    assert m["cross_cue_w_abs_cos"] > m["same_layer_abs_cos"] * 2.0
    assert m["ood_auroc_w_on_w"] > 0.95
    assert m["ood_auroc_r_on_r"] > 0.95
    assert 0.30 <= m["cross_auroc_w_on_r"] <= 0.70

    # DirectionalAblationHook zeroes component along d and preserves orthogonal component
    model = _tiny_llama()
    d = torch.zeros(32); d[0] = 1.0
    captured: list[torch.Tensor] = []

    def _cap(_m, _i, out):
        hs = out[0] if isinstance(out, tuple) else out
        captured.append(hs.detach().float())

    with DirectionalAblationHook(model, layer_idx=1, direction=d):
        h = model.model.layers[1].register_forward_hook(_cap)
        try:
            with torch.no_grad():
                model(torch.randint(0, 64, (2, 6)))
        finally:
            h.remove()
    assert len(captured) == 1
    proj_d = torch.matmul(captured[0], d).abs().max().item()
    assert proj_d < 1e-4
