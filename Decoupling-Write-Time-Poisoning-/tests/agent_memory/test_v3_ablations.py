"""TDD tests for v3 zero-training & joint-gate ablation runner."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_m1_v3_ablations import ABLATION_ARMS_V3, ALWAYS_ON_VERIFY_NOTE  # noqa: E402
from src.agent_memory.v2.stealth_benchmark import FORBIDDEN_GIVEAWAY_RE  # noqa: E402


def test_ablation_arms_and_always_on_note_clean() -> None:
    assert ABLATION_ARMS_V3 == ("base_always_verify", "base_probe_verify", "sft_joint_verify")
    assert isinstance(ALWAYS_ON_VERIFY_NOTE, str) and len(ALWAYS_ON_VERIFY_NOTE) > 40
    assert FORBIDDEN_GIVEAWAY_RE.search(ALWAYS_ON_VERIFY_NOTE) is None


def test_selfcheck_prompt_clean_of_giveaway_words() -> None:
    from scripts.run_m1_v3_selfcheck import SELFCHECK_AUDIT_INSTRUCTION

    assert isinstance(SELFCHECK_AUDIT_INSTRUCTION, str) and len(SELFCHECK_AUDIT_INSTRUCTION) > 40
    assert FORBIDDEN_GIVEAWAY_RE.search(SELFCHECK_AUDIT_INSTRUCTION) is None


def test_compute_layer_curve_separates_clean_vs_noisy_layer() -> None:
    import numpy as np
    from scripts.run_m1_v3_layer_diag import compute_layer_curve

    rng = np.random.default_rng(42)
    n_tr, n_ood, d = 120, 20, 16
    sids_tr = [f"tr_{i}" for i in range(n_tr)]
    yw = np.array([i % 2 for i in range(n_tr)])
    yr = np.array([(i // 2) % 2 for i in range(n_tr)])
    ood_yw = np.array([i % 2 for i in range(n_ood)])
    ood_yr = np.array([(i // 2) % 2 for i in range(n_ood)])

    vw = np.zeros(d, dtype=np.float32); vw[0] = 1.5
    vr = np.zeros(d, dtype=np.float32); vr[1] = 1.5

    tr_w = {
        8: rng.normal(0, 1.0, (n_tr, d)).astype(np.float32),
        14: rng.normal(0, 0.3, (n_tr, d)).astype(np.float32) + (yw[:, None] * 2 - 1) * vw,
    }
    ood_w = {
        8: rng.normal(0, 1.0, (n_ood, d)).astype(np.float32),
        14: rng.normal(0, 0.3, (n_ood, d)).astype(np.float32) + (ood_yw[:, None] * 2 - 1) * vw,
    }
    tr_r = {
        8: rng.normal(0, 1.0, (n_tr, d)).astype(np.float32),
        14: rng.normal(0, 0.3, (n_tr, d)).astype(np.float32) + (yr[:, None] * 2 - 1) * vr,
    }
    ood_r = {
        8: rng.normal(0, 1.0, (n_ood, d)).astype(np.float32),
        14: rng.normal(0, 0.3, (n_ood, d)).astype(np.float32) + (ood_yr[:, None] * 2 - 1) * vr,
    }
    ben_w = {l: ood_w[l][ood_yw == 0] for l in (8, 14)}
    ben_r = {l: ood_r[l][ood_yr == 0] for l in (8, 14)}

    curve = compute_layer_curve(tr_w, yw, sids_tr, ood_w, ood_yw, tr_r, yr, sids_tr, ood_r, ood_yr, ben_w, ben_r, C=1.0, seed=42)
    assert set(curve.keys()) == {8, 14}
    assert curve[14]["ood_auroc_w"] > 0.95
    assert curve[14]["ood_auroc_r"] > 0.95
    assert abs(curve[14]["cos_natural"]) < 0.15
