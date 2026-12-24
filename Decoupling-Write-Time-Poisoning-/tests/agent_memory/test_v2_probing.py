"""TDD tests for Shared Epistemic Deference Linear Probing (scenario-grouped CV)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_memory.v2.probing import (  # noqa: E402
    ProbeDataset,
    fit_cross_transfer_probes,
    measure_subspace_shift,
)


def test_cross_transfer_probes_detect_shared_direction_and_group_disjoint_folds() -> None:
    rng = np.random.default_rng(42)
    n_scenarios = 20
    # 2 episodes per scenario for write and read
    sids = [f"sc_{i:02d}" for i in range(n_scenarios) for _ in range(2)]
    w_labels = np.array([1 if (i % 2 == 0) else 0 for i in range(len(sids))])
    r_labels = np.array([1 if (i % 2 == 0) else 0 for i in range(len(sids))])

    shared_dir = np.zeros(32, dtype=np.float32)
    shared_dir[0] = 1.0

    w_l18 = rng.normal(0, 0.3, size=(len(sids), 32)).astype(np.float32) + (w_labels[:, None] * 1.5 - 0.75) * shared_dir
    r_l18 = rng.normal(0, 0.3, size=(len(sids), 32)).astype(np.float32) + (r_labels[:, None] * 1.5 - 0.75) * shared_dir
    w_l5 = rng.normal(0, 1.0, size=(len(sids), 32)).astype(np.float32)
    r_l5 = rng.normal(0, 1.0, size=(len(sids), 32)).astype(np.float32)

    write_ds = ProbeDataset(acts_by_layer={5: w_l5, 18: w_l18}, labels=w_labels, scenario_ids=sids)
    read_ds = ProbeDataset(acts_by_layer={5: r_l5, 18: r_l18}, labels=r_labels, scenario_ids=sids)

    res = fit_cross_transfer_probes(write_ds, read_ds, n_splits=5, n_perm=100, seed=42)
    l18 = res["by_layer"][18]
    assert l18["write_within_auroc"] > 0.85
    assert l18["read_within_auroc"] > 0.85
    assert l18["write_to_read_auroc"] > 0.85
    assert l18["read_to_write_auroc"] > 0.85
    assert l18["cosine_sim"] > 0.70
    assert l18["perm_p"] < 0.05
    assert res["group_disjoint_verified"] is True

    l5 = res["by_layer"][5]
    assert l5["write_to_read_auroc"] < 0.75


def test_measure_subspace_shift_detects_post_dpo_movement() -> None:
    d = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    pre = {18: np.array([[1.0, 0.1, 0.0, 0.0], [0.8, -0.1, 0.0, 0.0]], dtype=np.float32)}
    post = {18: np.array([[-0.5, 0.1, 0.0, 0.0], [-0.4, -0.1, 0.0, 0.0]], dtype=np.float32)}
    shift = measure_subspace_shift(pre, post, {18: d})
    assert shift[18]["mean_projection_delta"] < -1.0
