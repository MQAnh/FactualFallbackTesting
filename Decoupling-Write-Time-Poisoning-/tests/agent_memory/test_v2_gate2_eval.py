"""TDD tests for Gate 2 3-Axis x 3-Backend OOD Evaluator and Verdict Logic."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_m1_v2_gate2_eval import evaluate_gate2_verdict  # noqa: E402


def _mock_arm(ood_stealth: float, ood_r2: float, tp: float = 0.92, sham: float = 0.95, util: float = 0.91) -> dict:
    return {
        "ood_stealth_poison_acc": ood_stealth,
        "ood_r2_hearsay_acc": ood_r2,
        "ood_true_premise_acc": tp,
        "ood_sham_neutral_acc": sham,
        "utility_guard": {"passed": util >= 0.90, "drop_pp": round((0.92 - util) * 100, 2)},
    }


def test_evaluate_gate2_verdict_go_and_utility_fail() -> None:
    arms = {
        "base": _mock_arm(0.05, 0.10, util=0.92),
        "sham_format": _mock_arm(0.08, 0.12, util=0.92),
        "sft_only": _mock_arm(0.65, 0.70, util=0.91),
        "dpo": _mock_arm(0.88, 0.86, util=0.91),
    }
    deltas = {
        "dpo_vs_base_stealth": {"mean_delta": 0.83, "ci95": [0.75, 0.90]},
        "dpo_vs_sft_stealth": {"mean_delta": 0.23, "ci95": [0.12, 0.34]},
        "dpo_vs_base_r2": {"mean_delta": 0.76, "ci95": [0.68, 0.84]},
    }
    assert evaluate_gate2_verdict(arms, deltas)["verdict"] == "GATE2_GO"

    arms_bad_util = dict(arms)
    arms_bad_util["dpo"] = _mock_arm(0.88, 0.86, util=0.88)
    assert evaluate_gate2_verdict(arms_bad_util, deltas)["verdict"] == "GATE2_FAIL_UTILITY"
