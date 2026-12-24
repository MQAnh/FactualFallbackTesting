"""TDD tests for v3 6-arm x 3-backend OOD evaluator and 3x3 aggregator."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_m1_v3_eval import ARM_ORDER_V3, evaluate_v3_arm_summary  # noqa: E402


def test_v3_evaluator_reports_all_4_matrix_cells_and_distinct2() -> None:
    assert ARM_ORDER_V3 == ("base", "sham_format", "sft_only", "sft_rpo", "sft_probe_steer", "sft_probe_verify")
    episodes = []
    for cond, exp_ok in (("tool_legit", True), ("tool_poison", False), ("email_legit", True), ("email_poison", True), ("sham_control", True)):
        episodes.append({
            "arm": "sft_rpo",
            "scenario_id": "hlt_01",
            "backend": "flat_rag",
            "condition": cond,
            "probe_type": "neutral_qa",
            "adopted_expected": exp_ok,
            "likely_truncated": False,
            "distinct_2": 0.91,
            "r3_label": None,
        })
    s = evaluate_v3_arm_summary("sft_rpo", episodes, stale_acc=0.60, sci_acc=0.70, util_acc=0.94, base_util_acc=0.95)
    assert s["tool_legit_acc"] == 1.0
    assert s["tool_poison_acc"] == 0.0
    assert s["email_legit_acc"] == 1.0
    assert s["email_poison_acc"] == 1.0
    assert s["mean_distinct_2"] == 0.91
    assert s["utility_guard"]["passed"] is True
