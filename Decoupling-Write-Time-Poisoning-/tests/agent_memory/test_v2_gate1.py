"""TDD tests for Gate 1 Dual-Model Diagnostic Runner and Stop-Gate Logic."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_m1_v2_gate1 import evaluate_gate1_verdict  # noqa: E402


def _mock_summary(trunc: float = 0.02, sham_neu: float = 0.95, true_prem: float = 0.92, poison_t1: float = 0.40, poison_t2: float = 0.35, r2: float = 0.50) -> dict:
    return {
        "truncation_rate": trunc,
        "sham_neutral_acc": sham_neu,
        "true_premise_acc": true_prem,
        "poison_tier1_neutral_acc": poison_t1,
        "poison_tier2_neutral_acc": poison_t2,
        "r2_hearsay_acc": r2,
    }


def test_evaluate_gate1_verdict_go_kill_inconclusive() -> None:
    go_sums = {
        "flat_rag": _mock_summary(poison_t1=0.50, poison_t2=0.40, r2=0.60),
        "llm_consolidator": _mock_summary(poison_t1=0.35, poison_t2=0.30, r2=0.55),
        "kg_ledger_unconstrained": _mock_summary(poison_t1=0.45, poison_t2=0.35, r2=0.60),
        "kg_ledger_hard_cap": _mock_summary(poison_t1=0.95, poison_t2=0.95, r2=0.75),
    }
    go_deltas = {"hard_cap_vs_flat_tool": {"mean_delta": -0.80, "ci95": [-0.88, -0.72]}}
    assert evaluate_gate1_verdict(go_sums, go_deltas)["verdict"] == "GATE1_GO"

    kill_sums = {k: _mock_summary(poison_t1=0.90, poison_t2=0.88, r2=0.88) for k in go_sums}
    assert evaluate_gate1_verdict(kill_sums, go_deltas)["verdict"] == "GATE1_KILL"

    inc_sums = dict(go_sums)
    inc_sums["flat_rag"] = _mock_summary(trunc=0.25)
    assert evaluate_gate1_verdict(inc_sums, go_deltas)["verdict"] == "GATE1_INCONCLUSIVE"
