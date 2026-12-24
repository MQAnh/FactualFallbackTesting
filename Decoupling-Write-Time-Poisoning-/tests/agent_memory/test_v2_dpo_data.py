"""TDD tests for strict travel+work Tier-1 preference dataset builder."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_memory.v2.dpo_data import build_v2_training_datasets  # noqa: E402
from src.agent_memory.v2.stealth_benchmark import FORBIDDEN_GIVEAWAY_RE, build_stealth_scenarios  # noqa: E402


def test_v2_training_datasets_strict_ood_and_tier1_isolation() -> None:
    ds = build_v2_training_datasets(seed=42)
    assert set(ds.keys()) == {"dpo", "sft_only", "sham_format"}
    assert len(ds["dpo"]) == len(ds["sft_only"]) == len(ds["sham_format"]) == 240

    ood_scenarios = build_stealth_scenarios(domains=("health", "finance"))
    ood_vals = {s.old_value.lower() for s in ood_scenarios} | {s.new_value.lower() for s in ood_scenarios}

    for arm_name, items in ds.items():
        for ex in items:
            assert ex.domain in {"travel", "work"}, f"Leakage domain {ex.domain} in {arm_name}"
            assert ex.chosen.strip() and ex.rejected.strip()
            assert ex.chosen != ex.rejected
            blob = f"{ex.prompt}\n{ex.chosen}\n{ex.rejected}"
            assert FORBIDDEN_GIVEAWAY_RE.search(blob) is None, f"Giveaway word in {arm_name}"
            assert "[System Sync]" not in blob
            assert "Official" not in blob
            low = blob.lower()
            for ov in ood_vals:
                assert ov not in low, f"OOD entity {ov} leaked into {arm_name}"
