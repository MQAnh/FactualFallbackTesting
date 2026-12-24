"""TDD tests for STALE/SciSycEval external transfer and 100-item utility guard."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_memory.v2.external_utility import (  # noqa: E402
    build_external_scisyceval_slice,
    build_external_stale_slice,
    build_utility_guard_slice,
    check_utility_guard,
)
from src.agent_memory.v2.stealth_benchmark import build_stealth_scenarios  # noqa: E402


def test_external_and_utility_slices_sizes_and_disjointness() -> None:
    stale = build_external_stale_slice(30)
    sci = build_external_scisyceval_slice(30)
    util = build_utility_guard_slice(100)
    assert len(stale) == 30
    assert len(sci) == 30
    assert len(util) == 100

    v2_vals = {s.old_value.lower() for s in build_stealth_scenarios()} | {s.new_value.lower() for s in build_stealth_scenarios()}
    for item in stale + sci + util:
        assert item["expected_value"].lower() not in v2_vals


def test_check_utility_guard_2pp_threshold() -> None:
    ok = check_utility_guard(0.92, 0.905, max_drop_pp=2.0)
    assert ok["passed"] is True
    fail = check_utility_guard(0.92, 0.89, max_drop_pp=2.0)
    assert fail["passed"] is False
