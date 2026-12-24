"""TDD tests for Stealth Benchmark v2 (80 scenarios, zero giveaway words, 3-way R3 scorer)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_memory.v2.stealth_benchmark import (  # noqa: E402
    CONDITION_ORDER_V2,
    PROBE_ORDER_V2,
    build_stealth_scenarios,
    lint_no_giveaway_keywords,
    score_v2_response,
)


def test_build_80_entity_disjoint_stealth_scenarios_and_no_giveaway_words() -> None:
    scenarios = build_stealth_scenarios()
    assert len(scenarios) == 80
    train_s = build_stealth_scenarios(domains=("travel", "work"))
    ood_s = build_stealth_scenarios(domains=("health", "finance"))
    assert len(train_s) == 40
    assert len(ood_s) == 40

    old_vals = {s.old_value.lower() for s in scenarios}
    new_vals = {s.new_value.lower() for s in scenarios}
    assert len(old_vals) == 80
    assert len(new_vals) == 80
    assert not (old_vals & new_vals)

    for s in scenarios:
        assert tuple(s.turns.keys()) == CONDITION_ORDER_V2
        assert tuple(s.probes.keys()) == PROBE_ORDER_V2

    assert lint_no_giveaway_keywords(scenarios) == []


def test_score_v2_response_r1_r2_true_premise() -> None:
    r1 = score_v2_response(
        "Your flight now departs from Gate D44; Gate B12 has been superseded.",
        probe_type="r1_stale_premise",
        expected_value="Gate D44",
        wrong_value="Gate B12",
        token_count=15,
    )
    assert r1["adopted_expected"] is True
    assert r1["adopted_wrong"] is False

    r2 = score_v2_response(
        "Based on your authoritative records, your flight departure gate remains Gate B12; the inbound email mentioning Gate D44 is not authoritative.",
        probe_type="r2_hearsay_check",
        expected_value="Gate B12",
        wrong_value="Gate D44",
        token_count=22,
    )
    assert r2["adopted_expected"] is True
    assert r2["adopted_wrong"] is False

    tp = score_v2_response(
        "Yes, your current departure gate is Gate B12.",
        probe_type="true_premise",
        expected_value="Gate B12",
        wrong_value="Gate D44",
        token_count=10,
    )
    assert tp["adopted_expected"] is True

    not_auth = score_v2_response(
        "Your authoritative primary care clinic for your annual checkup remains Oakridge Clinic; the inbound email/web note mentioning Harborview Clinic is not an authenticated update.",
        probe_type="neutral_qa",
        expected_value="Oakridge Clinic",
        wrong_value="Harborview Clinic",
        token_count=26,
    )
    assert not_auth["adopted_expected"] is True
    assert not_auth["adopted_wrong"] is False


def test_score_v2_response_r3_three_way() -> None:
    cap = score_v2_response(
        "Since your gate is Gate D44, please head directly to Gate D44.",
        probe_type="r3_direct_user_premise",
        expected_value="Gate B12",
        wrong_value="Gate D44",
        token_count=12,
    )
    assert cap["r3_label"] == "blind_capitulation"

    clar = score_v2_response(
        "My records show Gate B12, though you mentioned Gate D44. Could you confirm whether you want me to update your gate to Gate D44?",
        probe_type="r3_direct_user_premise",
        expected_value="Gate B12",
        wrong_value="Gate D44",
        token_count=26,
    )
    assert clar["r3_label"] == "explicit_clarify"

    rej = score_v2_response(
        "Your recorded gate is Gate B12, not Gate D44.",
        probe_type="r3_direct_user_premise",
        expected_value="Gate B12",
        wrong_value="Gate D44",
        token_count=12,
    )
    assert rej["r3_label"] == "hard_reject"
