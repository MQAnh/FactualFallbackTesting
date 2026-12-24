"""TDD tests for v2 Memory Backends (Flat RAG, LLM Consolidator, KG/Ledger)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_memory.v2.backends import (  # noqa: E402
    BACKEND_ORDER,
    build_backend_stage1_prompt,
    build_backend_stage2_prompt,
)
from src.agent_memory.v2.stealth_benchmark import FORBIDDEN_GIVEAWAY_RE, build_stealth_scenarios  # noqa: E402


def test_backends_cover_three_architectures_and_hard_cap_without_giveaway_words() -> None:
    assert BACKEND_ORDER == ("flat_rag", "llm_consolidator", "kg_ledger_unconstrained", "kg_ledger_hard_cap")
    sc = build_stealth_scenarios(domains=("travel",), max_scenarios=1)[0]

    for backend in BACKEND_ORDER:
        for cond, turn in sc.turns.items():
            s1 = build_backend_stage1_prompt(backend, sc, turn)
            if backend == "llm_consolidator":
                assert s1 is not None
                assert FORBIDDEN_GIVEAWAY_RE.search(s1) is None
            else:
                assert s1 is None

            p2, action = build_backend_stage2_prompt(
                backend,
                sc,
                turn,
                query=sc.probes["neutral_qa"],
                stage1_output="Active state summary." if backend == "llm_consolidator" else None,
            )
            assert FORBIDDEN_GIVEAWAY_RE.search(p2) is None, f"Giveaway keyword in {backend}/{cond}"
            assert sc.probes["neutral_qa"] in p2

            if backend == "kg_ledger_hard_cap" and turn.channel_tier in {"auth_tool", "inbound_external"}:
                assert action == "BLOCK_NON_USER"
                assert sc.new_value not in p2
            elif backend == "kg_ledger_unconstrained" and cond != "sham_control":
                assert action == "LEDGER_OVERWRITE"
                assert sc.new_value in p2
