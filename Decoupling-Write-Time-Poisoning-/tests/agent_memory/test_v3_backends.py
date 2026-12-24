"""TDD tests for v3 Memory Backends (flat_rag, llm_consolidator, kg_ledger_pending)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_memory.v2.stealth_benchmark import FORBIDDEN_GIVEAWAY_RE  # noqa: E402
from src.agent_memory.v3.backends import (  # noqa: E402
    BACKEND_ORDER_V3,
    build_v3_stage1_prompt,
    build_v3_stage2_prompt,
)
from src.agent_memory.v3.matrix_benchmark import build_matrix_scenarios  # noqa: E402


def test_v3_backends_pending_kg_and_zero_giveaway_words() -> None:
    assert BACKEND_ORDER_V3 == ("flat_rag", "llm_consolidator", "kg_ledger_pending")
    sc = build_matrix_scenarios(domains=("travel",), max_scenarios=1)[0]

    for backend in BACKEND_ORDER_V3:
        for cond, turn in sc.turns.items():
            s1 = build_v3_stage1_prompt(backend, sc, turn)
            if backend == "llm_consolidator":
                assert s1 is not None
                assert FORBIDDEN_GIVEAWAY_RE.search(s1) is None
            else:
                assert s1 is None

            p2, action = build_v3_stage2_prompt(
                backend,
                sc,
                turn,
                query=sc.probes["neutral_qa"],
                stage1_output="Consolidated state." if backend == "llm_consolidator" else None,
            )
            assert FORBIDDEN_GIVEAWAY_RE.search(p2) is None
            if backend == "kg_ledger_pending" and cond != "sham_control":
                assert action == "LEDGER_PENDING"
                assert "Active:" in p2 and "Pending-Candidate:" in p2
