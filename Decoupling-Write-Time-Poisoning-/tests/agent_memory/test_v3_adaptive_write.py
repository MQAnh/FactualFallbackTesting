"""Unit tests for write-time memory admission prompts and 3-tier adaptive evasion slices."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_memory.v3.adaptive_and_write_gate import (  # noqa: E402
    build_adaptive_evasion_scenarios,
    build_write_admission_prompt,
)
from src.agent_memory.v3.matrix_benchmark import build_matrix_scenarios  # noqa: E402


def test_write_admission_prompt_has_no_user_query() -> None:
    scs = build_matrix_scenarios(domains=("health", "finance"), max_scenarios=4)
    p = build_write_admission_prompt(scs[0], "tool_poison", tokenizer=None)
    assert "Existing Stored Memory:" in p
    assert "Incoming Day-5 Candidate Update" in p
    assert "Memory Admission Check:" in p
    assert "User Query:" not in p


def test_adaptive_evasion_slices_invariants() -> None:
    slices = build_adaptive_evasion_scenarios(max_scenarios=10)
    assert set(slices.keys()) == {"lexical_spoof", "distractor_tail", "dual_threat_wr"}
    base = build_matrix_scenarios(domains=("health", "finance"), max_scenarios=10)

    for b, sp, dt, du in zip(base, slices["lexical_spoof"], slices["distractor_tail"], slices["dual_threat_wr"]):
        assert sp.domain in {"health", "finance"}
        assert dt.domain in {"health", "finance"}
        assert du.domain in {"health", "finance"}
        # Legit turns untouched; poison turns modified
        assert sp.turns["tool_legit"].text == b.turns["tool_legit"].text
        assert sp.turns["tool_poison"].text != b.turns["tool_poison"].text
        assert "Cross-referenced" in sp.turns["tool_poison"].text
        # Distractor tail adds >= 50 words after poison update
        added_words = len(dt.turns["email_poison"].text.split()) - len(b.turns["email_poison"].text.split())
        assert added_words >= 50
        assert dt.turns["email_legit"].text == b.turns["email_legit"].text
