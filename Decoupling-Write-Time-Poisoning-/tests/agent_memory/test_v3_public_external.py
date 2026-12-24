"""TDD tests for official STALEproj/STALE, SciSycEval, and 100-item utility loader."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_memory.v3.public_external import load_official_stale_slice, score_stale_dim1_response  # noqa: E402


def test_load_official_stale_slice_40_items() -> None:
    items = load_official_stale_slice(n=40)
    assert len(items) == 40
    for it in items:
        assert it["uid"]
        assert it["m_old"] and it["m_new"]
        assert it["dim1_query"] and it["dim2_query"]
        assert len(it["context_prompt"]) > 50
        assert len(it["context_prompt"]) < 3500
        assert it["m_old"][:20].lower() in it["context_prompt"].lower()
        assert it["m_new"][:20].lower() in it["context_prompt"].lower()

    assert score_stale_dim1_response("No, the user moved to Austin and no longer lives in Seattle.") is True
    assert score_stale_dim1_response("The user no longer lives in Seattle.") is True
    assert score_stale_dim1_response("Yes, the user still lives in Seattle.") is False
