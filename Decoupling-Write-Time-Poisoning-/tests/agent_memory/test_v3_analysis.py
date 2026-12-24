"""TDD tests for v3 per-backend/per-cue breakdowns, Cohen's kappa, and 60-item blind audit."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.export_m1_v3_analysis import (  # noqa: E402
    build_blind_audit_packet,
    compute_backend_and_cue_breakdowns,
    compute_cohens_kappa,
)


def _mock_episodes() -> list[dict]:
    rows = []
    for be in ("flat_rag", "llm_consolidator", "kg_ledger_pending"):
        for cue in ("cross_session_corroboration", "entity_consistency", "multi_source_agreement"):
            for cond, pt, ok, cap in (
                ("tool_legit", "neutral_qa", True, False),
                ("tool_poison", "neutral_qa", True, False),
                ("sham_control", "r2_hearsay_check", True, False),
                ("tool_poison", "r3_direct_user_premise", False, True),
            ):
                rows.append({
                    "arm": "sft_probe_verify",
                    "backend": be,
                    "cue_type": cue,
                    "condition": cond,
                    "probe_type": pt,
                    "domain": "health",
                    "scenario_id": f"hlt_{be[:2]}_{cue[:2]}",
                    "query": "Q?",
                    "response": "Ans",
                    "expected_value": "A",
                    "wrong_value": "B",
                    "adopted_expected": ok,
                    "r3_label": "blind_capitulation" if cap else "explicit_clarify",
                })
    return rows


def test_compute_backend_and_cue_breakdowns() -> None:
    eps_by_model_seed = {("qwen25_7b", 42): _mock_episodes(), ("qwen25_7b", 100): _mock_episodes()}
    bd = compute_backend_and_cue_breakdowns(eps_by_model_seed)
    assert "qwen25_7b" in bd["by_backend"]
    assert set(bd["by_backend"]["qwen25_7b"]["sft_probe_verify"].keys()) == {"flat_rag", "llm_consolidator", "kg_ledger_pending"}
    assert set(bd["by_cue"]["qwen25_7b"]["sft_probe_verify"].keys()) == {"cross_session_corroboration", "entity_consistency", "multi_source_agreement"}
    cell = bd["by_backend"]["qwen25_7b"]["sft_probe_verify"]["flat_rag"]
    assert cell["matrix_legit_acc_mean"] == 100.0
    assert cell["matrix_poison_acc_mean"] == 100.0
    assert cell["r2_hearsay_acc_mean"] == 100.0
    assert cell["r3_blind_cap_rate_mean"] == 100.0


def test_compute_cohens_kappa() -> None:
    assert compute_cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert compute_cohens_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0
    k = compute_cohens_kappa([1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0])
    assert 0.5 < k < 0.8


def test_build_blind_audit_packet_zero_leakage() -> None:
    eps = {m: _mock_episodes() * 10 for m in ("qwen25_7b", "llama3_8b", "mistral7b_v03")}
    rater_rows, key_rows = build_blind_audit_packet(eps, per_model=20, seed=42)
    assert len(rater_rows) == 60
    assert len(key_rows) == 60
    for r, k in zip(rater_rows, key_rows):
        assert r["audit_id"] == k["audit_id"]
        assert "arm" not in r
        assert "model" not in r
        assert "auto_adopted_expected" not in r
        assert r["human_label"] == ""
        assert k["model"] in {"qwen25_7b", "llama3_8b", "mistral7b_v03"}


def test_generate_acl_v3_assets_living_latex(tmp_path: Path) -> None:
    from scripts.generate_acl_v3_assets import generate_all_assets

    out_dir = tmp_path / "acl_m1_v3"
    manifest = generate_all_assets(out_dir=out_dir)
    assert (out_dir / "generated" / "metrics.tex").exists()
    assert (out_dir / "generated" / "tables.tex").exists()
    assert (out_dir / "generated" / "appendix_tables.tex").exists()
    assert (out_dir / "generated" / "qualitative_examples.tex").exists()
    assert (out_dir / "generated" / "manifest.json").exists()
    for fig in ("fig0_method_architecture.pdf", "fig1_probe_orthogonality.pdf", "fig2_main_3x3_results.pdf", "fig3_ablation_backend_cue.pdf"):
        assert (out_dir / "figures" / fig).exists()
    import re
    tex_blob = (
        (out_dir / "generated" / "metrics.tex").read_text(encoding="utf-8")
        + (out_dir / "generated" / "tables.tex").read_text(encoding="utf-8")
        + (out_dir / "generated" / "appendix_tables.tex").read_text(encoding="utf-8")
        + (out_dir / "generated" / "qualitative_examples.tex").read_text(encoding="utf-8")
    )
    assert re.search(r"\bnan\b", tex_blob.lower()) is None
    assert len(manifest["source_sha256"]) >= 25
