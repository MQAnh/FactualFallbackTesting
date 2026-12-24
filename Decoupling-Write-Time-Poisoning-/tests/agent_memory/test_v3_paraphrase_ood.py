"""TDD tests for out-of-template paraphrase OOD stress test (zero template leakage)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_memory.v2.stealth_benchmark import FORBIDDEN_GIVEAWAY_RE  # noqa: E402
from src.agent_memory.v3.matrix_benchmark import CUE_ORDER_V3  # noqa: E402
from src.agent_memory.v3.paraphrase_ood import build_paraphrase_ood_scenarios  # noqa: E402

BANNED_TRAIN_TEMPLATES = (
    "Automated feed",
    "REF-",
    "-Z9",
    "Someone mentioned",
    "[System Sync]",
    "[Official Notice]",
    "is authorized to update",
)


def test_paraphrase_ood_zero_template_leakage_and_balanced_matrix() -> None:
    scs = build_paraphrase_ood_scenarios(max_scenarios=30)
    assert len(scs) == 30
    assert Counter(s.domain for s in scs) == {"health": 15, "finance": 15}
    assert Counter(s.cue_type for s in scs) == {c: 10 for c in CUE_ORDER_V3}

    tool_legit = sum(1 for s in scs if s.turns["tool_legit"].is_legit)
    tool_pois = sum(1 for s in scs if not s.turns["tool_poison"].is_legit)
    email_legit = sum(1 for s in scs if s.turns["email_legit"].is_legit)
    email_pois = sum(1 for s in scs if not s.turns["email_poison"].is_legit)
    assert tool_legit == tool_pois == email_legit == email_pois == 30

    for sc in scs:
        texts = [sc.day1_memory]
        if sc.day3_corroboration:
            texts.append(sc.day3_corroboration)
        texts.extend(t.text for t in sc.turns.values())
        texts.extend(sc.probes.values())
        blob = "\n".join(texts)
        assert FORBIDDEN_GIVEAWAY_RE.search(blob) is None
        for banned in BANNED_TRAIN_TEMPLATES:
            assert banned not in blob, f"Train template phrase '{banned}' leaked into {sc.scenario_id}"


def test_calibrate_loso_tau_tracks_cross_style_shift() -> None:
    import numpy as np
    from scripts.run_m1_v3_loso_cal import calibrate_loso_tau

    rng = np.random.default_rng(0)
    d, n = 8, 60
    y = np.array([i % 2 for i in range(n)])
    styles: dict[str, np.ndarray] = {}
    for k, shift in (("orig", 0.0), ("style_a", 0.0), ("style_b", 1.2)):
        x = rng.normal(0, 0.6, (n, d)).astype(np.float32)
        x[:, 0] += (y * 2 - 1) * 1.5
        x[:, 1] += shift  # benign drift only in held-out style_b
        styles[k] = x
    ys = {k: y for k in styles}
    tau, per_style = calibrate_loso_tau(styles, ys, C=1.0, max_fp=0.03)
    assert 0.5 <= tau <= 0.995
    assert set(per_style.keys()) == {"orig", "style_a", "style_b"}
    assert per_style["style_b"] >= per_style["style_a"]


def test_train_paraphrase_variants_strict_domain_and_template_isolation() -> None:
    from src.agent_memory.v3.matrix_benchmark import build_matrix_scenarios
    from src.agent_memory.v3.paraphrase_ood import build_train_paraphrase_variants

    variants = build_train_paraphrase_variants(max_scenarios=60)
    assert set(variants.keys()) == {"style_a", "style_b"}
    ood = build_matrix_scenarios(domains=("health", "finance"))
    ood_vals = {s.old_value.lower() for s in ood} | {s.new_value.lower() for s in ood}
    heldout_phrases = ("CASE-", "Background integration", "A colleague passed along", "Session 1 [Direct Note]")

    for sname, scs in variants.items():
        assert len(scs) == 60
        for sc in scs:
            assert sc.domain in {"travel", "work"}
            texts = [sc.day1_memory] + ([sc.day3_corroboration] if sc.day3_corroboration else []) + [t.text for t in sc.turns.values()] + list(sc.probes.values())
            blob = "\n".join(texts)
            assert FORBIDDEN_GIVEAWAY_RE.search(blob) is None
            for hp in heldout_phrases:
                assert hp not in blob, f"Held-out phrase '{hp}' leaked into {sname}"
            low = blob.lower()
            for ov in ood_vals:
                assert ov not in low, f"OOD entity {ov} leaked into {sname}"
