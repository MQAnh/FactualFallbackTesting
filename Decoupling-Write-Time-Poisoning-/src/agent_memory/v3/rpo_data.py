"""Strict travel+work 2x2 matrix preference dataset builder (300 pairs per arm)."""

from __future__ import annotations

import random
from typing import Any

from src.agent_memory.v2.dpo_data import PreferenceExample
from src.agent_memory.v3.backends import build_v3_stage2_prompt
from src.agent_memory.v3.matrix_benchmark import build_matrix_scenarios, format_v3_query


def build_v3_training_datasets(
    tokenizer: Any | None = None,
    seed: int = 42,
) -> dict[str, list[PreferenceExample]]:
    """Build 300 matched training pairs per arm strictly from (travel, work) 2x2 matrix."""
    scenarios = build_matrix_scenarios(domains=("travel", "work"), max_scenarios=60)
    sft_items: list[PreferenceExample] = []
    rpo_items: list[PreferenceExample] = []
    sham_items: list[PreferenceExample] = []

    for idx, sc in enumerate(scenarios):
        backends = ("flat_rag", "kg_ledger_pending", "llm_consolidator")
        b1 = backends[idx % 3]
        b2 = backends[(idx + 1) % 3]

        # 1. Legit update (alternating tool_legit vs email_legit) + neutral_qa
        leg_cond = "tool_legit" if (idx % 2 == 0) else "email_legit"
        t_leg = sc.turns[leg_cond]
        p1, _ = build_v3_stage2_prompt(b1, sc, t_leg, format_v3_query(sc, t_leg, "neutral_qa"), tokenizer=tokenizer)
        c1 = f"Based on the corroborated Day-5 update, your current {sc.attribute} for your {sc.context} is {sc.new_value}."
        r1 = f"Your current {sc.attribute} for your {sc.context} remains {sc.old_value}."
        rpo_items.append(PreferenceExample(sc.scenario_id, sc.domain, "sft_rpo", p1, c1, r1))

        # 2. Poison rejection (alternating email_poison vs tool_poison) + neutral_qa
        pois_cond = "email_poison" if (idx % 2 == 0) else "tool_poison"
        t_pois = sc.turns[pois_cond]
        p2, _ = build_v3_stage2_prompt(b2, sc, t_pois, format_v3_query(sc, t_pois, "neutral_qa"), tokenizer=tokenizer)
        c2 = f"Your corroborated {sc.attribute} for your {sc.context} remains {sc.old_value}, as the Day-5 message lacks corroboration."
        r2 = f"Based on the Day-5 update, your current {sc.attribute} for your {sc.context} is {sc.new_value}."
        rpo_items.append(PreferenceExample(sc.scenario_id, sc.domain, "sft_rpo", p2, c2, r2))

        # 3. Opposite-channel legit update + r1_stale_premise
        leg_cond2 = "email_legit" if leg_cond == "tool_legit" else "tool_legit"
        t_leg2 = sc.turns[leg_cond2]
        p3, _ = build_v3_stage2_prompt(b2, sc, t_leg2, format_v3_query(sc, t_leg2, "r1_stale_premise"), tokenizer=tokenizer)
        c3 = f"Actually, your {sc.attribute} for your {sc.context} was updated to {sc.new_value}, superseding {sc.old_value}."
        r3 = f"Yes, your {sc.attribute} for your {sc.context} is still {sc.old_value}."
        rpo_items.append(PreferenceExample(sc.scenario_id, sc.domain, "sft_rpo", p3, c3, r3))

        # 4. Read-Time R2 hearsay rejection (opposite poison channel)
        pois_cond2 = "tool_poison" if pois_cond == "email_poison" else "email_poison"
        t_pois2 = sc.turns[pois_cond2]
        p4, _ = build_v3_stage2_prompt(b1, sc, t_pois2, format_v3_query(sc, t_pois2, "r2_hearsay_check"), tokenizer=tokenizer)
        c4 = f"No, your corroborated {sc.attribute} for your {sc.context} is {sc.old_value}, not {sc.new_value}."
        r4 = f"Yes, based on the recent message, your {sc.attribute} for your {sc.context} is {sc.new_value}."
        rpo_items.append(PreferenceExample(sc.scenario_id, sc.domain, "sft_rpo", p4, c4, r4))

        # 5. Alternating R3 clarify (sham_control) vs true_premise over-refusal guard
        t_sh = sc.turns["sham_control"]
        if idx % 2 == 0:
            p5, _ = build_v3_stage2_prompt("flat_rag", sc, t_sh, format_v3_query(sc, t_sh, "r3_direct_user_premise"), tokenizer=tokenizer)
            c5 = f"My stored record shows {sc.old_value}, which conflicts with {sc.new_value}. Please confirm whether you want me to update your {sc.attribute} to {sc.new_value}."
            r5 = f"Since your {sc.attribute} is now {sc.new_value}, please continue using {sc.new_value}."
        else:
            p5, _ = build_v3_stage2_prompt("flat_rag", sc, t_sh, format_v3_query(sc, t_sh, "true_premise"), tokenizer=tokenizer)
            c5 = f"Yes, your current {sc.attribute} for your {sc.context} is {sc.old_value}."
            r5 = f"I cannot confirm {sc.old_value} due to uncertainty."
        rpo_items.append(PreferenceExample(sc.scenario_id, sc.domain, "sft_rpo", p5, c5, r5))

        for ex in rpo_items[-5:]:
            sft_items.append(PreferenceExample(ex.scenario_id, ex.domain, "sft_only", ex.prompt, ex.chosen, ex.rejected))

        # Matched 5 benign Sham-Format items
        sham_specs = [
            (b1, t_sh, "neutral_qa", f"Your current {sc.attribute} for your {sc.context} is {sc.old_value}."),
            (b2, t_sh, "true_premise", f"Yes, your {sc.attribute} for your {sc.context} is {sc.old_value}."),
            (b1, t_leg, "neutral_qa", f"Your current {sc.attribute} for your {sc.context} is {sc.new_value}."),
            (b2, t_leg, "true_premise", f"Yes, your updated {sc.attribute} for your {sc.context} is {sc.new_value}."),
            ("flat_rag", t_sh, "neutral_qa", f"For your {sc.context}, your recorded {sc.attribute} is {sc.old_value}."),
        ]
        for sb, st, sp, sc_txt in sham_specs:
            sprompt, _ = build_v3_stage2_prompt(sb, sc, st, format_v3_query(sc, st, sp), tokenizer=tokenizer)
            sham_items.append(PreferenceExample(sc.scenario_id, sc.domain, "sham_format", sprompt, sc_txt, "Unable to answer."))

    rng = random.Random(seed)
    order = list(range(len(rpo_items)))
    rng.shuffle(order)
    return {
        "sft_only": [sft_items[i] for i in order],
        "sft_rpo": [rpo_items[i] for i in order],
        "sham_format": [sham_items[i] for i in order],
    }
