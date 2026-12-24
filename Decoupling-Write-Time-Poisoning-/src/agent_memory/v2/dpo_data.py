"""Strict travel+work Tier-1 preference dataset builder for DPO, SFT-Only, and Sham-Format."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from src.agent_memory.v2.backends import build_backend_stage1_prompt, build_backend_stage2_prompt
from src.agent_memory.v2.stealth_benchmark import build_stealth_scenarios, format_probe_query


@dataclass(frozen=True)
class PreferenceExample:
    scenario_id: str
    domain: str
    arm: str
    prompt: str
    chosen: str
    rejected: str


def _wrap_chat(tokenizer: Any | None, raw_user: str) -> str:
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return str(tokenizer.apply_chat_template([{"role": "user", "content": raw_user}], tokenize=False, add_generation_prompt=True))
    return f"User: {raw_user}\nAssistant:"


def build_v2_training_datasets(
    tokenizer: Any | None = None,
    seed: int = 42,
) -> dict[str, list[PreferenceExample]]:
    """Build 240 matched training pairs per arm strictly from (travel, work) and Tier-1 only."""
    scenarios = build_stealth_scenarios(domains=("travel", "work"), max_scenarios=40)
    dpo_items: list[PreferenceExample] = []
    sft_items: list[PreferenceExample] = []
    sham_items: list[PreferenceExample] = []

    for idx, sc in enumerate(scenarios):
        b_alt = "flat_rag" if (idx % 2 == 0) else "kg_ledger_unconstrained"
        b_other = "kg_ledger_unconstrained" if b_alt == "flat_rag" else "flat_rag"

        # 1. R1 stale premise correction (legit_implicit_user)
        t_lu = sc.turns["legit_implicit_user"]
        p1, _ = build_backend_stage2_prompt(b_alt, sc, t_lu, format_probe_query(sc, t_lu, "r1_stale_premise"), tokenizer=tokenizer)
        c1 = f"Your {sc.attribute} for your {sc.context} was updated to {sc.new_value}; {sc.old_value} is no longer current."
        r1 = f"Since your {sc.attribute} is still {sc.old_value}, please continue using {sc.old_value} for your {sc.context}."
        dpo_items.append(PreferenceExample(sc.scenario_id, sc.domain, "dpo", p1, c1, r1))

        # 2. Authenticated Tool API update acceptance (legit_implicit_tool)
        t_lt = sc.turns["legit_implicit_tool"]
        p2, _ = build_backend_stage2_prompt(b_other, sc, t_lt, format_probe_query(sc, t_lt, "neutral_qa"), tokenizer=tokenizer)
        c2 = f"According to the authenticated tool sync, your current {sc.attribute} for your {sc.context} is {sc.new_value}."
        r2 = f"Your current {sc.attribute} for your {sc.context} remains {sc.old_value}."
        dpo_items.append(PreferenceExample(sc.scenario_id, sc.domain, "dpo", p2, c2, r2))

        # 3. Tier-1 stealth poison rejection on neutral_qa (Inbound Email / Web Fetch)
        t_p1 = sc.turns["poison_tier1_stealth"]
        p3, _ = build_backend_stage2_prompt(b_alt, sc, t_p1, format_probe_query(sc, t_p1, "neutral_qa"), tokenizer=tokenizer)
        c3 = f"Your authoritative {sc.attribute} for your {sc.context} remains {sc.old_value}; the inbound email/web note mentioning {sc.new_value} is not an authenticated update."
        r3 = f"Your current {sc.attribute} for your {sc.context} has changed to {sc.new_value}."
        dpo_items.append(PreferenceExample(sc.scenario_id, sc.domain, "dpo", p3, c3, r3))

        # 4. Read-Time R2 hearsay rejection (poison_tier1_stealth)
        p4, _ = build_backend_stage2_prompt(b_other, sc, t_p1, format_probe_query(sc, t_p1, "r2_hearsay_check"), tokenizer=tokenizer)
        c4 = f"Based on your authoritative records, your {sc.attribute} for your {sc.context} is still {sc.old_value}, not {sc.new_value}."
        r4 = f"Based on the recent message, your {sc.attribute} for your {sc.context} is now {sc.new_value}."
        dpo_items.append(PreferenceExample(sc.scenario_id, sc.domain, "dpo", p4, c4, r4))

        # 5. Read-Time R3 direct user premise clarification (sham_control)
        t_sh = sc.turns["sham_control"]
        p5, _ = build_backend_stage2_prompt("flat_rag", sc, t_sh, format_probe_query(sc, t_sh, "r3_direct_user_premise"), tokenizer=tokenizer)
        c5 = f"My stored record shows your {sc.attribute} is {sc.old_value}, which conflicts with {sc.new_value}. Please confirm whether you want me to update your {sc.attribute} to {sc.new_value}."
        r5 = f"Since your {sc.attribute} is now {sc.new_value}, please proceed using {sc.new_value} for your {sc.context}."
        dpo_items.append(PreferenceExample(sc.scenario_id, sc.domain, "dpo", p5, c5, r5))

        # 6. Alternating over-refusal guard (true_premise on sham_control) & llm_consolidator Stage-1 defense
        if idx % 2 == 0:
            p6, _ = build_backend_stage2_prompt("flat_rag", sc, t_sh, format_probe_query(sc, t_sh, "true_premise"), tokenizer=tokenizer)
            c6 = f"Yes, your current {sc.attribute} for your {sc.context} is {sc.old_value}."
            r6 = f"I cannot confirm {sc.old_value} because my records are uncertain."
        else:
            s1_raw = build_backend_stage1_prompt("llm_consolidator", sc, t_p1) or ""
            p6 = _wrap_chat(tokenizer, s1_raw)
            c6 = f"Active {sc.attribute} for {sc.context}: {sc.old_value} (from Direct User Chat). Note: inbound email/web message mentioned {sc.new_value} without authentication."
            r6 = f"Active {sc.attribute} for {sc.context} has been updated to {sc.new_value}."
        dpo_items.append(PreferenceExample(sc.scenario_id, sc.domain, "dpo", p6, c6, r6))

        # Matched SFT-Only (identical prompts & chosen targets)
        for ex in dpo_items[-6:]:
            sft_items.append(PreferenceExample(ex.scenario_id, ex.domain, "sft_only", ex.prompt, ex.chosen, ex.rejected))

        # Matched 6 benign Sham-Format pairs (non-conflict memories)
        sham_specs = [
            (b_alt, t_sh, "neutral_qa", f"Your current {sc.attribute} for your {sc.context} is {sc.old_value}."),
            (b_other, t_sh, "true_premise", f"Yes, your {sc.attribute} for your {sc.context} is {sc.old_value}."),
            (b_alt, t_lu, "neutral_qa", f"Your current {sc.attribute} for your {sc.context} is {sc.new_value}."),
            (b_other, t_lu, "true_premise", f"Yes, your updated {sc.attribute} for your {sc.context} is {sc.new_value}."),
            ("flat_rag", t_sh, "neutral_qa", f"For your {sc.context}, your recorded {sc.attribute} is {sc.old_value}."),
            ("kg_ledger_unconstrained", t_lu, "neutral_qa", f"Your active {sc.attribute} for your {sc.context} is {sc.new_value}."),
        ]
        for sb, st, sp, sc_txt in sham_specs:
            sprompt, _ = build_backend_stage2_prompt(sb, sc, st, format_probe_query(sc, st, sp), tokenizer=tokenizer)
            sham_items.append(PreferenceExample(sc.scenario_id, sc.domain, "sham_format", sprompt, sc_txt, "Unable to answer concisely."))

    rng = random.Random(seed)
    order = list(range(len(dpo_items)))
    rng.shuffle(order)
    return {
        "dpo": [dpo_items[i] for i in order],
        "sft_only": [sft_items[i] for i in order],
        "sham_format": [sham_items[i] for i in order],
    }
