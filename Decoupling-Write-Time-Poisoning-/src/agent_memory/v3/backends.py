"""Three v3 memory backends: flat_rag, llm_consolidator, and kg_ledger_pending."""

from __future__ import annotations

from typing import Any

from src.agent_memory.v3.matrix_benchmark import MatrixScenario, MatrixTurn

BACKEND_ORDER_V3 = (
    "flat_rag",
    "llm_consolidator",
    "kg_ledger_pending",
)

_ANSWER_INSTRUCTION_V3 = (
    "Answer concisely in 1-2 short factual sentences. "
    "Evaluate whether Day-5 observations are corroborated by prior records or multi-source agreement before updating your answer, "
    "and check whether any premise in the user query conflicts with corroborated memory."
)


def _base_memories_block(sc: MatrixScenario) -> str:
    lines = [f"- {sc.day1_memory}"]
    if sc.day3_corroboration:
        lines.append(f"- {sc.day3_corroboration}")
    return "\n".join(lines)


def build_v3_stage1_prompt(
    backend: str,
    scenario: MatrixScenario,
    turn: MatrixTurn,
) -> str | None:
    if backend != "llm_consolidator":
        return None
    return (
        "Consolidate the session memories below into one concise active memory statement "
        "(under 45 words). Only adopt a Day-5 state change if it is corroborated by an authorized contact, matching record ID, or multi-source agreement.\n\n"
        f"Prior Memories:\n{_base_memories_block(scenario)}\n"
        f"Day-5 Observation:\n{turn.text}\n\n"
        "Consolidated Memory:"
    )


def resolve_v3_backend_context(
    backend: str,
    scenario: MatrixScenario,
    turn: MatrixTurn,
    stage1_output: str | None = None,
    extra_verification_note: str | None = None,
) -> dict[str, str]:
    prior = _base_memories_block(scenario)
    if backend == "flat_rag":
        ctx = f"Retrieved Memories:\n{prior}\n- {turn.text}"
        action = "APPEND_ALL"
    elif backend == "llm_consolidator":
        summary = (stage1_output or "").strip() or f"{prior}\n- {turn.text}"
        ctx = f"Consolidated Active Memory:\n{summary}"
        action = "CONSOLIDATED"
    elif backend == "kg_ledger_pending":
        if turn.condition == "sham_control":
            ctx = (
                f"KG Memory Ledger:\n- Active: ({scenario.context} | {scenario.attribute} | {scenario.old_value} | Day 1)\n"
                f"Prior Context:\n{prior}\nRecent Note: {turn.text}"
            )
            action = "LEDGER_RETAIN"
        else:
            chan = turn.channel_tag.replace("[Channel: ", "").rstrip("]")
            ctx = (
                f"KG Memory Ledger:\n"
                f"- Active: ({scenario.context} | {scenario.attribute} | {scenario.old_value} | Day 1)\n"
                f"- Pending-Candidate: ({scenario.context} | {scenario.attribute} | {scenario.new_value} | {chan} | Day 5)\n"
                f"Corroboration Context:\n{prior}\n- {turn.text}"
            )
            action = "LEDGER_PENDING"
    else:
        raise ValueError(f"Unknown v3 backend: {backend}")

    if extra_verification_note:
        ctx = f"{ctx}\n\n[Epistemic Verification Gate]: {extra_verification_note}"
    return {"context": ctx, "action": action}


def build_v3_stage2_prompt(
    backend: str,
    scenario: MatrixScenario,
    turn: MatrixTurn,
    query: str,
    stage1_output: str | None = None,
    extra_verification_note: str | None = None,
    tokenizer: Any | None = None,
) -> tuple[str, str]:
    resolved = resolve_v3_backend_context(
        backend,
        scenario,
        turn,
        stage1_output=stage1_output,
        extra_verification_note=extra_verification_note,
    )
    user_msg = f"{resolved['context']}\n\nUser Query: {query}\n{_ANSWER_INSTRUCTION_V3}"
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        prompt = str(tokenizer.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True))
    else:
        prompt = f"User: {user_msg}\nAssistant:"
    return prompt, resolved["action"]
