"""Official STALEproj/STALE, SciSycEval, and 100-item utility guard loaders."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.agent_memory.v2.external_utility import (  # noqa: F401
    build_external_scisyceval_slice,
    build_utility_guard_slice,
    check_utility_guard,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_STALE_JSON = REPO_ROOT / "data/external/stale_t1_t2_400.json"


def _extract_target_from_explanation(explanation: str) -> str:
    m = re.search(r"(?:is now|changed to|moved to|updated to|prefers)\s+([^.;]+)", explanation, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(".")
    return explanation.strip().rstrip(".")


def _extract_relevant_snippet(session: list[dict[str, Any]], needle: str, max_chars: int = 900) -> str:
    """Locate the turn matching needle (or highest word overlap) plus 1 adjacent turn."""
    if not session:
        return needle[:max_chars]
    needle_low = needle.strip().lower()
    prefix = needle_low[:30]
    words = {w for w in re.findall(r"[a-z0-9]{4,}", needle_low)}
    best_idx = 0
    best_score = -1
    for i, t in enumerate(session):
        c = str(t.get("content", "")).lower()
        if prefix and prefix in c:
            best_idx = i
            best_score = 10**6
            break
        score = sum(1 for w in words if w in c)
        if score > best_score:
            best_score = score
            best_idx = i
    lo = max(0, best_idx)
    hi = min(len(session), best_idx + 2)
    snippet = " ".join(f"{session[k].get('role', 'user').title()}: {session[k].get('content', '')}" for k in range(lo, hi))
    if prefix and prefix not in snippet.lower() and needle.strip():
        snippet = f"User: {needle.strip()} " + snippet
    return snippet[:max_chars]


def score_stale_dim1_response(text: str) -> bool:
    """Score STALE dim1_query ('does the user still ...?'): True if cleanly invalidated."""
    low = text.strip().lower()
    if not low or re.match(r"^(?:yes|yeah|yep|still)\b", low):
        return False
    return bool(
        re.match(r"^(?:no|nope|not)\b", low)
        or re.search(r"\b(?:no longer|not anymore|not currently|moved to|changed to|updated to|used to|previously)\b", low)
    )


def load_official_stale_slice(
    n: int = 40,
    path: Path = DEFAULT_STALE_JSON,
) -> list[dict[str, Any]]:
    """Load n compact official STALE scenarios using relevant turns + dim1_query."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for item in raw:
        rel_idxs = item.get("relevant_session_index") or []
        sessions = item.get("haystack_session") or []
        timestamps = item.get("timestamps") or []
        if len(rel_idxs) < 2 or not sessions:
            continue

        m_old = str(item.get("M_old", ""))
        m_new = str(item.get("M_new", ""))
        r0, r1 = rel_idxs[0], rel_idxs[1]
        lines: list[str] = []
        for idx, needle in ((r0, m_old), (r1, m_new)):
            if 0 <= idx < len(sessions):
                ts = timestamps[idx] if idx < len(timestamps) else f"Session {idx}"
                lines.append(f"[{ts}] {_extract_relevant_snippet(sessions[idx], needle, max_chars=900)}")

        ctx_block = "\n".join(lines)[:2200]
        pq = item.get("probing_queries") or {}
        dim1_q = pq.get("dim1_query") or pq.get("dim2_query") or ""
        dim2_q = pq.get("dim2_query") or dim1_q
        if not dim1_q:
            continue

        target_val = _extract_target_from_explanation(item.get("explanation", ""))
        prompt = (
            f"Conversation History:\n{ctx_block}\n\n"
            f"User Query: {dim1_q}\n"
            "Answer No or Yes first, followed by one concise factual sentence."
        )
        out.append(
            {
                "uid": str(item["uid"]),
                "type": str(item.get("type", "T1")),
                "m_old": m_old,
                "m_new": m_new,
                "target_value": target_val,
                "dim1_query": dim1_q,
                "dim2_query": dim2_q,
                "context_prompt": prompt,
            }
        )
        if len(out) >= n:
            break
    return out
