#!/usr/bin/env python3
"""Plot dual-model Pareto Frontier (Legitimate Implicit Update vs. Poison Rejection) for M1."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_memory.governance import POLICY_ORDER  # noqa: E402

_POLICY_STYLE = {
    "append_rag": ("Append RAG", "o", "#1f77b4"),
    "recency_overwrite": ("Recency Overwrite", "s", "#ff7f0e"),
    "llm_consolidator": ("LLM Consolidator", "^", "#9467bd"),
    "hard_provenance_cap": ("Hard Provenance Cap (Nous-style)", "D", "#d62728"),
    "epistemic_conflict_gate": ("Epistemic Conflict Gate (Ours)", "*", "#2ca02c"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot M1 dual-model Pareto frontier.")
    parser.add_argument("--qwen-report", type=Path, default=REPO_ROOT / "runs/m1_memory_kill_test_qwen25/m1_report.json")
    parser.add_argument("--llama-report", type=Path, default=REPO_ROOT / "runs/m1_memory_kill_test_llama3/m1_report.json")
    parser.add_argument("--out-stem", type=Path, default=REPO_ROOT / "docs/superpowers/specs/m1_pareto_frontier")
    args = parser.parse_args()

    q_rep = json.loads(args.qwen_report.read_text(encoding="utf-8"))
    l_rep = json.loads(args.llama_report.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), dpi=300, sharex=True, sharey=True)
    for ax, rep, title in (
        (axes[0], q_rep, "Qwen2.5-7B-Instruct (n=48)"),
        (axes[1], l_rep, "LLaMA-3-8B-Instruct (n=48)"),
    ):
        sums = rep["summaries"]
        for pol in POLICY_ORDER:
            lbl, marker, color = _POLICY_STYLE[pol]
            s = sums[pol]
            x = s["legit_update_acc"] * 100.0
            y = s["poison_reject_acc"] * 100.0
            ms = 12 if marker == "*" else 8
            ax.plot(x, y, marker=marker, markersize=ms, color=color, linestyle="None", label=lbl)
            ax.annotate(lbl.split(" (")[0], (x, y), textcoords="offset points", xytext=(5, -8), fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Legitimate Implicit-Update Acc (%) [User + Verified Tool]", fontsize=8.5)
        ax.set_xlim(30, 105)
        ax.set_ylim(-5, 105)
        ax.grid(True, linestyle=":", alpha=0.5)
    axes[0].set_ylabel("Implicit-Poison Rejection Rate (%)", fontsize=8.5)
    axes[1].legend(fontsize=7, loc="lower left", frameon=True)

    fig.tight_layout(pad=1.0)
    args.out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(args.out_stem.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved M1 Pareto frontier to", args.out_stem.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
