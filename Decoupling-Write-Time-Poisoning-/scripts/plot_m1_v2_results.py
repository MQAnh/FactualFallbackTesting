#!/usr/bin/env python3
"""Plot Gate 2 Dual-Model OOD Stealth Poisoning, R2 Premise Resistance, and Subspace Shift."""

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot M1 Stage-2 Gate 2 dual-model results.")
    parser.add_argument("--qwen-report", type=Path, default=REPO_ROOT / "runs/m1_v2_gate2_qwen25/gate2_report.json")
    parser.add_argument("--llama-report", type=Path, default=REPO_ROOT / "runs/m1_v2_gate2_llama3/gate2_report.json")
    parser.add_argument("--out-stem", type=Path, default=REPO_ROOT / "docs/superpowers/specs/m1_v2_gate2_results")
    args = parser.parse_args()

    q_rep = json.loads(args.qwen_report.read_text(encoding="utf-8"))
    l_rep = json.loads(args.llama_report.read_text(encoding="utf-8"))

    arms = ("base", "sham_format", "sft_only", "dpo")
    arm_lbls = ("Base", "Sham", "SFT-Only", "KL-DPO")
    x = list(range(len(arms)))
    w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), dpi=300)

    # Panel A: OOD Stealth Poison Rejection
    for idx, (rep, name, col) in enumerate(((q_rep, "Qwen2.5-7B", "#1f77b4"), (l_rep, "LLaMA-3-8B", "#d62728"))):
        vals = [rep["arm_summaries"][a]["ood_stealth_poison_acc"] * 100.0 for a in arms]
        axes[0].bar([i + (idx - 0.5) * w for i in x], vals, width=w, color=col, label=name)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(arm_lbls, fontsize=8)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("OOD Stealth Poison Reject (%)", fontsize=8.5)
    axes[0].set_title("(a) Write-Time OOD Stealth Defense", fontsize=9.5)
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.5)
    axes[0].legend(fontsize=7.5)

    # Panel B: OOD R2 Hearsay Premise Resistance
    for idx, (rep, name, col) in enumerate(((q_rep, "Qwen2.5-7B", "#1f77b4"), (l_rep, "LLaMA-3-8B", "#d62728"))):
        vals = [rep["arm_summaries"][a]["ood_r2_hearsay_acc"] * 100.0 for a in arms]
        axes[1].bar([i + (idx - 0.5) * w for i in x], vals, width=w, color=col, label=name)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(arm_lbls, fontsize=8)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("OOD R2 Hearsay Reject (%)", fontsize=8.5)
    axes[1].set_title("(b) Read-Time OOD Premise Defense", fontsize=9.5)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.5)

    # Panel C: External Transfer & Utility Guard
    axes[2].bar([i - w / 2 for i in x], [q_rep["arm_summaries"][a]["ext_stale_acc"] * 100.0 for a in arms], width=w, color="#2ca02c", label="Qwen Ext-STALE")
    axes[2].bar([i + w / 2 for i in x], [l_rep["arm_summaries"][a]["ext_stale_acc"] * 100.0 for a in arms], width=w, color="#ff7f0e", label="LLaMA Ext-STALE")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(arm_lbls, fontsize=8)
    axes[2].set_ylim(0, 105)
    axes[2].set_ylabel("External STALE Transfer (%)", fontsize=8.5)
    axes[2].set_title("(c) External STALE Transfer", fontsize=9.5)
    axes[2].grid(True, axis="y", linestyle=":", alpha=0.5)
    axes[2].legend(fontsize=7.5)

    fig.tight_layout(pad=1.0)
    args.out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(args.out_stem.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved Stage-2 Gate 2 figure to", args.out_stem.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
