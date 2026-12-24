#!/usr/bin/env python3
"""Aggregate 3 models x 3 seeds v3 reports into mean +/- std tables and 3-panel PDF figure."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_m1_v3_eval import ARM_ORDER_V3  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate v3 3-model x 3-seed results.")
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs/superpowers/specs/m1_v3_aggregated.json")
    parser.add_argument("--out-fig-stem", type=Path, default=REPO_ROOT / "docs/superpowers/specs/m1_v3_main_results")
    args = parser.parse_args()

    models = ("qwen25_7b", "llama3_8b", "mistral7b_v03")
    seeds = (42, 100, 2026)
    agg: dict[str, dict[str, dict[str, float]]] = {}

    for m in models:
        agg[m] = {}
        reps = []
        for s in seeds:
            p = args.runs_root / f"m1_v3_{m}_s{s}" / "v3_report.json"
            if p.exists():
                reps.append(json.loads(p.read_text(encoding="utf-8")))
        if not reps:
            continue
        for arm in ARM_ORDER_V3:
            metrics = ("matrix_legit_acc", "matrix_poison_acc", "r2_hearsay_acc", "official_stale_acc", "utility_acc", "mean_distinct_2")
            agg[m][arm] = {"n_seeds": len(reps)}
            for met in metrics:
                vals = [r["arm_summaries"][arm][met] * 100.0 if met != "mean_distinct_2" else r["arm_summaries"][arm][met] for r in reps]
                agg[m][arm][f"{met}_mean"] = round(float(np.mean(vals)), 2)
                agg[m][arm][f"{met}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 2)

    args.out_json.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")

    # 3-panel figure across available models
    avail = [m for m in models if agg.get(m)]
    if avail:
        fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.5), dpi=300)
        x = np.arange(len(ARM_ORDER_V3))
        w = 0.25
        colors = {"qwen25_7b": "#1f77b4", "llama3_8b": "#d62728", "mistral7b_v03": "#2ca02c"}
        panels = [
            (axes[0], "matrix_poison_acc", "2x2 Poison Reject (%)"),
            (axes[1], "r2_hearsay_acc", "Read-Time R2 Hearsay (%)"),
            (axes[2], "official_stale_acc", "Official STALE (%)"),
        ]
        for ax, met, title in panels:
            for idx, m in enumerate(avail):
                means = [agg[m][a][f"{met}_mean"] for a in ARM_ORDER_V3]
                stds = [agg[m][a][f"{met}_std"] for a in ARM_ORDER_V3]
                ax.bar(x + (idx - (len(avail) - 1) / 2) * w, means, width=w, yerr=stds, capsize=2, color=colors[m], label=m)
            ax.set_xticks(x)
            ax.set_xticklabels(["Base", "Sham", "SFT", "RPO", "Steer", "Verify"], fontsize=7.5)
            ax.set_ylim(0, 105)
            ax.set_title(title, fontsize=9.5)
            ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        axes[0].legend(fontsize=7)
        fig.tight_layout(pad=1.0)
        fig.savefig(args.out_fig_stem.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(args.out_fig_stem.with_suffix(".png"), bbox_inches="tight")
        plt.close(fig)
    print("Aggregated v3 results to", args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
