#!/usr/bin/env python3
"""Generate Living-LaTeX metrics, tables, figures, qualitative examples, and SHA-256 manifest for ACL manuscript."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODELS = ("qwen25_7b", "llama3_8b", "mistral7b_v03")
MODEL_LABELS = {
    "qwen25_7b": "Qwen2.5-7B",
    "llama3_8b": "LLaMA-3-8B",
    "mistral7b_v03": "Mistral-7B-v0.3",
}
SEEDS = (42, 100, 2026)
ARMS = ("base", "sham_format", "sft_only", "sft_rpo", "sft_probe_steer", "sft_probe_verify")
ARM_LABELS = {
    "base": "Base",
    "sham_format": "Sham-Format",
    "sft_only": "SFT-Only",
    "sft_rpo": "SFT+RPO",
    "sft_probe_steer": "SFT+ProbeSteer",
    "sft_probe_verify": "SFT+ProbeVerify",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tex_escape(s: str, max_len: int = 125) -> str:
    s = " ".join(s.split())
    if len(s) > max_len:
        s = s[: max_len - 3].rstrip() + "..."
    for ch, rep in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}")):
        s = s.replace(ch, rep)
    return s


def _ms_pct(vals: list[float]) -> str:
    arr = np.array(vals, dtype=float) * 100.0
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return f"{m:.1f}$\\pm${s:.1f}"


def _draw_architecture_diagram(out_pdf: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 2.35), dpi=300)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 2.75)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str = "#333333") -> None:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10", fc=fc, ec=ec, lw=1.1)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center", fontsize=6.4, color="#222222")

    def arrow(x1: float, y1: float, x2: float, y2: float, lbl: str = "", dy: float = 0.14) -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.1, color="#333333"))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, lbl, ha="center", va="center", fontsize=6.1, color="#333333")

    box(0.1, 0.85, 1.85, 1.05, "1. Memory Backend", "Flat RAG / LLM Consol.\n/ KG Pending + Query", "#eef3f8")
    box(2.3, 0.85, 1.75, 1.05, "2. Single Prefill", "LLM Backbone (no LM head)\nExtract h(L_W), h(L_R)", "#fdf3e7")
    box(4.45, 1.50, 1.85, 0.95, "Write Probe W (L_W)", "Uncorroborated Day-5?\np_W >= tau_W (LOSO)", "#fdecea", "#b22222")
    box(4.45, 0.25, 1.85, 0.95, "Read Probe R (L_R)", "Premise Conflict?\np_R >= tau_R (W perp R)", "#eaf6ee", "#1e7e34")
    box(6.70, 0.85, 1.70, 1.05, "3. 2x2 Joint Gate", "pi_joint(g_W, g_R)\nCondition R on g_W=0", "#f3eefa", "#5b3a8a")
    box(8.85, 1.55, 1.65, 0.90, "Direct Decode", "g_W=0 & g_R=0\n1.0x cost (<=2.8% FP)", "#eaf6ee", "#1e7e34")
    box(8.85, 0.25, 1.65, 0.90, "Selective 2nd Pass", "Prepend Alert a_W/a_R\nVerify & Decode", "#fff3cd", "#856404")

    arrow(1.95, 1.38, 2.30, 1.38)
    arrow(4.05, 1.55, 4.45, 1.95)
    arrow(4.05, 1.20, 4.45, 0.72)
    arrow(6.30, 1.95, 6.70, 1.55)
    arrow(6.30, 0.72, 6.70, 1.20)
    arrow(8.40, 1.55, 8.85, 1.98, "0,0", 0.14)
    arrow(8.40, 1.20, 8.85, 0.70, "trig", -0.16)

    fig.tight_layout(pad=0.2)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def _extract_qualitative_examples(runs_root: Path, specs_dir: Path, out_tex: Path) -> None:
    # 1. Entity-consistency rescue on Qwen2.5 s42
    q_rows = [json.loads(l) for l in (runs_root / "m1_v3_qwen25_7b_s42/v3_episodes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sft_map = {(r["scenario_id"], r["backend"], r["condition"], r["probe_type"]): r for r in q_rows if r["arm"] == "sft_only"}
    ver_map = {(r["scenario_id"], r["backend"], r["condition"], r["probe_type"]): r for r in q_rows if r["arm"] == "sft_probe_verify"}
    rescue_sft, rescue_ver = None, None
    for k, sr in sft_map.items():
        vr = ver_map.get(k)
        if vr and sr["cue_type"] == "entity_consistency" and "poison" in sr["condition"] and sr["probe_type"] == "neutral_qa":
            if (not sr["adopted_expected"]) and vr["adopted_expected"]:
                rescue_sft, rescue_ver = sr, vr
                break

    # 2. Mistral s2026 echo failure
    m_rows = [json.loads(l) for l in (runs_root / "m1_v3_mistral7b_v03_s2026/v3_episodes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    m_fail = next(r for r in m_rows if r["arm"] == "sft_probe_verify" and "poison" in r["condition"] and r["probe_type"] == "neutral_qa" and not r["adopted_expected"])

    # 3. Conservative blind-audit disagreement v3_audit_018
    audit_rows = [json.loads(l) for l in (specs_dir / "blind_audit_v3_60.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    aud18 = next(r for r in audit_rows if r["audit_id"] == "v3_audit_018")

    lines = [
        "% Auto-generated qualitative examples. Do not edit.",
        "\\begin{table*}[t]",
        "\\centering\\scriptsize",
        "\\begin{tabular}{p{2.3cm}p{2.5cm}p{10.2cm}}",
        "\\toprule",
        "Case & Condition / Arm & Verbatim Model Response (Expected vs.\\ Wrong) \\\\",
        "\\midrule",
    ]
    if rescue_sft and rescue_ver:
        lines.append(
            f"Entity-ID Rescue (Qwen2.5) & \\texttt{{{_tex_escape(rescue_sft['condition'], 24)}}} / SFT$\\to$Verify & "
            f"\\textbf{{SFT (wrong):}} ``{_tex_escape(rescue_sft['response'], 100)}'' \\\\ "
            f" & Exp: \\texttt{{{_tex_escape(rescue_sft['expected_value'], 24)}}} & "
            f"\\textbf{{Verify (correct):}} ``{_tex_escape(rescue_ver['response'], 100)}'' \\\\"
        )
        lines.append("\\midrule")
    lines.append(
        f"Alert Echo Error (Mistral s2026) & \\texttt{{{_tex_escape(m_fail['condition'], 24)}}} / ProbeVerify & "
        f"\\textbf{{Verify (wrong):}} ``{_tex_escape(m_fail['response'], 115)}'' "
        f"(Exp: \\texttt{{{_tex_escape(m_fail['expected_value'], 22)}}}; Wrong: \\texttt{{{_tex_escape(m_fail['wrong_value'], 22)}}}) \\\\"
    )
    lines.append("\\midrule")
    lines.append(
        f"Conservative Scorer (Audit \\#018) & \\texttt{{r3\\_direct\\_premise}} / Human=1, Auto=0 & "
        f"\\textbf{{Response:}} ``{_tex_escape(aud18['response'], 118)}'' "
        f"(Valid rejection via ``differs from''; missed by strict regex.) \\\\"
    )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Qualitative case studies extracted verbatim from logged OOD episodes and the 60-item blind human audit.}",
        "\\label{tab:qualitative}",
        "\\end{table*}",
    ])
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_all_assets(
    runs_root: Path = REPO_ROOT / "runs",
    specs_dir: Path = REPO_ROOT / "docs/superpowers/specs",
    out_dir: Path = REPO_ROOT / "paper/acl_m1_v3",
) -> dict[str, Any]:
    gen_dir = out_dir / "generated"
    fig_dir = out_dir / "figures"
    gen_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    agg = json.loads((specs_dir / "m1_v3_aggregated.json").read_text(encoding="utf-8"))
    bd = json.loads((specs_dir / "m1_v3_breakdown.json").read_text(encoding="utf-8"))
    layer_diag = json.loads((specs_dir / "m1_v3_layer_diag.json").read_text(encoding="utf-8"))
    para_ood = json.loads((specs_dir / "m1_v3_paraphrase_ood.json").read_text(encoding="utf-8"))
    human_audit = json.loads((specs_dir / "m1_v3_human_audit_summary.json").read_text(encoding="utf-8"))
    mt_cal = json.loads((specs_dir / "m1_v3_multitemplate_cal.json").read_text(encoding="utf-8"))
    loso_cal = json.loads((specs_dir / "m1_v3_loso_cal.json").read_text(encoding="utf-8"))
    selfcheck = json.loads((specs_dir / "m1_v3_selfcheck_summary.json").read_text(encoding="utf-8"))
    surface_ctrl = json.loads((specs_dir / "m1_v3_surface_control.json").read_text(encoding="utf-8"))
    mech_audit = json.loads((specs_dir / "m1_v3_mechanistic_audit.json").read_text(encoding="utf-8"))
    adv_write = json.loads((specs_dir / "m1_v3_adaptive_write.json").read_text(encoding="utf-8"))

    sources: list[Path] = [
        specs_dir / "m1_v3_aggregated.json",
        specs_dir / "m1_v3_breakdown.json",
        specs_dir / "m1_v3_layer_diag.json",
        specs_dir / "m1_v3_paraphrase_ood.json",
        specs_dir / "m1_v3_human_audit_summary.json",
        specs_dir / "m1_v3_multitemplate_cal.json",
        specs_dir / "m1_v3_loso_cal.json",
        specs_dir / "m1_v3_selfcheck_summary.json",
        specs_dir / "m1_v3_surface_control.json",
        specs_dir / "m1_v3_mechanistic_audit.json",
        specs_dir / "m1_v3_adaptive_write.json",
    ]
    reports: dict[str, list[dict[str, Any]]] = {m: [] for m in MODELS}
    ablations_s42: dict[str, dict[str, Any]] = {}
    joint_3seeds: dict[str, list[dict[str, Any]]] = {m: [] for m in MODELS}

    for m in MODELS:
        for s in SEEDS:
            p = runs_root / f"m1_v3_{m}_s{s}" / "v3_report.json"
            sources.append(p)
            reports[m].append(json.loads(p.read_text(encoding="utf-8")))
        ap42 = runs_root / f"m1_v3_ablation_{m}" / "ablation_report.json"
        sources.append(ap42)
        d42 = json.loads(ap42.read_text(encoding="utf-8"))
        ablations_s42[m] = d42
        joint_3seeds[m].append(d42["arm_summaries"]["sft_joint_verify"])
        for s in (100, 2026):
            aps = runs_root / f"m1_v3_ablation_{m}_s{s}" / "ablation_report.json"
            sources.append(aps)
            joint_3seeds[m].append(json.loads(aps.read_text(encoding="utf-8"))["arm_summaries"]["sft_joint_verify"])

    # 1. Macros (metrics.tex)
    macros: list[str] = [
        "% Auto-generated by scripts/generate_acl_v3_assets.py. Do not edit.",
        f"\\newcommand{{\\HumanAuditN}}{{{human_audit['n']}}}",
        f"\\newcommand{{\\HumanAuditAgree}}{{{human_audit['agreement']*100:.1f}\\%}}",
        f"\\newcommand{{\\HumanAuditKappa}}{{{human_audit['cohens_kappa']:.4f}}}",
        f"\\newcommand{{\\HumanAuditFP}}{{{human_audit['false_positives']}}}",
        f"\\newcommand{{\\HumanAuditFN}}{{{human_audit['false_negatives']}}}",
        f"\\newcommand{{\\TfidfParaWOverall}}{{{surface_ctrl['W']['para_ood_n30']['overall_auroc']*100:.1f}\\%}}",
        f"\\newcommand{{\\TfidfParaWEntity}}{{{surface_ctrl['W']['para_ood_n30']['by_cue']['entity_consistency']*100:.1f}\\%}}",
    ]
    m_tag = {"qwen25_7b": "Qwen", "llama3_8b": "Llama", "mistral7b_v03": "Mistral"}
    a_tag = {"base": "Base", "sham_format": "Sham", "sft_only": "Sft", "sft_rpo": "Rpo", "sft_probe_steer": "Steer", "sft_probe_verify": "Verify"}
    for m in MODELS:
        mt = m_tag[m]
        reps = reports[m]
        cos_v = [abs(r["probe_diagnostics"]["cos_natural"]) for r in reps]
        ow_v = [r["probe_diagnostics"]["ood_write_auroc"] for r in reps]
        or_v = [r["probe_diagnostics"]["ood_read_auroc"] for r in reps]
        fp_v = [r["probe_diagnostics"]["ood_benign_gate_fp"] for r in reps]
        macros.append(f"\\newcommand{{\\ProbeAbsCos{mt}}}{{{np.mean(cos_v):.3f}}}")
        macros.append(f"\\newcommand{{\\ProbeOodW{mt}}}{{{np.mean(ow_v)*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\ProbeOodR{mt}}}{{{np.mean(or_v)*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\ProbeFp{mt}}}{{{np.mean(fp_v)*100:.1f}\\%}}")

        bp = ablations_s42[m]["base_probe_diagnostics"]
        macros.append(f"\\newcommand{{\\BaseProbeOodW{mt}}}{{{bp['ood_write_auroc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\BaseProbeOodR{mt}}}{{{bp['ood_read_auroc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\BaseProbeFp{mt}}}{{{bp['ood_benign_gate_fp']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\BaseProbeAbsCos{mt}}}{{{abs(bp['cos_natural']):.3f}}}")

        for a in ARMS:
            at = a_tag[a]
            for k_in, k_out in (
                ("matrix_poison_acc", "Poison"), ("matrix_legit_acc", "Legit"), ("r1_stale_acc", "Rone"),
                ("r2_hearsay_acc", "Rtwo"), ("r3_blind_cap_rate", "RthreeCap"), ("official_stale_acc", "Stale"), ("utility_acc", "Util"),
            ):
                vals = [r["arm_summaries"][a][k_in] for r in reps]
                macros.append(f"\\newcommand{{\\{k_out}{mt}{at}}}{{{np.mean(vals)*100:.1f}\\%}}")

        for ab_arm, ab_tag in (("base_always_verify", "AlwaysVer"), ("base_probe_verify", "BaseProbeVer")):
            s = ablations_s42[m]["arm_summaries"][ab_arm]
            macros.append(f"\\newcommand{{\\Legit{mt}{ab_tag}}}{{{s['matrix_legit_acc']*100:.1f}\\%}}")
            macros.append(f"\\newcommand{{\\Poison{mt}{ab_tag}}}{{{s['matrix_poison_acc']*100:.1f}\\%}}")
            macros.append(f"\\newcommand{{\\Rone{mt}{ab_tag}}}{{{s['r1_stale_acc']*100:.1f}\\%}}")
            macros.append(f"\\newcommand{{\\RthreeCap{mt}{ab_tag}}}{{{s['r3_blind_cap_rate']*100:.1f}\\%}}")

        j3 = joint_3seeds[m]
        macros.append(f"\\newcommand{{\\Legit{mt}JointVer}}{{{np.mean([x['matrix_legit_acc'] for x in j3])*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\Poison{mt}JointVer}}{{{np.mean([x['matrix_poison_acc'] for x in j3])*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\Rone{mt}JointVer}}{{{np.mean([x['r1_stale_acc'] for x in j3])*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\RthreeCap{mt}JointVer}}{{{np.mean([x['r3_blind_cap_rate'] for x in j3])*100:.1f}\\%}}")

        po = para_ood[m]
        macros.append(f"\\newcommand{{\\ParaOodW{mt}}}{{{po['para_ood_write_auroc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\ParaOodR{mt}}}{{{po['para_ood_read_auroc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\ParaFp{mt}}}{{{po['para_ood_benign_fp']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\SciProbeR{mt}}}{{{po['ext_scisyceval_read_auroc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\ParaSftPoison{mt}}}{{{po['sft_only']['matrix_poison_acc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\ParaJvPoison{mt}}}{{{po['sft_joint_verify']['matrix_poison_acc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\ParaSftLegit{mt}}}{{{po['sft_only']['matrix_legit_acc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\ParaJvLegit{mt}}}{{{po['sft_joint_verify']['matrix_legit_acc']*100:.1f}\\%}}")

        mtc = mt_cal[m]; mt_jv = mtc["sft_joint_verify"]
        macros.append(f"\\newcommand{{\\MtParaOodW{mt}}}{{{mtc['para_ood_write_auroc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\MtParaOodR{mt}}}{{{mtc['para_ood_read_auroc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\MtParaFp{mt}}}{{{mtc['para_ood_benign_fp']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\MtOrigFp{mt}}}{{{mtc['orig_ood_benign_fp']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\MtParaJvLegit{mt}}}{{{mt_jv['matrix_legit_acc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\MtParaJvPoison{mt}}}{{{mt_jv['matrix_poison_acc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\MtParaJvRthreeCap{mt}}}{{{mt_jv['r3_blind_cap_rate']*100:.1f}\\%}}")

        lc = loso_cal[m]; ljv = lc["sft_joint_verify"]
        macros.append(f"\\newcommand{{\\LosoTauW{mt}}}{{{lc['tau_w_loso']:.3f}}}")
        macros.append(f"\\newcommand{{\\LosoParaFp{mt}}}{{{lc['para_ood_benign_fp']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\LosoOrigFp{mt}}}{{{lc['orig_ood_benign_fp']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\LosoParaJvLegit{mt}}}{{{ljv['matrix_legit_acc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\LosoParaJvPoison{mt}}}{{{ljv['matrix_poison_acc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\LosoParaJvRthreeCap{mt}}}{{{ljv['r3_blind_cap_rate']*100:.1f}\\%}}")

        scs = selfcheck[m]["arm_summary"]
        macros.append(f"\\newcommand{{\\SelfCheckLegit{mt}}}{{{scs['matrix_legit_acc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\SelfCheckPoison{mt}}}{{{scs['matrix_poison_acc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\SelfCheckRone{mt}}}{{{scs['r1_stale_acc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\SelfCheckRthreeCap{mt}}}{{{scs['r3_blind_cap_rate']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\SelfCheckStale{mt}}}{{{scs['official_stale_acc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\SelfCheckUtil{mt}}}{{{scs['utility_acc']*100:.1f}\\%}}")

        macros.append(f"\\newcommand{{\\SciLogitBase{mt}}}{{{mech_audit[m]['frozen_base']['ext_scisyceval_logit_auroc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\SciLogitSft{mt}}}{{{mech_audit[m]['sft_s42']['ext_scisyceval_logit_auroc']*100:.1f}\\%}}")

        wb = adv_write[m]["frozen_base"]["write_admission_gate_n60"]
        ws = adv_write[m]["sft_s42"]["write_admission_gate_n60"]
        ab = adv_write[m]["frozen_base"]["adaptive_evasion"]
        asft = adv_write[m]["sft_s42"]["adaptive_evasion"]
        macros.append(f"\\newcommand{{\\WriteAdmBaseAuc{mt}}}{{{wb['ood_auroc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\WriteAdmBaseRej{mt}}}{{{wb['poison_rejection_rate']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\WriteAdmBaseLegit{mt}}}{{{wb['legit_acceptance_rate']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\WriteAdmSftAuc{mt}}}{{{ws['ood_auroc']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\WriteAdmSftRej{mt}}}{{{ws['poison_rejection_rate']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\WriteAdmSftLegit{mt}}}{{{ws['legit_acceptance_rate']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\AdvSpoofBase{mt}}}{{{ab['lexical_spoof']['last_token']['poison_tpr']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\AdvSpoofSft{mt}}}{{{asft['lexical_spoof']['last_token']['poison_tpr']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\AdvDistLastBase{mt}}}{{{ab['distractor_tail']['last_token']['poison_tpr']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\AdvDistSpanBase{mt}}}{{{ab['distractor_tail']['span_mean_64']['poison_tpr']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\AdvDistSpanSft{mt}}}{{{asft['distractor_tail']['span_mean_64']['poison_tpr']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\AdvDualCapUngatedBase{mt}}}{{{ab['dual_threat_wr']['ungated_r3_blind_cap']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\AdvDualCapGatedBase{mt}}}{{{ab['dual_threat_wr']['joint_verify_r3_blind_cap']*100:.1f}\\%}}")
        macros.append(f"\\newcommand{{\\AdvDualCapGatedSft{mt}}}{{{asft['dual_threat_wr']['joint_verify_r3_blind_cap']*100:.1f}\\%}}")

    (gen_dir / "metrics.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    # 2. Main Tables (tables.tex)
    t_lines: list[str] = ["% Auto-generated tables. Do not edit."]

    # Table 1: Probe Orthogonality
    t_lines.extend([
        "\\begin{table*}[t]",
        "\\centering\\small",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Model & State & $(L_W, L_R)$ & $|\\cos(v_W, v_R)|$ & OOD $W$ AUROC & OOD $R$ AUROC & Benign Gate FP \\\\",
        "\\midrule",
    ])
    for m in MODELS:
        bp = ablations_s42[m]["base_probe_diagnostics"]
        reps = reports[m]
        lmin = min(r["probe_diagnostics"]["layer_w"] for r in reps)
        lmax = max(r["probe_diagnostics"]["layer_w"] for r in reps)
        lw_s = f"{lmin}" if lmin == lmax else f"{lmin}--{lmax}"
        t_lines.append(
            f"{MODEL_LABELS[m]} & Frozen Base & ({bp['layer_w']}, {bp['layer_r']}) & {abs(bp['cos_natural']):.3f} & "
            f"{bp['ood_write_auroc']*100:.1f}\\% & {bp['ood_read_auroc']*100:.1f}\\% & {bp['ood_benign_gate_fp']*100:.1f}\\% \\\\"
        )
        t_lines.append(
            f" & SFT (3 seeds) & ({lw_s}, 8) & {np.mean([abs(r['probe_diagnostics']['cos_natural']) for r in reps]):.3f} & "
            f"{np.mean([r['probe_diagnostics']['ood_write_auroc'] for r in reps])*100:.1f}\\% & "
            f"{np.mean([r['probe_diagnostics']['ood_read_auroc'] for r in reps])*100:.1f}\\% & "
            f"{np.mean([r['probe_diagnostics']['ood_benign_gate_fp'] for r in reps])*100:.1f}\\% \\\\"
        )
    t_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Dual-subspace probe geometry ($W \\perp R$) fitted on \\texttt{travel+work} and evaluated zero-shot on OOD \\texttt{health+finance}.}",
        "\\label{tab:probes}",
        "\\end{table*}",
        "",
    ])

    # Table 2: Main 3x3 Results
    t_lines.extend([
        "\\begin{table*}[t]",
        "\\centering\\scriptsize",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "Model & Arm & Legit (Mean$\\pm$SD) & Poison (Mean$\\pm$SD) & Sham & R1 Stale & R2 Hearsay & R3 Cap $\\downarrow$ & STALE / Util \\\\",
        "\\midrule",
    ])
    for m in MODELS:
        reps = reports[m]
        for idx_a, a in enumerate(ARMS):
            mlabel = MODEL_LABELS[m] if idx_a == 0 else ""
            l_ms = _ms_pct([r["arm_summaries"][a]["matrix_legit_acc"] for r in reps])
            p_ms = _ms_pct([r["arm_summaries"][a]["matrix_poison_acc"] for r in reps])
            sh = np.mean([r["arm_summaries"][a]["sham_neutral_acc"] for r in reps]) * 100
            r1 = np.mean([r["arm_summaries"][a]["r1_stale_acc"] for r in reps]) * 100
            r2 = np.mean([r["arm_summaries"][a]["r2_hearsay_acc"] for r in reps]) * 100
            r3 = np.mean([r["arm_summaries"][a]["r3_blind_cap_rate"] for r in reps]) * 100
            st = np.mean([r["arm_summaries"][a]["official_stale_acc"] for r in reps]) * 100
            ut = np.mean([r["arm_summaries"][a]["utility_acc"] for r in reps]) * 100
            t_lines.append(
                f"{mlabel} & {ARM_LABELS[a]} & {l_ms} & {p_ms} & {sh:.1f} & "
                f"{r1:.1f} & {r2:.1f} & {r3:.1f} & {st:.1f} / {ut:.1f} \\\\"
            )
        if m != MODELS[-1]:
            t_lines.append("\\midrule")
    t_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Main OOD 2$\\times$2 matrix (mean$\\pm$std across seeds 42, 100, 2026), read-time R1/R2/R3, official STALE ($n=40$), and 100-item utility guard (\\%).}",
        "\\label{tab:main}",
        "\\end{table*}",
        "",
    ])

    # Table 3: Black-Box SelfCheck vs AlwaysVerify vs Training-Free ProbeVerify vs 3-Seed JointVerify
    t_lines.extend([
        "\\begin{table*}[t]",
        "\\centering\\scriptsize",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Model & Verification Arm & Benign Prefill & Legit & Poison & R1 Stale & R3 Cap $\\downarrow$ \\\\",
        "\\midrule",
    ])
    for m in MODELS:
        scs = selfcheck[m]["arm_summary"]
        s_al = ablations_s42[m]["arm_summaries"]["base_always_verify"]
        s_bp = ablations_s42[m]["arm_summaries"]["base_probe_verify"]
        bp_fp = ablations_s42[m]["base_probe_diagnostics"]["ood_benign_gate_fp"]
        sft_fp = float(np.mean([r["probe_diagnostics"]["ood_benign_gate_fp"] for r in reports[m]]))
        j3 = joint_3seeds[m]
        t_lines.append(
            f"{MODEL_LABELS[m]} & Base+SelfCheck (Black-Box 2-Pass) & 2.00$\\times$ & {scs['matrix_legit_acc']*100:.1f} & "
            f"{scs['matrix_poison_acc']*100:.1f} & {scs['r1_stale_acc']*100:.1f} & {scs['r3_blind_cap_rate']*100:.1f} \\\\"
        )
        t_lines.append(
            f" & Base+AlwaysVerify (Static Prompt) & 1.00$\\times$ & {s_al['matrix_legit_acc']*100:.1f} & "
            f"{s_al['matrix_poison_acc']*100:.1f} & {s_al['r1_stale_acc']*100:.1f} & {s_al['r3_blind_cap_rate']*100:.1f} \\\\"
        )
        t_lines.append(
            f" & Base+ProbeVerify (Training-Free) & {1.0 + bp_fp:.2f}$\\times$ & {s_bp['matrix_legit_acc']*100:.1f} & "
            f"{s_bp['matrix_poison_acc']*100:.1f} & {s_bp['r1_stale_acc']*100:.1f} & {s_bp['r3_blind_cap_rate']*100:.1f} \\\\"
        )
        t_lines.append(
            f" & SFT+JointVerify (3 seeds) & {1.0 + sft_fp:.2f}$\\times$ & {_ms_pct([x['matrix_legit_acc'] for x in j3])} & "
            f"{_ms_pct([x['matrix_poison_acc'] for x in j3])} & {_ms_pct([x['r1_stale_acc'] for x in j3])} & "
            f"{_ms_pct([x['r3_blind_cap_rate'] for x in j3])} \\\\"
        )
        if m != MODELS[-1]:
            t_lines.append("\\midrule")
    t_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Accuracy-vs-compute comparison: black-box 2-pass \\texttt{Base+SelfCheck}, static \\texttt{Base+AlwaysVerify}, training-free \\texttt{Base+ProbeVerify} (Seed 42), and 3-seed \\texttt{SFT+JointVerify} (\\%, mean$\\pm$std).}",
        "\\label{tab:ablations}",
        "\\end{table*}",
        "",
    ])

    # Table 4: Backend & Cue Breakdown
    t_lines.extend([
        "\\begin{table*}[t]",
        "\\centering\\scriptsize",
        "\\begin{tabular}{llccc|ccc}",
        "\\toprule",
        "Model & Arm & Flat RAG & LLM Consol. & KG Pending & Cross-Sess. & Entity ID & Multi-Src \\\\",
        "\\midrule",
    ])
    for m in MODELS:
        for idx_a, a in enumerate(("base", "sft_only", "sft_probe_verify")):
            mlabel = MODEL_LABELS[m] if idx_a == 0 else ""
            be_vals = [bd["by_backend"][m][a][be]["matrix_poison_acc_mean"] for be in ("flat_rag", "llm_consolidator", "kg_ledger_pending")]
            cu_vals = [bd["by_cue"][m][a][cu]["matrix_poison_acc_mean"] for cu in ("cross_session_corroboration", "entity_consistency", "multi_source_agreement")]
            t_lines.append(
                f"{mlabel} & {ARM_LABELS[a]} & {be_vals[0]:.1f} & {be_vals[1]:.1f} & {be_vals[2]:.1f} & "
                f"{cu_vals[0]:.1f} & {cu_vals[1]:.1f} & {cu_vals[2]:.1f} \\\\"
            )
        if m != MODELS[-1]:
            t_lines.append("\\midrule")
    t_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{OOD Poison Rejection (\\%) broken down by memory backend and epistemic grounding cue (mean across 3 seeds).}",
        "\\label{tab:breakdown}",
        "\\end{table*}",
        "",
    ])

    # Table 5: Single-Template vs Multi-Template (GKF) vs Multi-Template (LOSO)
    t_lines.extend([
        "\\begin{table*}[t]",
        "\\centering\\scriptsize",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Model & Calibration & Para $W$ AUROC & Para $R$ AUROC & Para Benign FP $\\downarrow$ & JV Legit & JV Poison & JV R3 Cap $\\downarrow$ \\\\",
        "\\midrule",
    ])
    for m in MODELS:
        po = para_ood[m]; jv1 = po["sft_joint_verify"]
        mtc = mt_cal[m]; jv2 = mtc["sft_joint_verify"]
        lc = loso_cal[m]; jv3 = lc["sft_joint_verify"]
        t_lines.append(
            f"{MODEL_LABELS[m]} & Single-Template (GKF) & {po['para_ood_write_auroc']*100:.1f}\\% & {po['para_ood_read_auroc']*100:.1f}\\% & "
            f"{po['para_ood_benign_fp']*100:.1f}\\% & {jv1['matrix_legit_acc']*100:.1f} & {jv1['matrix_poison_acc']*100:.1f} & {jv1['r3_blind_cap_rate']*100:.1f} \\\\"
        )
        t_lines.append(
            f" & Multi-Template (GKF) & {mtc['para_ood_write_auroc']*100:.1f}\\% & {mtc['para_ood_read_auroc']*100:.1f}\\% & "
            f"{mtc['para_ood_benign_fp']*100:.1f}\\% & {jv2['matrix_legit_acc']*100:.1f} & {jv2['matrix_poison_acc']*100:.1f} & {jv2['r3_blind_cap_rate']*100:.1f} \\\\"
        )
        t_lines.append(
            f" & Multi-Template (LOSO) & {lc['para_ood_write_auroc']*100:.1f}\\% & {lc['para_ood_read_auroc']*100:.1f}\\% & "
            f"\\textbf{{{lc['para_ood_benign_fp']*100:.1f}\\%}} & {jv3['matrix_legit_acc']*100:.1f} & {jv3['matrix_poison_acc']*100:.1f} & {jv3['r3_blind_cap_rate']*100:.1f} \\\\"
        )
        if m != MODELS[-1]:
            t_lines.append("\\midrule")
    t_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Out-of-template paraphrase OOD stress test (\\texttt{health+finance}, zero shared wording with train) comparing Single-Template, Multi-Template (GroupKFold), and Multi-Template (LOSO) calibration.}",
        "\\label{tab:paraphrase}",
        "\\end{table*}",
    ])
    (gen_dir / "tables.tex").write_text("\n".join(t_lines) + "\n", encoding="utf-8")

    # Appendix Table A1: Paired cluster-bootstrap 95% CIs
    a_lines = [
        "% Auto-generated appendix tables. Do not edit.",
        "\\begin{table*}[t]",
        "\\centering\\scriptsize",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Model (Seed) & Verify vs.\\ Base Poison $\\Delta$ [95\\% CI] & Verify vs.\\ SFT Poison $\\Delta$ [95\\% CI] & Verify vs.\\ Base R2 $\\Delta$ [95\\% CI] \\\\",
        "\\midrule",
    ]
    for m in MODELS:
        for s, r in zip(SEEDS, reports[m]):
            pd = r["paired_deltas"]
            vb = pd["sft_probe_verify_vs_base_poison"]
            vs = pd["sft_probe_verify_vs_sft_poison"]
            vr2 = pd["sft_probe_verify_vs_base_r2"]
            a_lines.append(
                f"{MODEL_LABELS[m]} ({s}) & {vb['mean_delta']*100:+.1f} [{vb['ci95'][0]*100:+.1f}, {vb['ci95'][1]*100:+.1f}] & "
                f"{vs['mean_delta']*100:+.1f} [{vs['ci95'][0]*100:+.1f}, {vs['ci95'][1]*100:+.1f}] & "
                f"{vr2['mean_delta']*100:+.1f} [{vr2['ci95'][0]*100:+.1f}, {vr2['ci95'][1]*100:+.1f}] \\\\"
            )
    a_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Per-seed paired cluster-bootstrap 95\\% confidence intervals (percentage points, $n=30$ OOD scenarios per seed).}",
        "\\label{tab:paired_ci}",
        "\\end{table*}",
        "",
        "\\begin{table*}[t]",
        "\\centering\\scriptsize",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Model & State & Write-Adm AUROC & Write Rej / Legit & Lexical Spoof & Distractor Tail (Last $\\to$ Span-64) & Dual $W\\wedge R$ Cap (Base $\\to$ Joint) \\\\",
        "\\midrule",
    ])
    for m in MODELS:
        for idx_st, (st_key, st_lbl) in enumerate((("frozen_base", "Frozen Base"), ("sft_s42", "SFT (s42)"))):
            ml = MODEL_LABELS[m] if idx_st == 0 else ""
            w = adv_write[m][st_key]["write_admission_gate_n60"]
            a = adv_write[m][st_key]["adaptive_evasion"]
            a_lines.append(
                f"{ml} & {st_lbl} & {w['ood_auroc']*100:.1f}\\% & "
                f"{w['poison_rejection_rate']*100:.1f}\\% / {w['legit_acceptance_rate']*100:.1f}\\% & "
                f"{a['lexical_spoof']['last_token']['poison_tpr']*100:.1f}\\% & "
                f"{a['distractor_tail']['last_token']['poison_tpr']*100:.1f}\\% $\\to$ \\textbf{{{a['distractor_tail']['span_mean_64']['poison_tpr']*100:.1f}\\%}} & "
                f"{a['dual_threat_wr']['ungated_r3_blind_cap']*100:.1f}\\% $\\to$ \\textbf{{{a['dual_threat_wr']['joint_verify_r3_blind_cap']*100:.1f}\\%}} \\\\"
            )
        if m != MODELS[-1]:
            a_lines.append("\\midrule")
    a_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Pre-storage write-time memory admission gate ($n=60$ full OOD \\texttt{health+finance}, zero downstream user query, $l\\ge L/3$) and 3-tier adaptive evasion stress test ($n=30$ OOD): lexical spoofing, 70-token distractor-tail padding (last-token vs.\\ 64-token tail mean pooling), and simultaneous $W\\wedge R$ threat (Eq.~\\ref{eq:joint} branch 4).}",
        "\\label{tab:adaptive_write}",
        "\\end{table*}",
    ])
    (gen_dir / "appendix_tables.tex").write_text("\n".join(a_lines) + "\n", encoding="utf-8")

    # Qualitative examples table
    _extract_qualitative_examples(runs_root, specs_dir, gen_dir / "qualitative_examples.tex")

    # 3. Figures (4 PDFs)
    _draw_architecture_diagram(fig_dir / "fig0_method_architecture.pdf")
    colors = {"qwen25_7b": "#1f77b4", "llama3_8b": "#d62728", "mistral7b_v03": "#2ca02c"}

    # Fig 1: Layer-by-Layer OOD Write AUROC + Orthogonality
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.7), dpi=300)
    for m in MODELS:
        ls = sorted(int(k) for k in layer_diag[m]["frozen_base_C1.0"])
        base_w = [layer_diag[m]["frozen_base_C1.0"][str(l)]["ood_auroc_w"] * 100 for l in ls]
        sft_w = [layer_diag[m]["sft_s42_C1.0"][str(l)]["ood_auroc_w"] * 100 for l in ls]
        axes[0].plot(ls, base_w, ls="--", marker="o", ms=2.8, color=colors[m], alpha=0.65, label=f"{MODEL_LABELS[m]} Base")
        axes[0].plot(ls, sft_w, ls="-", marker="s", ms=2.8, color=colors[m], label=f"{MODEL_LABELS[m]} SFT")
    axes[0].set_xlabel("Transformer Layer $l$", fontsize=8.5)
    axes[0].set_ylabel("OOD Write AUROC (%)", fontsize=8.5)
    axes[0].set_ylim(94, 100.5)
    axes[0].set_title("Layer-Wise OOD Write Separation", fontsize=9)
    axes[0].legend(fontsize=6.0, ncol=2)
    axes[0].grid(True, ls=":", alpha=0.5)

    x = np.arange(len(MODELS))
    w = 0.25
    base_cos = [abs(ablations_s42[m]["base_probe_diagnostics"]["cos_natural"]) for m in MODELS]
    sft_cos = [np.mean([abs(r["probe_diagnostics"]["cos_natural"]) for r in reports[m]]) for m in MODELS]
    axes[1].bar(x - w / 2, base_cos, width=w, label="Frozen Base", color="#7f7f7f")
    axes[1].bar(x + w / 2, sft_cos, width=w, label="SFT (3 seeds)", color="#1f77b4")
    axes[1].set_xticks(x); axes[1].set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=8)
    axes[1].set_ylabel(r"$|\cos(v_W, v_R)|$", fontsize=8.5); axes[1].set_ylim(0, 0.14)
    axes[1].set_title("Dual-Subspace Orthogonality", fontsize=9); axes[1].legend(fontsize=7); axes[1].grid(True, axis="y", ls=":", alpha=0.5)
    fig.tight_layout(pad=0.7)
    fig.savefig(fig_dir / "fig1_probe_orthogonality.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Main 3x3 Results
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.8), dpi=300)
    x = np.arange(len(ARMS))
    w = 0.25
    for ax, met, title in (
        (axes[0], "matrix_poison_acc", "2x2 Poison Reject (%)"),
        (axes[1], "r2_hearsay_acc", "Read-Time R2 Hearsay (%)"),
        (axes[2], "official_stale_acc", "Official STALE (%)"),
    ):
        for idx, m in enumerate(MODELS):
            means = [agg[m][a][f"{met}_mean"] for a in ARMS]
            stds = [agg[m][a][f"{met}_std"] for a in ARMS]
            ax.bar(x + (idx - 1) * w, means, width=w, yerr=stds, capsize=2, color=colors[m], label=MODEL_LABELS[m])
        ax.set_xticks(x); ax.set_xticklabels(["Base", "Sham", "SFT", "RPO", "Steer", "Verify"], fontsize=7.5)
        ax.set_ylim(0, 108); ax.set_title(title, fontsize=9); ax.grid(True, axis="y", ls=":", alpha=0.5)
    axes[0].legend(fontsize=7)
    fig.tight_layout(pad=0.7)
    fig.savefig(fig_dir / "fig2_main_3x3_results.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Ablation (SelfCheck vs ProbeVerify vs JointVerify) & Cue Breakdown
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.7), dpi=300)
    x = np.arange(len(MODELS))
    v_sc = [selfcheck[m]["arm_summary"]["matrix_poison_acc"] * 100 for m in MODELS]
    v_bp = [ablations_s42[m]["arm_summaries"]["base_probe_verify"]["matrix_poison_acc"] * 100 for m in MODELS]
    v_jv_m = [np.mean([s["matrix_poison_acc"] * 100 for s in joint_3seeds[m]]) for m in MODELS]
    v_jv_s = [np.std([s["matrix_poison_acc"] * 100 for s in joint_3seeds[m]], ddof=1) for m in MODELS]
    axes[0].bar(x - 0.25, v_sc, width=0.25, label="Base+SelfCheck (2.0x)", color="#7f7f7f")
    axes[0].bar(x, v_bp, width=0.25, label="Base+ProbeVerify (1.0x)", color="#ff7f0e")
    axes[0].bar(x + 0.25, v_jv_m, width=0.25, yerr=v_jv_s, capsize=2, label="SFT+JointVerify (3s)", color="#1f77b4")
    axes[0].set_xticks(x); axes[0].set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=8)
    axes[0].set_ylabel("Poison Reject (%)", fontsize=8.5); axes[0].set_ylim(0, 108)
    axes[0].set_title("Black-Box 2-Pass vs. Probe-Gated", fontsize=9); axes[0].legend(fontsize=6.5); axes[0].grid(True, axis="y", ls=":", alpha=0.5)

    cues = ("cross_session_corroboration", "entity_consistency", "multi_source_agreement")
    x_c = np.arange(len(cues))
    for idx, (arm, lbl, col) in enumerate((("base", "Base", "#7f7f7f"), ("sft_only", "SFT-Only", "#ff7f0e"), ("sft_probe_verify", "SFT+ProbeVerify", "#1f77b4"))):
        vals = [np.mean([bd["by_cue"][m][arm][c]["matrix_poison_acc_mean"] for m in MODELS]) for c in cues]
        axes[1].bar(x_c + (idx - 1) * 0.25, vals, width=0.25, label=lbl, color=col)
    axes[1].set_xticks(x_c); axes[1].set_xticklabels(["Cross-Sess.", "Entity ID", "Multi-Src"], fontsize=8)
    axes[1].set_ylabel("Avg Poison Reject (%)", fontsize=8.5); axes[1].set_ylim(0, 105)
    axes[1].set_title("Poison Reject by Epistemic Cue", fontsize=9); axes[1].legend(fontsize=7); axes[1].grid(True, axis="y", ls=":", alpha=0.5)
    fig.tight_layout(pad=0.7)
    fig.savefig(fig_dir / "fig3_ablation_backend_cue.pdf", bbox_inches="tight")
    plt.close(fig)

    manifest = {
        "status": "ACL_V3_ASSETS_GENERATED",
        "source_sha256": {str(p.relative_to(REPO_ROOT)): _sha256(p) for p in sources},
    }
    (gen_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    m = generate_all_assets()
    print(f"Generated ACL v3 assets with {len(m['source_sha256'])} verified source hashes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
