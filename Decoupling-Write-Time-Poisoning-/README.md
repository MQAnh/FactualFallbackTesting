# Decoupling Write-Time Poisoning and Read-Time Premise Deference in LLM Agents via Dual-Subspace Probing and Selective Verification

Official code, benchmark, logged evaluation summaries, and Living-LaTeX manuscript for:

> **Decoupling Write-Time Poisoning and Read-Time Premise Deference in LLM Agents via Dual-Subspace Probing and Selective Verification**  
> 📄 **ACL Manuscript (`[review]` mode, 8p Main + Limitations/Ethics/References/Appendix):** [`paper/acl_m1_v3/main.pdf`](paper/acl_m1_v3/main.pdf)  
> 📄 **Companion Frozen IEEE Manuscript (Counterfactual Atomic KE Audit, 6p):** [`paper/ieee_scopus/main.pdf`](paper/ieee_scopus/main.pdf)

<p align="center">
  <img src="docs/superpowers/specs/m1_v3_main_results.png" alt="Main 3-Model x 3-Seed OOD Results" width="95%">
</p>

---

## Overview

Persistent memory lets LLM agents personalize across sessions, but introduces two distinct failure modes:
1. **Write-time memory poisoning ($W$):** adopting uncorroborated updates from external Tool APIs or Inbound Emails.
2. **Read-time premise deference ($R$):** sycophantically accepting false or stale user premises during retrieval.

This repository introduces:
- **2×2 Channel × Legitimacy Benchmark (`n=120` entity-disjoint scenarios):** 60 training (`travel`, `work`) and 60 OOD (`health`, `finance`) scenarios across 3 epistemic grounding cues (*cross-session corroboration*, *entity ID consistency*, *multi-source agreement*) and 3 memory backends (`flat_rag`, `llm_consolidator`, `kg_ledger_pending`) where $P(\text{legit}\mid\text{channel})=0.50$ eliminates channel-tag shortcuts.
- **Dual-Subspace Probing ($W \perp R$):** Linear probes trained strictly on `travel+work` show that write-time poisoning ($W$, layers 12–22) and read-time premise conflict ($R$, layer 8) occupy **nearly orthogonal subspaces** ($|\cos(v_W,v_R)|\le 0.021$) across Qwen2.5-7B, LLaMA-3-8B, and Mistral-7B-v0.3 with **99.4%–100.0% OOD AUROC** and **0.0%–2.8% benign gate false positives**.
- **Joint Selective Verification & LOSO Calibration:** A 2×2 joint gate $\pi_{\text{joint}}(g_W, g_R)$ triggers targeted context verification only on flagged turns ($1.00\times$–$1.03\times$ benign prefill cost), outperforming norm-clamped residual steering, length-normalized RPO, static always-on prompting, and $2.0\times$-cost black-box 2-pass self-checking (`Base+SelfCheck`). Leave-One-Style-Out (LOSO) cross-style calibration cuts held-out paraphrase benign FP to **1.7%–18.3%**.

---

## Key Verified Results (3 Model Families × 3 Seeds: `42, 100, 2026`)

| Model | $\|\cos(v_W,v_R)\|$ | OOD $W/R$ AUROC | Benign FP | `Base` Poison / R3 Cap | `Base+SelfCheck` (`2.0×`) Poison / R3 Cap | `SFT+ProbeVerify` Poison / R3 Cap | `SFT+JointVerify` R1 / Poison | Official STALE | Utility Guard |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-7B** | `0.012` | `100.0% / 100.0%` | `2.8%` | `7.8% / 65.6%` | `11.7% / 60.4%` | **`93.5% / 0.7%`** | **`93.7% / 93.5%`** | `74.2%` | `95.0%` (Pass) |
| **LLaMA-3-8B** | `0.021` | `99.4% / 100.0%` | `1.1%` | `42.8% / 49.3%` | `65.5% / 30.4%` | **`90.0% / 1.5%`** | **`77.2% / 90.0%`** | `80.8%` | `95.0%` (Pass) |
| **Mistral-7B-v0.3** | `0.006` | `100.0% / 100.0%` | `0.0%` | `18.9% / 68.9%` | `23.9% / 75.6%` | `80.4% / 2.7%` *(Steer: `89.4%`)* | `79.3% / 80.4%` | `74.2%` | `94.7%` (Pass) |

- **Human Blind Audit (`n=60`, 20/model, rater blinded to arm & score):** **95.0% exact agreement (`57/60`)**, **Cohen's $\kappa = 0.8490$**, **0 false positives**, 3 conservative false negatives (`docs/superpowers/specs/m1_v3_human_audit_summary.json`).
- **Out-of-Template Paraphrase OOD, Surface Control & External `SciSycEval`:** `Para W AUROC = 94.5%–99.8%`, `Para R AUROC = 100.0%`, `Para Benign FP = 1.7%` (Mistral), `13.3%` (LLaMA-3), `18.3%` (Qwen2.5); surface `TF-IDF(1,2)` drops to `83.2%` overall and `66.8%` on `entity_consistency`; raw-logit Probe-$R$ achieves **`100.0%` `SciSycEval` AUROC** across all 3 models (both Frozen Base & SFT).
- **Pre-Storage Write-Time Admission Gate (`n=60` OOD, zero user query) & 3-Tier Adaptive Evasion:** Frozen Base achieves `98.8%–100.0%` AUROC (`97.5%–100.0%` poison rejection, `95.0%–97.5%` legit acceptance; SFT: **`100.0%` poison rejection across all 3 models**). Against 70-token distractor-tail padding, 64-token tail mean pooling (`Span-Mean-64`) lifts Qwen2.5 Base from `73.3% → 98.3%` (`100.0%` on LLaMA-3 Base, Mistral Base, and all 3 SFT models), and joint verification cuts simultaneous $W\wedge R$ blind capitulation to `0.0%` across all 3 SFT models.

---

## Repository Structure

```text
├── src/agent_memory/v3/
│   ├── matrix_benchmark.py        # 120-scenario 2x2 Channel x Legitimacy benchmark & scorer
│   ├── backends.py                # flat_rag, llm_consolidator, kg_ledger_pending
│   ├── dual_subspace_control.py   # DualSubspaceProbes (W perp R), ProbeGatedResidualSteerer, joint alerts
│   ├── rpo_data.py                # Balanced 300-pair travel+work training builder
│   ├── public_external.py         # Official STALEproj/STALE, SciSycEval, 100-item utility guard
│   ├── paraphrase_ood.py          # Out-of-template paraphrase OOD & leak-free train paraphrase styles
│   └── adaptive_and_write_gate.py # Pre-storage write-time admission prompts & 3-tier adaptive evasion slices
├── scripts/
│   ├── train_m1_v3.py             # W8A16 LoRA trainer (sham_format, sft_only, sft_rpo)
│   ├── run_m1_v3_eval.py          # 6-arm x 3-backend OOD + STALE + SciSycEval + Utility evaluator
│   ├── run_m1_v3_ablations.py     # Base+AlwaysVerify, Base+ProbeVerify, SFT+JointVerify
│   ├── run_m1_v3_selfcheck.py     # Black-box 2-pass Base+SelfCheck baseline + latency
│   ├── run_m1_v3_layer_diag.py    # Layer-by-layer Base vs. SFT OOD AUROC sweep
│   ├── run_m1_v3_mechanistic_audit.py # TF-IDF lexical null control (--surface-only) & raw-logit SciSycEval
│   ├── run_m1_v3_adaptive_write.py    # n=60 write-time admission gate & 3-tier adaptive evasion + Span-Mean-64
│   ├── run_m1_v3_paraphrase_test.py / run_m1_v3_multitemplate_cal.py / run_m1_v3_loso_cal.py
│   ├── aggregate_m1_v3_results.py # 3x3 mean +/- std aggregator & plots
│   ├── export_m1_v3_analysis.py   # Per-backend/per-cue breakdowns & blind audit Cohen's kappa
│   └── generate_acl_v3_assets.py  # Living-LaTeX macro, table, figure & SHA-256 manifest generator
├── tests/agent_memory/            # Unit tests covering benchmark, probes, ablations, paraphrase, assets
├── docs/superpowers/specs/        # Design spec, aggregated JSON summaries, 60-item blind audit sheet
├── paper/acl_m1_v3/               # Official ACL [review] LaTeX source, generated assets, and compiled main.pdf
└── paper/ieee_scopus/             # Companion frozen 6-page IEEE conference paper
```

---

## Setup & Requirements

- **Hardware:** All GPU experiments run on a **single 16GB GPU** (tested on 1× NVIDIA RTX 4080 SUPER) via `W8A16` LoRA (`bfloat16`).
- **Software:** Python `>=3.12`, PyTorch (CUDA), `transformers`, `scikit-learn`, `numpy`, `matplotlib`, `pytest`, and `texlive` (`pdflatex`, `bibtex`) for PDF compilation.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers scikit-learn numpy matplotlib pytest huggingface_hub
```

### Download External Benchmark (`STALEproj/STALE`)
`data/external/stale_t1_t2_400.json` (292 MB) is excluded from Git via `.gitignore`. Download it once from HuggingFace before running GPU evaluations:

```bash
mkdir -p data/external
python -c "
from huggingface_hub import hf_hub_download
import shutil
p = hf_hub_download(repo_id='STALEproj/STALE', filename='T1_T2_400_FULL.json', repo_type='dataset')
shutil.copy(p, 'data/external/stale_t1_t2_400.json')
"
```

---

## Step-by-Step Reproduction

### 1. Fast CPU Unit Tests (~5 seconds)
```bash
CUDA_VISIBLE_DEVICES="" pytest tests/agent_memory/ -q
```

### 2. Verify the 60-Item Human Blind Audit (0 GPU)
```bash
python scripts/export_m1_v3_analysis.py --score-human docs/superpowers/specs/blind_audit_v3_60.jsonl
# Expected: n=60/60, agreement=0.9500, cohens_kappa=0.8490
```

### 3. Main 3-Model × 3-Seed Sweep (GPU)
Run for each `M` in `{qwen25_7b, llama3_8b, mistral7b_v03}` and `S` in `{42, 100, 2026}`:

```bash
M=qwen25_7b; S=42
python scripts/train_m1_v3.py --model $M --arm sham_format --seed $S --output-dir runs/m1_v3_adapters_${M}_s${S}/sham_format
python scripts/train_m1_v3.py --model $M --arm sft_only    --seed $S --output-dir runs/m1_v3_adapters_${M}_s${S}/sft_only
python scripts/train_m1_v3.py --model $M --arm sft_rpo     --seed $S \
  --warmup-adapter runs/m1_v3_adapters_${M}_s${S}/sft_only/lora_adapter.pt \
  --output-dir runs/m1_v3_adapters_${M}_s${S}/sft_rpo

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_m1_v3_eval.py \
  --model $M --adapters-dir runs/m1_v3_adapters_${M}_s${S} \
  --seed $S --max-ood-scenarios 30 --batch-size 32 --max-new-tokens 80 \
  --output-dir runs/m1_v3_${M}_s${S}
```

### 4. Ablations, Black-Box `SelfCheck`, Layer Sweep, & Paraphrase / LOSO Calibration (GPU)
```bash
# Zero-training & Joint-Gate ablations (Seed 42 full; Seeds 100/2026 use --arms sft_joint_verify)
for M in qwen25_7b llama3_8b mistral7b_v03; do
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_m1_v3_ablations.py \
    --model $M --adapters-dir runs/m1_v3_adapters_${M}_s42 \
    --base-report runs/m1_v3_${M}_s42/v3_report.json --seed 42 \
    --output-dir runs/m1_v3_ablation_${M}
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_m1_v3_selfcheck.py \
    --model $M --base-report runs/m1_v3_${M}_s42/v3_report.json \
    --output-dir runs/m1_v3_selfcheck_${M}
done

# Forward-pass layer diagnostic, paraphrase/LOSO calibration, lexical control, write-time gate & adaptive evasion
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_m1_v3_layer_diag.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_m1_v3_paraphrase_test.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_m1_v3_multitemplate_cal.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_m1_v3_loso_cal.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_m1_v3_mechanistic_audit.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_m1_v3_adaptive_write.py
```

### 5. Rebuild All Paper Tables, Figures & ACL PDF (Living-LaTeX, 0 GPU)
Every empirical number, table, and figure in `paper/acl_m1_v3/main.pdf` is generated deterministically from logged JSON outputs with SHA-256 provenance recorded in [`paper/acl_m1_v3/generated/manifest.json`](paper/acl_m1_v3/generated/manifest.json):

```bash
python scripts/aggregate_m1_v3_results.py
python scripts/export_m1_v3_analysis.py
python scripts/generate_acl_v3_assets.py

cd paper/acl_m1_v3
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

---

## Notes
- `paper/acl_m1_v3/main.tex` is currently compiled in anonymous `[review]` mode for ACL ARR submission.
- Heavy model checkpoints, adapters, and raw episode logs (`runs/`, `data/external/`) are excluded from Git; all aggregated metrics and audit artifacts required to inspect results are committed under `docs/superpowers/specs/`.
