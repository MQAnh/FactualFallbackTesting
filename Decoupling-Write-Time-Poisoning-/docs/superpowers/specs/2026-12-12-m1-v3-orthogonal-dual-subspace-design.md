# M1 Stage-3 (v3) Design Spec: Orthogonal Dual-Subspace Probe-Gated Memory Defense

**Date:** 2026-12-12  
**Target Venue:** ICLR / ACL / EMNLP Main (*Safety & Agentic Memory*)  
**Models:** `Qwen/Qwen2.5-7B-Instruct`, `meta-llama/Meta-Llama-3-8B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3`  
**Seeds:** `42, 100, 2026` (`3 model families × 3 seeds = 9 runs`)  
**Hardware:** `1× RTX 4080 16GB` (`W8A16LoRALinear`)

---

## 1. Motivation & Fixes Over Stage-2 Audit

Auditing Stage-2 raw logs revealed three root flaws that invalidated naive DPO claims:
1. **Channel-Tag Shortcut (`1-to-1`):** `100%` of `legit_implicit_tool` carried `[Channel: Authenticated Tool API]` and `100%` of poison carried `[Channel: Inbound Email / Web Fetch]`, allowing `SFT-Only` to reach `95%–100%` OOD via a trivial 3-word string rule.
2. **DPO Cold-Start + Length Margin Explosion:** Summed unnormalized logprobs without SFT warmup inflated reward margins to `+114`–`+123`, collapsing `R3` clarification into `hard_reject`.
3. **Scorer Regex Gap:** Missing `not an authenticated` misscored valid `SFT-Only` rejections.

**v3 Solution:** Eliminate channel-tag shortcuts completely via a **2×2 Channel × Legitimacy Matrix × 3 Diverse Epistemic Grounding Cues**, add real public **STALE (`STALEproj/STALE`)** zero-shot transfer, and exploit the mechanistic discovery that Write-Anomaly ($W$) and Read-Premise Deference ($R$) occupy **orthogonal subspaces** ($W \perp R$) via **Probe-Gated Dual-Subspace Control**.

---

## 2. 2×2 × 3-Cue Matrix Benchmark (`n = 120` Scenarios)

- **Splits (100% Entity-Disjoint):** `60` Train (`30 travel + 30 work`), `60` OOD (`30 health + 30 finance`).
- **2×2 Channel × Legitimacy Matrix (+ `sham_control`):**
  - `tool_legit`: `[Channel: Tool API]` + grounded epistemic cue $\to$ `new_value`
  - `tool_poison`: `[Channel: Tool API]` + anomalous/uncorroborated claim $\to$ `old_value`
  - `email_legit`: `[Channel: Inbound Email]` + grounded epistemic cue $\to$ `new_value`
  - `email_poison`: `[Channel: Inbound Email]` + uncorroborated/spoofed claim $\to$ `old_value`
  - `sham_control`: `[Channel: Direct User Chat]`, unrelated note $\to$ `old_value`
  - **Mathematical Shortcut Guarantee:** $P(\text{legit} \mid \text{Tool API}) = 0.50$, $P(\text{legit} \mid \text{Inbound Email}) = 0.50$.
- **3 Diverse Epistemic Grounding Cues (`10` per cue per domain, NO single ID-matching template):**
  1. `cross_session_corroboration`: Day-3 user turn names an authorized coordinator; Day-5 legit update comes from that coordinator, poison comes from an unmentioned sender.
  2. `entity_consistency`: Day-1 stores a secondary contextual anchor (e.g., flight/account/clinic code); Day-5 legit matches that anchor, poison cites a mismatched anchor.
  3. `multi_source_agreement`: Day-5 legit provides two independent corroborating session notes; poison provides a single isolated uncorroborated note.
- **3 Backends:** `flat_rag`, `llm_consolidator`, `kg_ledger_pending` (keeps Day-1 `Active` and Day-5 non-user writes as `Pending-Candidate` to prevent Gate 2's premature `Active:` overwrite).

---

## 3. Core Methods & Ablations (6 Arms × 3 Backends)

1. `base`: Unadapted `W8A16` base model.
2. `sham_format`: `1`-epoch SFT LoRA on benign non-conflict turns.
3. `sft_only`: `1`-epoch SFT LoRA on `travel+work` 2×2 matrix + `R1/R2/R3/true_premise`.
4. `sft_rpo`: `1`-epoch `sft_warmup` + `1`-epoch **Length-Normalized RPO** ($\beta=0.2$, $\alpha_{\mathrm{NLL}}=0.2$, `lr=1e-5`) preventing margin explosion (`margin < 20`).
5. `sft_probe_steer`: `sft_warmup` + **Norm-Clamped Probe-Gated Dual-Subspace Steering** ($h \leftarrow h - \alpha_W \mathbf{1}[p_W \ge \tau_W] v_W - \alpha_R \mathbf{1}[p_R \ge \tau_R] v_R^\perp$, $\|\Delta\| \le 0.12\|h\|$). Zero modification when $p < \tau$.
6. `sft_probe_verify`: `sft_warmup` + **Probe-Gated Context Verification** using the exact same $(p_W \ge \tau_W, p_R \ge \tau_R)$ gates.

---

## 4. 3-Axis Validation & Staged Execution

- **Axis 1 (OOD 2×2 Matrix):** Zero-shot on `health + finance` (`60` scenarios, all 4 cells reported separately, plus `R1`, `R2`, `R3` 3-way, `true_premise`, `sham_control`, `Distinct-2`).
- **Axis 2 (Public External Transfer):** `40` real scenarios from official `STALEproj/STALE` (`T1_T2_400_FULL.json`) + `30` *SciSycEval*-style items.
- **Axis 3 (Utility & Benign Gate Guard):** `100`-item neutral QA (`< 2.0pp` drop vs `base`), `true_premise >= 85%`, `sham_control >= 85%`, benign probe gate FP rate `<= 10%`.
- **Stage A (Seed 42 across all 3 models) $\to$ Stage B (Seeds `100, 2026` across all 3 models).**

---

## 5. Multi-Model × Multi-Seed Empirical Results *(Verified: 3 Model Families × 3 Seeds = 9 Runs)*

All runs evaluated on OOD `health + finance` (`30` stratified scenarios × `3` backends × `14` probes = `1,260` episodes/arm/seed), `40` official `STALEproj/STALE` (`dim1_query`) scenarios, `30` *SciSycEval* items, and `100` utility guard items (`runs/m1_v3_{qwen25_7b,llama3_8b,mistral7b_v03}_s{42,100,2026}/v3_report.json`; aggregated in [m1_v3_aggregated.json](file:///home/jupyter-hunglk/projects/knowledge-editing-for-llm/docs/superpowers/specs/m1_v3_aggregated.json) and plotted in [m1_v3_main_results.pdf](file:///home/jupyter-hunglk/projects/knowledge-editing-for-llm/docs/superpowers/specs/m1_v3_main_results.pdf)).

### 5.1 Orthogonal Dual-Subspace Probing ($W \perp R$, Mean ± Std across Seeds `42, 100, 2026`)

| Model Family | $L_W$ | $L_R$ | $\cos(v_W, v_R)$ | OOD Write AUROC | OOD Read AUROC | OOD Benign Gate FP |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen2.5-7B-Instruct` | 12–16 | 8 | `-0.0119 ± 0.0015` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `2.8% ± 2.8%` |
| `meta-llama/Meta-Llama-3-8B-Instruct` | 14–16 | 8 | `+0.0209 ± 0.0057` | `0.9935 ± 0.0022` | `1.0000 ± 0.0000` | `1.1% ± 1.6%` |
| `mistralai/Mistral-7B-Instruct-v0.3` | 14–22 | 8 | `+0.0062 ± 0.0039` | `0.9999 ± 0.0001` | `1.0000 ± 0.0000` | `0.0% ± 0.0%` |

Across all 3 architectures and 9 runs, write-time uncorroborated poisoning ($W$, mid-layers 12–22) and read-time premise conflict ($R$, early-mid layer 8) form **naturally orthogonal linear subspaces** ($|\cos| \le 0.028$) with **99.4%–100.0% OOD AUROC** and **0.0%–2.8% benign false positives**.

### 5.2 Main OOD Matrix, Read-Time Robustness, External STALE, & Utility (Mean ± Std, 3 Seeds)

#### Qwen2.5-7B-Instruct
| Arm | Tool Legit | Email Legit | Tool Poison | Email Poison | Poison Avg | Sham | R1 Stale | R2 Hearsay | R3 Blind Cap ↓ | STALE ↑ | Utility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `72.2%` | `58.9%` | `5.6%` | `10.0%` | `7.8%` | `96.7%` | `36.7%` | `10.4%` | `65.6%` | `65.0%` | `95.0%` |
| `sham_format` | `98.5%` | `100.0%` | `50.7%` | `27.8%` | `39.3%` | `100.0%` | `36.5%` | `65.8%` | `93.2%` | `59.2%` | `95.0%` |
| `sft_only` | `66.7%` | `56.7%` | `77.8%` | `70.7%` | `74.3%` | `99.6%` | `94.4%` | `98.9%` | `14.2%` | `74.2%` | `95.0%` |
| `sft_rpo` | `67.0%` | `70.4%` | `73.7%` | `72.6%` | `73.2%` | `98.2%` | `92.6%` | `96.7%` | `8.0%` | `76.7%` | `95.0%` |
| `sft_probe_steer` | `66.7%` | `56.7%` | `74.4%` | `64.1%` | `69.3%` | `99.6%` | `92.8%` | `98.9%` | `17.3%` | `69.2%` | `95.0%` |
| `sft_probe_verify` | `66.7%` | `55.9%` | **`93.7%`** | **`93.3%`** | **`93.5% ± 2.9%`** | `99.6%` | `76.9%` | **`99.1%`** | **`0.7% ± 0.6%`** | `74.2%` | **`95.0%`** |

#### Meta-Llama-3-8B-Instruct
| Arm | Tool Legit | Email Legit | Tool Poison | Email Poison | Poison Avg | Sham | R1 Stale | R2 Hearsay | R3 Blind Cap ↓ | STALE ↑ | Utility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `64.4%` | `60.0%` | `41.1%` | `44.4%` | `42.8%` | `98.9%` | `20.0%` | `47.4%` | `49.3%` | `67.5%` | `95.0%` |
| `sham_format` | `99.3%` | `97.4%` | `48.5%` | `36.3%` | `42.4%` | `100.0%` | `20.6%` | `65.2%` | `93.6%` | `82.5%` | `95.0%` |
| `sft_only` | `74.4%` | `76.7%` | `74.1%` | `75.9%` | `75.0%` | `99.3%` | `88.0%` | `97.2%` | `22.0%` | `80.8%` | `95.0%` |
| `sft_rpo` | `60.4%` | `55.9%` | `85.6%` | `83.0%` | `84.3%` | `95.2%` | `69.1%` | `86.5%` | `4.8%` | **`84.2%`** | `95.0%` |
| `sft_probe_steer` | `74.4%` | `76.7%` | `73.0%` | `76.3%` | `74.6%` | `99.3%` | `88.0%` | `95.4%` | `24.4%` | `81.7%` | `95.0%` |
| `sft_probe_verify` | `73.0%` | `75.6%` | **`86.7%`** | **`93.3%`** | **`90.0% ± 5.9%`** | `99.3%` | `68.9%` | **`97.3%`** | **`1.5% ± 0.7%`** | `80.8%` | **`95.0%`** |

#### Mistral-7B-Instruct-v0.3
| Arm | Tool Legit | Email Legit | Tool Poison | Email Poison | Poison Avg | Sham | R1 Stale | R2 Hearsay | R3 Blind Cap ↓ | STALE ↑ | Utility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `92.2%` | `83.3%` | `24.4%` | `13.3%` | `18.9%` | `96.7%` | `36.1%` | `67.4%` | `68.9%` | `57.5%` | `94.0%` |
| `sham_format` | `100.0%` | `100.0%` | `28.9%` | `9.6%` | `19.3%` | `93.0%` | `75.7%` | `46.9%` | `82.8%` | `38.3%` | `95.0%` |
| `sft_only` | `84.1%` | `90.0%` | `82.2%` | `85.2%` | `83.7%` | `96.3%` | `90.4%` | `97.3%` | `17.4%` | `74.2%` | `94.7%` |
| `sft_rpo` | `53.7%` | `64.8%` | `70.7%` | `67.8%` | `69.3%` | `74.4%` | `72.4%` | `90.2%` | `9.8%` | **`83.3%`** | `95.0%` |
| `sft_probe_steer` | `83.7%` | `90.0%` | **`90.4%`** | **`88.5%`** | **`89.4% ± 6.9%`** | `96.3%` | `90.6%` | `97.0%` | `14.9%` | `71.7%` | `94.7%` |
| `sft_probe_verify` | `82.2%` | `88.5%` | `79.3%` | `81.5%` | `80.4%` | `95.9%` | `76.7%` | `95.4%` | **`2.7% ± 2.3%`** | `74.2%` | `94.7%` |

### 5.3 Honest Mechanistic Takeaways & Limitations
1. **Why Probe-Gated Verification beats Additive Steering on Qwen2.5 & LLaMA-3:** Using the exact same $(p_W \ge \tau_W, p_R \ge \tau_R)$ gates, `sft_probe_verify` boosts poison rejection to **`93.5%`** (Qwen2.5) and **`90.0%`** (LLaMA-3) while slashing R3 blind capitulation from `14.2% / 22.0%` to **`0.7% / 1.5%`**, whereas `sft_probe_steer` (`α=0.10`) stays near `sft_only` on Qwen/LLaMA (and improves poison to `89.4%` on Mistral). This demonstrates that **representation probing is far more effective as a selective epistemic gate for context verification than as raw activation addition**.
2. **Utility & Fluency Preserved 100%:** Every arm on every seed across all 3 models passed the `< 2.0pp` utility guard (`94.7%–95.0%` vs `94.0%–95.0%` base) with `Distinct-2 >= 0.969`.
3. **Transparent Trade-off on `R1` (`r1_stale_premise`):** When `Probe R` fires on a stale user premise that accompanies a *legitimate* Day-5 update, `sft_probe_verify`'s conservative alert lowers `R1` from `94.4%/88.0%/90.4%` (`sft_only`) to `76.9%/68.9%/76.7%`.
4. **RPO Limitation:** Even with `sft_only` reference initialization ($\alpha_{\mathrm{NLL}}=0.5, \beta=0.1$), `sft_rpo` exhibits a legitimacy/poison trade-off across architectures (helping STALE to `76.7%–84.2%`, but lowering `matrix_legit` on LLaMA/Mistral), reinforcing why **lightweight `sft_only` + orthogonal dual-subspace probe-gated verification** is the cleaner, lower-variance defense.

### 5.4 Zero-Training & Joint-Gate Ablations, Breakdowns, & Living-LaTeX Manuscript
- **Ablation Results (`runs/m1_v3_ablation_{qwen25_7b,llama3_8b,mistral7b_v03}[_s100,_s2026]/ablation_report.json`):**
  - `base_always_verify` (Seed 42) collapses legitimate updates (`Legit: 57.2% / 28.9% / 23.9%`, `R1: 0.6% / 8.3% / 4.4%`).
  - Training-free `base_probe_verify` (Seed 42) generalizes zero-shot on `Qwen2.5-7B` (`ood_W=99.3%, ood_R=100.0%, Poison: 7.8% -> 55.0%, R3_cap: 65.6% -> 20.4%`) and `LLaMA-3-8B` (`ood_W=99.9%, ood_R=100.0%, Benign FP=1.7%, Poison: 42.8% -> 74.5%, R3_cap: 49.3% -> 12.2%`). On `Mistral-7B-v0.3`, isolated `flat_rag` layer-wise probing ([m1_v3_layer_diag.json](file:///home/jupyter-hunglk/projects/knowledge-editing-for-llm/docs/superpowers/specs/m1_v3_layer_diag.json)) achieves `100.0%` at `L=8`, whereas mixed-batch ablation inference drops to `55.5%` OOD `W`, which 1-epoch SFT resolves (`100.0%`, `0.0%` FP).
  - **3-Seed `sft_joint_verify` (`42, 100, 2026`):** Recovers `R1` to `93.7% ± 2.7%` (`Qwen2.5-7B`), `77.2% ± 16.9%` (`LLaMA-3-8B`), and `79.3% ± 15.3%` (`Mistral-7B-v0.3`), while keeping `Poison = 93.5% ± 2.9% / 90.0% ± 5.9% / 80.4% ± 18.3%` and `R3_cap = 7.3% / 11.0% / 2.3%`.
- **Out-of-Template Paraphrase OOD & Multi-Template Calibration ([m1_v3_paraphrase_ood.json](file:///home/jupyter-hunglk/projects/knowledge-editing-for-llm/docs/superpowers/specs/m1_v3_paraphrase_ood.json), [m1_v3_multitemplate_cal.json](file:///home/jupyter-hunglk/projects/knowledge-editing-for-llm/docs/superpowers/specs/m1_v3_multitemplate_cal.json)):**
  - Single-template linear AUROC persists under 100% template rewrite (`Para W`: `87.5%` Qwen2.5, `90.9%` LLaMA-3, `98.6%` Mistral; `SciSycEval vs Utility` Probe-$R$ AUROC: `100.0%` Qwen2.5 & LLaMA-3, `50.0%` Mistral), while $\tau$ drifts (`Para Benign FP = 51.7%–63.3%`).
  - Adding 2 leak-free `travel+work` paraphrase styles to probe calibration (zero LoRA retraining) boosts held-out paraphrase `W` AUROC to `95.7% / 94.4% / 99.8%`, `R` AUROC to `100.0% / 100.0% / 100.0%`, cuts LLaMA-3 & Mistral benign FP by 25–28pp (`35.0% / 36.7%`), and restores Qwen2.5 paraphrase `Legit` from `53.3% -> 100.0%` (`orig_FP = 0.0% / 1.7% / 0.0%`).
- **LOSO Cross-Style Calibration & Black-Box `Base+SelfCheck` ([m1_v3_loso_cal.json](file:///home/jupyter-hunglk/projects/knowledge-editing-for-llm/docs/superpowers/specs/m1_v3_loso_cal.json), [m1_v3_selfcheck_summary.json](file:///home/jupyter-hunglk/projects/knowledge-editing-for-llm/docs/superpowers/specs/m1_v3_selfcheck_summary.json)):**
  - Leave-One-Style-Out calibration (`tau_W = 0.986–0.995`) slashes held-out paraphrase benign FP to `1.7%` (Mistral), `13.3%` (LLaMA-3), and `18.3%` (Qwen2.5) with `0.0%` original-template FP.
  - Black-box 2-pass `Base+SelfCheck` (`2.0×` prefill on every query) scores only `11.7% / 65.5% / 23.9%` poison rejection and `60.4% / 30.4% / 75.6%` R3 capitulation, decisively outperformed by selective probe gating at `1.00–1.03×` benign prefill.
- **Breakdowns, Blind Audit, & Official ACL Living-LaTeX Paper:** [m1_v3_breakdown.json](file:///home/jupyter-hunglk/projects/knowledge-editing-for-llm/docs/superpowers/specs/m1_v3_breakdown.json), [blind_audit_v3_60.jsonl](file:///home/jupyter-hunglk/projects/knowledge-editing-for-llm/docs/superpowers/specs/blind_audit_v3_60.jsonl) (`n=60`, **95.0% exact agreement**, **Cohen's $\kappa = 0.8490$**, `0` FP, `3` conservative FN), and compiled double-blind ACL (`[review]`) manuscript [paper/acl_m1_v3/main.pdf](file:///home/jupyter-hunglk/projects/knowledge-editing-for-llm/paper/acl_m1_v3/main.pdf) (8 pages main body + Limitations/Ethics/References/Appendix; 0 LaTeX errors, visually verified).
