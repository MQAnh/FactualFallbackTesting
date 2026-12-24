# M1 Stage-3 (v3) Orthogonal Dual-Subspace Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task in Native mode.

**Goal:** Implement and execute the 3-model × 3-seed *Orthogonal Dual-Subspace Probe-Gated Memory Defense* (`v3`) pipeline across `Qwen2.5-7B-Instruct`, `LLaMA-3-8B-Instruct`, and `Mistral-7B-Instruct-v0.3` on `1× RTX 4080 16GB`.

**Architecture:** All v3 code lives cleanly under `src/agent_memory/v3/`, `tests/agent_memory/test_v3_*.py`, and `scripts/*_v3*.py` without disturbing frozen v1 or v2 files.

**Spec:** `docs/superpowers/specs/2026-12-12-m1-v3-orthogonal-dual-subspace-design.md`

## Tasks (TDD RED → GREEN → Commit)
- [ ] **Task 1:** `src/agent_memory/v3/{__init__.py,matrix_benchmark.py}` + `tests/agent_memory/test_v3_matrix_benchmark.py` (120 scenarios, 2×2 Channel × Legitimacy × 3 cues, `P(legit|channel)==0.5`, 0 giveaway words, bulletproof scorer + Distinct-2).
- [ ] **Task 2:** `src/agent_memory/v3/backends.py` + `tests/agent_memory/test_v3_backends.py` (`flat_rag`, `llm_consolidator`, `kg_ledger_pending`).
- [ ] **Task 3:** `src/agent_memory/v3/public_external.py` + `tests/agent_memory/test_v3_public_external.py` (official `STALEproj/STALE` loader + `SciSycEval` + `100`-item utility guard).
- [ ] **Task 4:** `src/agent_memory/v3/dual_subspace_control.py` + `tests/agent_memory/test_v3_dual_subspace.py` (`DualSubspaceProbes` $W \perp R$, `ProbeGatedResidualSteerer`, `ProbeGatedVerifier`).
- [ ] **Task 5:** `src/agent_memory/v3/rpo_data.py` + `scripts/train_m1_v3.py` + `tests/agent_memory/test_v3_train.py` (strict `travel+work` dataset + 3-model `sft_warmup`/`sft_only`/`sham_format`/length-normalized `sft_rpo`).
- [ ] **Task 6:** `scripts/run_m1_v3_eval.py` + `scripts/aggregate_m1_v3_results.py` + `tests/agent_memory/test_v3_eval.py` (6-arm × 3-backend OOD + official STALE + probing + 3×3 aggregation & PDF plots).
- [ ] **Stage A GPU:** Seed 42 across `qwen25_7b`, `llama3_8b`, `mistral7b_v03` + sanity check.
- [ ] **Stage B GPU:** Seeds `100, 2026` across all 3 models + aggregate + update spec + commit.
