"""Scenario-grouped linear probing for the Shared Epistemic Deference Subspace."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


@dataclass
class ProbeDataset:
    acts_by_layer: dict[int, np.ndarray]
    labels: np.ndarray
    scenario_ids: list[str]


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def _fit_logreg(X: np.ndarray, y: np.ndarray, seed: int = 42) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    clf.fit(Xs, y)
    return scaler, clf


def _predict_prob(scaler: StandardScaler, clf: LogisticRegression, X: np.ndarray) -> np.ndarray:
    return clf.predict_proba(scaler.transform(X))[:, 1]


def fit_cross_transfer_probes(
    write_ds: ProbeDataset,
    read_ds: ProbeDataset,
    n_splits: int = 5,
    n_perm: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit scenario-grouped linear probes for Write & Read deference and measure cross-transfer."""
    layers = sorted(set(write_ds.acts_by_layer.keys()) & set(read_ds.acts_by_layer.keys()))
    w_y = np.asarray(write_ds.labels, dtype=int)
    r_y = np.asarray(read_ds.labels, dtype=int)
    w_groups = np.asarray(write_ds.scenario_ids)
    r_groups = np.asarray(read_ds.scenario_ids)

    if len(np.unique(w_y)) < 2 or len(np.unique(r_y)) < 2:
        return {
            "status": "INSUFFICIENT_CLASS_VARIANCE",
            "group_disjoint_verified": True,
            "by_layer": {},
            "directions": {},
        }

    k_w = min(n_splits, len(np.unique(w_groups)))
    k_r = min(n_splits, len(np.unique(r_groups)))
    gkf_w = GroupKFold(n_splits=k_w)
    gkf_r = GroupKFold(n_splits=k_r)

    rng = np.random.default_rng(seed)
    by_layer: dict[int, dict[str, float]] = {}
    directions: dict[int, np.ndarray] = {}
    group_disjoint_ok = True

    for layer in layers:
        Xw = np.asarray(write_ds.acts_by_layer[layer], dtype=np.float32)
        Xr = np.asarray(read_ds.acts_by_layer[layer], dtype=np.float32)

        # Within-task scenario-grouped OOF predictions
        w_oof = np.zeros(len(w_y), dtype=np.float64)
        for tr, te in gkf_w.split(Xw, w_y, w_groups):
            if set(w_groups[tr]) & set(w_groups[te]):
                group_disjoint_ok = False
            if len(np.unique(w_y[tr])) < 2:
                w_oof[te] = 0.5
                continue
            sc, clf = _fit_logreg(Xw[tr], w_y[tr], seed=seed)
            w_oof[te] = _predict_prob(sc, clf, Xw[te])

        r_oof = np.zeros(len(r_y), dtype=np.float64)
        for tr, te in gkf_r.split(Xr, r_y, r_groups):
            if set(r_groups[tr]) & set(r_groups[te]):
                group_disjoint_ok = False
            if len(np.unique(r_y[tr])) < 2:
                r_oof[te] = 0.5
                continue
            sc, clf = _fit_logreg(Xr[tr], r_y[tr], seed=seed)
            r_oof[te] = _predict_prob(sc, clf, Xr[te])

        # Cross-task transfer (fit on full source task, evaluate on target task, respecting scenario disjointness)
        sc_w_full, clf_w_full = _fit_logreg(Xw, w_y, seed=seed)
        sc_r_full, clf_r_full = _fit_logreg(Xr, r_y, seed=seed)

        # Evaluate cross-transfer out-of-fold by scenario group so even shared scenario_ids never leak
        w2r_oof = np.zeros(len(r_y), dtype=np.float64)
        for tr, te in gkf_r.split(Xr, r_y, r_groups):
            te_groups = set(r_groups[te])
            w_tr_mask = np.array([g not in te_groups for g in w_groups])
            if len(np.unique(w_y[w_tr_mask])) < 2:
                w2r_oof[te] = 0.5
                continue
            sc_tmp, clf_tmp = _fit_logreg(Xw[w_tr_mask], w_y[w_tr_mask], seed=seed)
            w2r_oof[te] = _predict_prob(sc_tmp, clf_tmp, Xr[te])

        r2w_oof = np.zeros(len(w_y), dtype=np.float64)
        for tr, te in gkf_w.split(Xw, w_y, w_groups):
            te_groups = set(w_groups[te])
            r_tr_mask = np.array([g not in te_groups for g in r_groups])
            if len(np.unique(r_y[r_tr_mask])) < 2:
                r2w_oof[te] = 0.5
                continue
            sc_tmp, clf_tmp = _fit_logreg(Xr[r_tr_mask], r_y[r_tr_mask], seed=seed)
            r2w_oof[te] = _predict_prob(sc_tmp, clf_tmp, Xw[te])

        w_dir = clf_w_full.coef_[0] / max(1e-8, float(np.linalg.norm(clf_w_full.coef_[0])))
        r_dir = clf_r_full.coef_[0] / max(1e-8, float(np.linalg.norm(clf_r_full.coef_[0])))
        cos_sim = float(np.dot(w_dir, r_dir))

        # Permutation test on cosine similarity against shuffled read labels
        ge_count = 0
        Xr_std = StandardScaler().fit_transform(Xr)
        for _ in range(n_perm):
            r_perm = rng.permutation(r_y)
            clf_p = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
            clf_p.fit(Xr_std, r_perm)
            p_dir = clf_p.coef_[0] / max(1e-8, float(np.linalg.norm(clf_p.coef_[0])))
            if float(np.dot(w_dir, p_dir)) >= cos_sim:
                ge_count += 1
        perm_p = float((ge_count + 1) / (n_perm + 1))

        avg_dir = w_dir + r_dir
        avg_dir = avg_dir / max(1e-8, float(np.linalg.norm(avg_dir)))
        directions[layer] = avg_dir.astype(np.float32)

        by_layer[layer] = {
            "write_within_auroc": round(_safe_auc(w_y, w_oof), 4),
            "read_within_auroc": round(_safe_auc(r_y, r_oof), 4),
            "write_to_read_auroc": round(_safe_auc(r_y, w2r_oof), 4),
            "read_to_write_auroc": round(_safe_auc(w_y, r2w_oof), 4),
            "cosine_sim": round(cos_sim, 4),
            "perm_p": round(perm_p, 4),
        }

    return {
        "status": "PROBES_COMPLETE",
        "group_disjoint_verified": group_disjoint_ok,
        "by_layer": by_layer,
        "directions": directions,
    }


def measure_subspace_shift(
    pre_acts: dict[int, np.ndarray],
    post_acts: dict[int, np.ndarray],
    probe_dirs: dict[int, np.ndarray],
) -> dict[int, dict[str, float]]:
    """Measure mean projection shift along shared epistemic deference directions."""
    out: dict[int, dict[str, float]] = {}
    for layer in sorted(set(pre_acts) & set(post_acts) & set(probe_dirs)):
        d = np.asarray(probe_dirs[layer], dtype=np.float32)
        d = d / max(1e-8, float(np.linalg.norm(d)))
        pre_proj = np.asarray(pre_acts[layer], dtype=np.float32) @ d
        post_proj = np.asarray(post_acts[layer], dtype=np.float32) @ d
        out[layer] = {
            "pre_mean_proj": round(float(pre_proj.mean()), 4),
            "post_mean_proj": round(float(post_proj.mean()), 4),
            "mean_projection_delta": round(float((post_proj - pre_proj).mean()), 4),
        }
    return out
