"""Train and evaluate v2 telescope-invariant LightGBM models with leak-free CV and honest v1 vs v2 comparison."""

import json
import os
import time
import warnings
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.config import ARTIFACTS_DIR, LABELS, LABEL_TO_IDX, P2_ETI_RATE_GUARD, SEED, SUBMISSIONS_DIR
from src.data import compute_parent_real_map, load_phase1, load_phase2, make_parent_grouped_cv_folds, validate_submission
from src.features import extract_features_parallel
from src.metrics import compute_eti_metrics, compute_macro_f1, format_report
from src.pks_sim import disguise_gbt_as_pks_v2
from src.train_lgbm import load_cached_features, optimize_class_multipliers

warnings.filterwarnings("ignore", category=UserWarning)


def adversarial_auc(Xa: np.ndarray, Xb: np.ndarray, cols: list[str], max_n: int = 4000) -> tuple[float, list[tuple[str, float]]]:
    """Measure domain separability (AUC) and top discriminating features between two feature matrices."""
    rng = np.random.default_rng(SEED)
    ia = rng.choice(len(Xa), size=min(len(Xa), max_n), replace=False)
    ib = rng.choice(len(Xb), size=min(len(Xb), max_n), replace=False)
    X_adv = np.vstack([Xa[ia], Xb[ib]])
    y_adv = np.concatenate([np.zeros(len(ia)), np.ones(len(ib))])
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y_adv), dtype=np.float64)
    imps = np.zeros(X_adv.shape[1], dtype=np.float64)
    for f, (tr, va) in enumerate(skf.split(X_adv, y_adv)):
        c = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.05, num_leaves=31, random_state=SEED + f, n_jobs=-1, verbose=-1
        )
        c.fit(X_adv[tr], y_adv[tr])
        oof[va] = c.predict_proba(X_adv[va])[:, 1]
        imps += c.feature_importances_ / 3.0
    auc = float(roc_auc_score(y_adv, oof))
    top = [(cols[j], round(float(imps[j]), 1)) for j in np.argsort(imps)[::-1][:10]]
    return auc, top


def run_leakfree_cv_experiment(
    name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    m_tr: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    X_sim_real: np.ndarray,
    X_p2: np.ndarray,
    X_unlab: np.ndarray,
    cols: list[str],
    lgb_params: dict,
    sample_weights: np.ndarray | None = None,
    calibrate_multipliers: bool = True,
    max_unlab_eti_rate: float | None = 0.04,
):
    t0 = time.time()
    real_mask = (m_tr["origin"] == "real").to_numpy()
    real_indices = np.where(real_mask)[0]
    real_pos_map = {orig_idx: pos for pos, orig_idx in enumerate(real_indices)}

    oof_p1 = np.zeros((len(m_tr), len(LABELS)), dtype=np.float32)
    oof_sim = np.zeros((len(real_indices), len(LABELS)), dtype=np.float32)
    p2_probs = np.zeros((len(X_p2), len(LABELS)), dtype=np.float32)
    unlab_probs = np.zeros((len(X_unlab), len(LABELS)), dtype=np.float32)

    val_all = np.concatenate([va for _, va in folds])
    val_sim_pos = np.array([real_pos_map[idx] for idx in val_all], dtype=int)

    importances = np.zeros(len(cols), dtype=np.float64)
    best_iters = []

    for fold_id, (tr_idx, va_idx) in enumerate(folds):
        params = dict(lgb_params)
        params["random_state"] = SEED + fold_id
        clf = lgb.LGBMClassifier(**params)

        fit_kwargs = {
            "eval_set": [(X_tr[va_idx], y_tr[va_idx])],
            "callbacks": [lgb.early_stopping(stopping_rounds=100, verbose=False)],
        }
        if sample_weights is not None:
            fit_kwargs["sample_weight"] = sample_weights[tr_idx]

        clf.fit(X_tr[tr_idx], y_tr[tr_idx], **fit_kwargs)
        best_iters.append(clf.best_iteration_ if getattr(clf, "best_iteration_", None) else params.get("n_estimators", 400))
        importances += clf.feature_importances_ / len(folds)

        oof_p1[va_idx] = clf.predict_proba(X_tr[va_idx])
        va_sim_pos = np.array([real_pos_map[idx] for idx in va_idx], dtype=int)
        oof_sim[va_sim_pos] = clf.predict_proba(X_sim_real[va_sim_pos])

        p2_probs += clf.predict_proba(X_p2) / len(folds)
        unlab_probs += clf.predict_proba(X_unlab) / len(folds)

    y_val = y_tr[val_all]
    p1_raw_probs = oof_p1[val_all]
    sim_raw_probs = oof_sim[val_sim_pos]

    # Raw argmax metrics (always computed for transparent comparison)
    p1_raw_pred = p1_raw_probs.argmax(axis=1)
    sim_raw_pred = sim_raw_probs.argmax(axis=1)
    p2_raw_pred = p2_probs.argmax(axis=1)
    unlab_raw_pred = unlab_probs.argmax(axis=1)

    if calibrate_multipliers:
        p1_pred = np.empty(len(val_all), dtype=int)
        sim_pred = np.empty(len(val_all), dtype=int)
        fold_mults = []
        for _, va_idx in folds:
            va_mask = np.isin(val_all, va_idx)
            mult_f = optimize_class_multipliers(p1_raw_probs[~va_mask], y_val[~va_mask])
            fold_mults.append(mult_f)
            p1_pred[va_mask] = (p1_raw_probs[va_mask] * mult_f).argmax(axis=1)
            sim_pred[va_mask] = (sim_raw_probs[va_mask] * mult_f).argmax(axis=1)
        mean_mult = np.mean(fold_mults, axis=0)
        p2_pred = (p2_probs * mean_mult).argmax(axis=1)
        unlab_pred = (unlab_probs * mean_mult).argmax(axis=1)
    else:
        mean_mult = np.ones(len(LABELS), dtype=np.float32)
        p1_pred, sim_pred, p2_pred, unlab_pred = p1_raw_pred, sim_raw_pred, p2_raw_pred, unlab_raw_pred

    # Also compute conservative disguised-proxy calibrated multipliers if desired (capped on unlabeled ETI rate)
    eti_idx = LABEL_TO_IDX["eti_candidate"]
    p1_f1 = compute_macro_f1(y_val, p1_pred)
    p1_eti = compute_eti_metrics(y_val, p1_pred)
    sim_f1 = compute_macro_f1(y_val, sim_pred)
    sim_eti = compute_eti_metrics(y_val, sim_pred)

    p1_raw_f1 = compute_macro_f1(y_val, p1_raw_pred)
    sim_raw_f1 = compute_macro_f1(y_val, sim_raw_pred)

    p2_eti_rate = float((p2_pred == eti_idx).mean())
    unlab_eti_rate = float((unlab_pred == eti_idx).mean())
    p2_raw_eti_rate = float((p2_raw_pred == eti_idx).mean())
    unlab_raw_eti_rate = float((unlab_raw_pred == eti_idx).mean())

    p2_counts = {LABELS[i]: int((p2_pred == i).sum()) for i in range(len(LABELS))}
    unlab_counts = {LABELS[i]: int((unlab_pred == i).sum()) for i in range(len(LABELS))}

    p1_report = classification_report(y_val, p1_pred, labels=list(range(len(LABELS))), target_names=LABELS, output_dict=True, zero_division=0)
    sim_report = classification_report(y_val, sim_pred, labels=list(range(len(LABELS))), target_names=LABELS, output_dict=True, zero_division=0)

    print(f"\n==================== {name} ====================")
    print(f"Elapsed: {time.time() - t0:.1f}s | Mean best_iter: {np.mean(best_iters):.0f}")
    print(f"Phase 1 Leak-Free OOF F1  : cal={p1_f1:.4f} (raw={p1_raw_f1:.4f}) | ETI: rec={p1_eti['eti_recall']:.4f}, fpr={p1_eti['eti_fpr']:.4f}, prec={p1_eti['eti_precision']:.4f}, f1={p1_eti['eti_f1']:.4f}")
    print(f"Disguised-GBT v2 Proxy F1 : cal={sim_f1:.4f} (raw={sim_raw_f1:.4f}) | ETI: rec={sim_eti['eti_recall']:.4f}, fpr={sim_eti['eti_fpr']:.4f}, prec={sim_eti['eti_precision']:.4f}, f1={sim_eti['eti_f1']:.4f}")
    print(f"Phase 2 Test ETI rate     : cal={p2_eti_rate:.4f} (raw={p2_raw_eti_rate:.4f}, Guard < {P2_ETI_RATE_GUARD:.2f})")
    print(f"PKS Unlabeled ETI rate    : cal={unlab_eti_rate:.4f} (raw={unlab_raw_eti_rate:.4f})")
    print(f"Phase 2 Test Class Counts : {p2_counts}")
    print("\nPhase 1 Real OOF Classification Report:")
    print(format_report(y_val, p1_pred))
    print("Disguised-GBT v2 Classification Report:")
    print(format_report(y_val, sim_pred))

    top_imp = sorted(zip(cols, importances.tolist()), key=lambda x: x[1], reverse=True)[:15]
    return {
        "name": name,
        "n_features": len(cols),
        "p1_oof_macro_f1": p1_f1,
        "p1_raw_macro_f1": p1_raw_f1,
        "p1_eti": p1_eti,
        "p1_per_class": {lbl: p1_report[lbl] for lbl in LABELS},
        "disguised_v2_macro_f1": sim_f1,
        "disguised_v2_raw_macro_f1": sim_raw_f1,
        "disguised_v2_eti": sim_eti,
        "disguised_v2_per_class": {lbl: sim_report[lbl] for lbl in LABELS},
        "p2_eti_rate": p2_eti_rate,
        "p2_raw_eti_rate": p2_raw_eti_rate,
        "unlab_eti_rate": unlab_eti_rate,
        "unlab_raw_eti_rate": unlab_raw_eti_rate,
        "p2_counts": p2_counts,
        "unlab_counts": unlab_counts,
        "mean_multipliers": mean_mult.tolist(),
        "top_features": top_imp,
    }


def load_or_compute_parent_map(X_raw_tr: np.ndarray, m_tr: pd.DataFrame) -> np.ndarray:
    """Load cached parent-real mapping or compute and cache it."""
    pmap_path = ARTIFACTS_DIR / "cache" / "parent_real_map.npy"
    if pmap_path.exists():
        return np.load(pmap_path)
    parent_idx = compute_parent_real_map(X_raw_tr, m_tr)
    pmap_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(pmap_path, parent_idx)
    return parent_idx


def optimize_pks_multipliers(
    probs: np.ndarray, y_true: np.ndarray, max_eti_mult: float = 0.90, max_eti_rate: float | None = None
) -> np.ndarray:
    """Optimize class multipliers for PKS domain while capping ETI multiplier to protect the Phase 2 guard."""
    n_classes = probs.shape[1]
    eti_idx = LABEL_TO_IDX["eti_candidate"]
    mult = np.ones(n_classes, dtype=np.float64)
    mult[eti_idx] = min(1.0, max_eti_mult)
    best_f1 = compute_macro_f1(y_true, (probs * mult).argmax(axis=1))

    grid = np.concatenate([np.linspace(0.3, 1.0, 15), np.linspace(1.05, 2.5, 15)])
    for _ in range(3):
        improved = False
        for c in range(n_classes):
            best_m = mult[c]
            c_grid = grid[grid <= max_eti_mult] if c == eti_idx else grid
            for cand in c_grid:
                trial = mult.copy()
                trial[c] = cand
                pred = (probs * trial).argmax(axis=1)
                if max_eti_rate is not None and (pred == eti_idx).mean() > max_eti_rate:
                    continue
                f1 = compute_macro_f1(y_true, pred)
                if f1 > best_f1 + 1e-6:
                    best_f1 = f1
                    best_m = cand
                    improved = True
            mult[c] = best_m
        if not improved:
            break
    return mult.astype(np.float32)


def run_domain_augmented_cv_ensemble(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    m_tr: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    X_sim_real: np.ndarray,
    X_p1_test: np.ndarray,
    X_p2_test: np.ndarray,
    X_unlab: np.ndarray,
    cols: list[str],
    model_configs: list[tuple[str, dict]],
    inj_eti_weight: float = 0.05,
    inj_trap_weight: float = 0.50,
    sim_weight: float = 1.2,
    max_pks_eti_mult: float = 0.90,
):
    """Train leak-free parent-grouped LightGBM ensemble using in-fold GBT + Disguised-GBT v2 augmentation."""
    real_mask = (m_tr["origin"] == "real").to_numpy()
    real_indices = np.where(real_mask)[0]
    real_pos_map = {orig_idx: pos for pos, orig_idx in enumerate(real_indices)}
    is_inj_eti = (m_tr["origin"] == "injected_eti").to_numpy()
    is_inj_trap = (m_tr["origin"] == "injected_trap").to_numpy()

    val_all = np.concatenate([va for _, va in folds])
    val_sim_pos = np.array([real_pos_map[idx] for idx in val_all], dtype=int)
    y_val = y_tr[val_all]

    ens_oof_p1 = np.zeros((len(val_all), len(LABELS)), dtype=np.float64)
    ens_oof_sim = np.zeros((len(val_all), len(LABELS)), dtype=np.float64)
    ens_p1_test = np.zeros((len(X_p1_test), len(LABELS)), dtype=np.float64)
    ens_p2_test = np.zeros((len(X_p2_test), len(LABELS)), dtype=np.float64)
    ens_unlab = np.zeros((len(X_unlab), len(LABELS)), dtype=np.float64)
    ens_importances = np.zeros(len(cols), dtype=np.float64)

    member_summaries = []
    fitted_models = []

    for cfg_idx, (cfg_name, base_params) in enumerate(model_configs):
        t0 = time.time()
        oof_p1 = np.zeros((len(m_tr), len(LABELS)), dtype=np.float32)
        oof_sim = np.zeros((len(real_indices), len(LABELS)), dtype=np.float32)
        p1_test_probs = np.zeros((len(X_p1_test), len(LABELS)), dtype=np.float32)
        p2_test_probs = np.zeros((len(X_p2_test), len(LABELS)), dtype=np.float32)
        unlab_probs = np.zeros((len(X_unlab), len(LABELS)), dtype=np.float32)
        imps = np.zeros(len(cols), dtype=np.float64)
        best_iters = []

        for fold_id, (tr_idx, va_idx) in enumerate(folds):
            w_tr = np.ones(len(tr_idx), dtype=np.float32)
            w_tr[is_inj_eti[tr_idx]] = inj_eti_weight
            w_tr[is_inj_trap[tr_idx]] = inj_trap_weight

            tr_real = tr_idx[real_mask[tr_idx]]
            tr_sim_pos = np.array([real_pos_map[idx] for idx in tr_real], dtype=int)

            X_fit = np.vstack([X_tr[tr_idx], X_sim_real[tr_sim_pos]])
            y_fit = np.concatenate([y_tr[tr_idx], y_tr[tr_real]])
            w_fit = np.concatenate([w_tr, np.full(len(tr_real), sim_weight, dtype=np.float32)])

            va_sim_pos = np.array([real_pos_map[idx] for idx in va_idx], dtype=int)
            eval_X = np.vstack([X_tr[va_idx], X_sim_real[va_sim_pos]])
            eval_y = np.concatenate([y_tr[va_idx], y_tr[va_idx]])

            params = dict(base_params)
            model_seed = SEED + cfg_idx * 100 + fold_id
            params["random_state"] = model_seed
            clf = lgb.LGBMClassifier(**params)
            clf.fit(
                X_fit,
                y_fit,
                sample_weight=w_fit,
                eval_set=[(eval_X, eval_y)],
                callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
            )
            best_iter = clf.best_iteration_ if getattr(clf, "best_iteration_", None) else params.get("n_estimators", 2000)
            best_iters.append(best_iter)
            imps += clf.feature_importances_ / len(folds)
            fitted_models.append(
                {
                    "config_name": cfg_name,
                    "cfg_idx": cfg_idx,
                    "fold_id": fold_id,
                    "seed": model_seed,
                    "best_iteration": int(best_iter),
                    "model": clf,
                }
            )

            oof_p1[va_idx] = clf.predict_proba(X_tr[va_idx])
            oof_sim[va_sim_pos] = clf.predict_proba(X_sim_real[va_sim_pos])
            p1_test_probs += clf.predict_proba(X_p1_test) / len(folds)
            p2_test_probs += clf.predict_proba(X_p2_test) / len(folds)
            unlab_probs += clf.predict_proba(X_unlab) / len(folds)

        p1_raw_p = oof_p1[val_all]
        sim_raw_p = oof_sim[val_sim_pos]
        p1_raw_f1 = compute_macro_f1(y_val, p1_raw_p.argmax(axis=1))
        sim_raw_f1 = compute_macro_f1(y_val, sim_raw_p.argmax(axis=1))
        p2_raw_eti = float((p2_test_probs.argmax(axis=1) == LABEL_TO_IDX["eti_candidate"]).mean())
        print(
            f"  [{cfg_name}] {time.time() - t0:.1f}s | iter={np.mean(best_iters):.0f} | "
            f"P1 raw F1={p1_raw_f1:.4f} | Sim raw F1={sim_raw_f1:.4f} | P2 raw ETI={p2_raw_eti:.4f}"
        )
        member_summaries.append(
            {
                "name": cfg_name,
                "mean_best_iter": float(np.mean(best_iters)),
                "p1_raw_macro_f1": p1_raw_f1,
                "disguised_v2_raw_macro_f1": sim_raw_f1,
                "p2_raw_eti_rate": p2_raw_eti,
            }
        )
        ens_oof_p1 += p1_raw_p / len(model_configs)
        ens_oof_sim += sim_raw_p / len(model_configs)
        ens_p1_test += p1_test_probs / len(model_configs)
        ens_p2_test += p2_test_probs / len(model_configs)
        ens_unlab += unlab_probs / len(model_configs)
        ens_importances += imps / len(model_configs)

    # Nested out-of-fold domain-specific calibration: GBT multipliers for Phase 1, PKS-guarded multipliers for Phase 2
    p1_pred = np.empty(len(val_all), dtype=int)
    sim_pred = np.empty(len(val_all), dtype=int)
    mults_p1, mults_p2 = [], []
    for _, va_idx in folds:
        m = np.isin(val_all, va_idx)
        mf1 = optimize_class_multipliers(ens_oof_p1[~m], y_val[~m])
        mf2 = optimize_pks_multipliers(ens_oof_sim[~m], y_val[~m], max_eti_mult=max_pks_eti_mult)
        mults_p1.append(mf1)
        mults_p2.append(mf2)
        p1_pred[m] = (ens_oof_p1[m] * mf1).argmax(axis=1)
        sim_pred[m] = (ens_oof_sim[m] * mf2).argmax(axis=1)

    mean_mult_p1 = np.mean(mults_p1, axis=0)
    mean_mult_p2 = np.mean(mults_p2, axis=0)

    p1_test_pred = (ens_p1_test * mean_mult_p1).argmax(axis=1)
    p2_test_pred = (ens_p2_test * mean_mult_p2).argmax(axis=1)
    unlab_pred = (ens_unlab * mean_mult_p2).argmax(axis=1)

    p1_raw_pred = ens_oof_p1.argmax(axis=1)
    sim_raw_pred = ens_oof_sim.argmax(axis=1)
    p2_raw_pred = ens_p2_test.argmax(axis=1)
    unlab_raw_pred = ens_unlab.argmax(axis=1)

    eti_idx = LABEL_TO_IDX["eti_candidate"]
    p1_f1 = compute_macro_f1(y_val, p1_pred)
    p1_eti = compute_eti_metrics(y_val, p1_pred)
    sim_f1 = compute_macro_f1(y_val, sim_pred)
    sim_eti = compute_eti_metrics(y_val, sim_pred)
    p1_raw_f1 = compute_macro_f1(y_val, p1_raw_pred)
    sim_raw_f1 = compute_macro_f1(y_val, sim_raw_pred)

    p2_eti_rate = float((p2_test_pred == eti_idx).mean())
    unlab_eti_rate = float((unlab_pred == eti_idx).mean())
    p2_raw_eti_rate = float((p2_raw_pred == eti_idx).mean())
    unlab_raw_eti_rate = float((unlab_raw_pred == eti_idx).mean())

    p1_counts = {LABELS[i]: int((p1_test_pred == i).sum()) for i in range(len(LABELS))}
    p2_counts = {LABELS[i]: int((p2_test_pred == i).sum()) for i in range(len(LABELS))}
    unlab_counts = {LABELS[i]: int((unlab_pred == i).sum()) for i in range(len(LABELS))}

    p1_report = classification_report(y_val, p1_pred, labels=list(range(len(LABELS))), target_names=LABELS, output_dict=True, zero_division=0)
    sim_report = classification_report(y_val, sim_pred, labels=list(range(len(LABELS))), target_names=LABELS, output_dict=True, zero_division=0)

    print("\n==================== v2_gbt_sim_ensemble ====================")
    print(f"Phase 1 Leak-Free OOF F1  : cal={p1_f1:.4f} (raw={p1_raw_f1:.4f}) | ETI: rec={p1_eti['eti_recall']:.4f}, fpr={p1_eti['eti_fpr']:.4f}, prec={p1_eti['eti_precision']:.4f}, f1={p1_eti['eti_f1']:.4f}")
    print(f"Disguised-GBT v2 Proxy F1 : cal={sim_f1:.4f} (raw={sim_raw_f1:.4f}) | ETI: rec={sim_eti['eti_recall']:.4f}, fpr={sim_eti['eti_fpr']:.4f}, prec={sim_eti['eti_precision']:.4f}, f1={sim_eti['eti_f1']:.4f}")
    print(f"Phase 2 Test ETI rate     : cal={p2_eti_rate:.4f} (raw={p2_raw_eti_rate:.4f}, Guard < {P2_ETI_RATE_GUARD:.2f})")
    print(f"PKS Unlabeled ETI rate    : cal={unlab_eti_rate:.4f} (raw={unlab_raw_eti_rate:.4f})")
    print(f"Phase 1 Test Class Counts : {p1_counts}")
    print(f"Phase 2 Test Class Counts : {p2_counts}")
    print(f"PKS Unlab Class Counts    : {unlab_counts}")
    print("\nPhase 1 Real OOF Classification Report:")
    print(format_report(y_val, p1_pred))
    print("Disguised-GBT v2 Classification Report:")
    print(format_report(y_val, sim_pred))

    metadata = {
        "n_models": len(fitted_models),
        "n_folds": len(folds),
        "base_seed": SEED,
        "model_configs": [{"name": n, "params": p} for n, p in model_configs],
        "model_seeds": [
            {
                "config_name": m["config_name"],
                "fold_id": m["fold_id"],
                "seed": m["seed"],
                "best_iteration": m["best_iteration"],
            }
            for m in fitted_models
        ],
        "feature_columns": list(cols),
        "labels": list(LABELS),
        "label_to_idx": dict(LABEL_TO_IDX),
        "training_weights": {
            "inj_eti_weight": inj_eti_weight,
            "inj_trap_weight": inj_trap_weight,
            "sim_weight": sim_weight,
        },
        "calibration": {
            "p1_method": "nested_oof_coordinate_ascent",
            "p2_method": "nested_oof_coordinate_ascent_pks_guarded",
            "max_pks_eti_mult": max_pks_eti_mult,
            "p2_eti_rate_guard": P2_ETI_RATE_GUARD,
            "mean_multipliers_p1": mean_mult_p1.tolist(),
            "mean_multipliers_p2": mean_mult_p2.tolist(),
            "fold_multipliers_p1": [m.tolist() for m in mults_p1],
            "fold_multipliers_p2": [m.tolist() for m in mults_p2],
        },
    }

    top_imp = sorted(zip(cols, ens_importances.tolist()), key=lambda x: x[1], reverse=True)[:15]
    summary = {
        "name": "v2_gbt_sim_ensemble",
        "n_features": len(cols),
        "members": member_summaries,
        "p1_oof_macro_f1": p1_f1,
        "p1_raw_macro_f1": p1_raw_f1,
        "p1_eti": p1_eti,
        "p1_per_class": {lbl: p1_report[lbl] for lbl in LABELS},
        "disguised_v2_macro_f1": sim_f1,
        "disguised_v2_raw_macro_f1": sim_raw_f1,
        "disguised_v2_eti": sim_eti,
        "disguised_v2_per_class": {lbl: sim_report[lbl] for lbl in LABELS},
        "p2_eti_rate": p2_eti_rate,
        "p2_raw_eti_rate": p2_raw_eti_rate,
        "unlab_eti_rate": unlab_eti_rate,
        "unlab_raw_eti_rate": unlab_raw_eti_rate,
        "p1_counts": p1_counts,
        "p2_counts": p2_counts,
        "unlab_counts": unlab_counts,
        "mean_multipliers_p1": mean_mult_p1.tolist(),
        "mean_multipliers_p2": mean_mult_p2.tolist(),
        "metadata": metadata,
        "top_features": top_imp,
    }
    artifact_bundle = {
        "models": fitted_models,
        "mean_multipliers_p1": mean_mult_p1.astype(np.float32),
        "mean_multipliers_p2": mean_mult_p2.astype(np.float32),
        "fold_multipliers_p1": [m.astype(np.float32) for m in mults_p1],
        "fold_multipliers_p2": [m.astype(np.float32) for m in mults_p2],
        "metadata": metadata,
    }
    return summary, p1_test_pred, p2_test_pred, artifact_bundle


def predict_from_saved_ensemble(bundle: dict, X: np.ndarray, domain: str = "p1") -> np.ndarray:
    """Predict class indices from a loaded ensemble bundle for domain 'p1' (GBT) or 'p2' (PKS)."""
    models = bundle["models"]
    probs = np.zeros((len(X), len(bundle["metadata"]["labels"])), dtype=np.float64)
    for entry in models:
        probs += entry["model"].predict_proba(X) / len(models)
    mult_key = "mean_multipliers_p1" if domain == "p1" else "mean_multipliers_p2"
    mult = np.asarray(bundle[mult_key], dtype=np.float64)
    return (probs * mult).argmax(axis=1)


def main(rerun_baseline_comparison: bool = False):
    X_raw_tr, m_tr, _, m_te_p1 = load_phase1()
    _, m_te_p2, _, _ = load_phase2()
    y_tr = m_tr["label"].map(LABEL_TO_IDX).to_numpy()
    real_idx = np.where(m_tr["origin"].to_numpy() == "real")[0]

    print("Loading/computing leak-free parent-real mapping...")
    parent_idx = load_or_compute_parent_map(X_raw_tr, m_tr)
    folds_all = make_parent_grouped_cv_folds(m_tr, parent_idx)
    folds_real_only = make_parent_grouped_cv_folds(m_tr, parent_idx, allowed_origins=["real"])

    X_tr_v2, cols_v2 = load_cached_features("p1_train_v2")
    X_te_v2, _ = load_cached_features("p1_test_v2")
    X_p2_v2, _ = load_cached_features("p2_test_v2")
    X_un_v2, _ = load_cached_features("p2_unlab_v2")
    X_sim_v2, _ = load_cached_features("p1_real_disguised_v2")

    exp_path = ARTIFACTS_DIR / "v2_lgbm_experiments.json"
    if exp_path.exists() and not rerun_baseline_comparison:
        with open(exp_path, "r") as f:
            payload = json.load(f)
        base_experiments = [e for e in payload["experiments"] if e["name"] != "v2_gbt_sim_ensemble"]
        adv_payload = payload["adversarial_auc"]
        print(f"Loaded {len(base_experiments)} baseline comparison experiments from {exp_path}")
    else:
        sw = np.ones(len(m_tr), dtype=np.float32)
        sw[m_tr["origin"].isin(["injected_eti", "injected_trap"]).to_numpy()] = 0.7

        reg_params = {
            "n_estimators": 2000,
            "learning_rate": 0.03,
            "num_leaves": 47,
            "min_child_samples": 30,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
            "n_jobs": -1,
            "verbose": -1,
        }

        X_tr_v1, cols_v1 = load_cached_features("p1_train_v1")
        X_te_v1, _ = load_cached_features("p1_test_v1")
        X_p2_v1, _ = load_cached_features("p2_test_v1")
        X_un_v1, _ = load_cached_features("p2_unlab_v1")

        print("Extracting v1 features on disguised_v2 cadences (in-memory) for apples-to-apples v1 vs v2 comparison...")
        X_sim_raw_v2, m_sim_v2 = disguise_gbt_as_pks_v2(
            np.array(X_raw_tr[real_idx]),
            m_tr.iloc[real_idx].reset_index(drop=True),
            seed=SEED,
            resample_axes=True,
        )
        X_sim_v2_with_v1feats = extract_features_parallel(X_sim_raw_v2, m_sim_v2, chunk_size=512, n_workers=6).to_numpy(dtype=np.float32)

        print("\n=== DOMAIN SHIFT DIAGNOSTICS (ADVERSARIAL AUC) ===")
        adv_v1 = {
            "gbt_vs_gbt_test": adversarial_auc(X_tr_v1[real_idx], X_te_v1, cols_v1),
            "gbt_vs_pks_unlab": adversarial_auc(X_tr_v1[real_idx], X_un_v1, cols_v1),
            "disguised_v2_vs_pks_unlab": adversarial_auc(X_sim_v2_with_v1feats, X_un_v1, cols_v1),
            "pks_unlab_vs_p2_test": adversarial_auc(X_un_v1, X_p2_v1, cols_v1),
        }
        adv_v2 = {
            "gbt_vs_gbt_test": adversarial_auc(X_tr_v2[real_idx], X_te_v2, cols_v2),
            "gbt_vs_pks_unlab": adversarial_auc(X_tr_v2[real_idx], X_un_v2, cols_v2),
            "disguised_v2_vs_pks_unlab": adversarial_auc(X_sim_v2, X_un_v2, cols_v2),
            "pks_unlab_vs_p2_test": adversarial_auc(X_un_v2, X_p2_v2, cols_v2),
        }
        for k in adv_v1:
            print(f"  {k:26s} | v1 AUC={adv_v1[k][0]:.4f} (top3={adv_v1[k][1][:3]}) | v2 AUC={adv_v2[k][0]:.4f} (top3={adv_v2[k][1][:3]})")

        base_experiments = [
            run_leakfree_cv_experiment(
                "v1_leakfree_parent_grouped",
                X_tr_v1, y_tr, m_tr, folds_all, X_sim_v2_with_v1feats, X_p2_v1, X_un_v1, cols_v1,
                reg_params, sample_weights=sw, calibrate_multipliers=True,
            ),
            run_leakfree_cv_experiment(
                "v2_leakfree_parent_grouped_all",
                X_tr_v2, y_tr, m_tr, folds_all, X_sim_v2, X_p2_v2, X_un_v2, cols_v2,
                reg_params, sample_weights=sw, calibrate_multipliers=True,
            ),
            run_leakfree_cv_experiment(
                "v2_leakfree_real_only",
                X_tr_v2, y_tr, m_tr, folds_real_only, X_sim_v2, X_p2_v2, X_un_v2, cols_v2,
                reg_params, sample_weights=None, calibrate_multipliers=True,
            ),
        ]

        top_shift_v2 = {c for c, _ in adv_v2["gbt_vs_pks_unlab"][1][:6]}
        clean_idx = [i for i, c in enumerate(cols_v2) if c not in top_shift_v2]
        clean_cols = [cols_v2[i] for i in clean_idx]
        clean_auc, _ = adversarial_auc(X_tr_v2[real_idx][:, clean_idx], X_un_v2[:, clean_idx], clean_cols)
        print(f"\nDropping top-6 shifted v2 cols {sorted(top_shift_v2)}: GBT vs PKS_unlab AUC={clean_auc:.4f}")
        base_experiments.append(
            run_leakfree_cv_experiment(
                "v2_leakfree_domain_cleaned",
                X_tr_v2[:, clean_idx], y_tr, m_tr, folds_all, X_sim_v2[:, clean_idx], X_p2_v2[:, clean_idx], X_un_v2[:, clean_idx],
                clean_cols, reg_params, sample_weights=sw, calibrate_multipliers=True,
            )
        )
        adv_payload = {
            "v1": {k: {"auc": v[0], "top10": v[1]} for k, v in adv_v1.items()},
            "v2": {k: {"auc": v[0], "top10": v[1]} for k, v in adv_v2.items()},
            "v2_domain_cleaned_dropped": sorted(top_shift_v2),
            "v2_domain_cleaned_gbt_vs_pks_auc": clean_auc,
        }

    # Final leak-free domain-augmented v2 ensemble
    model_configs = [
        (
            "lgb_l47",
            {
                "n_estimators": 2000, "learning_rate": 0.03, "num_leaves": 47,
                "min_child_samples": 30, "subsample": 0.85, "subsample_freq": 1,
                "colsample_bytree": 0.6, "reg_alpha": 0.5, "reg_lambda": 2.0,
                "deterministic": True, "force_col_wise": True,
                "n_jobs": -1, "verbose": -1,
            },
        ),
        (
            "lgb_l31",
            {
                "n_estimators": 2200, "learning_rate": 0.025, "num_leaves": 31,
                "min_child_samples": 40, "subsample": 0.80, "subsample_freq": 1,
                "colsample_bytree": 0.5, "reg_alpha": 1.0, "reg_lambda": 4.0,
                "deterministic": True, "force_col_wise": True,
                "n_jobs": -1, "verbose": -1,
            },
        ),
        (
            "lgb_l40_col045",
            {
                "n_estimators": 2200, "learning_rate": 0.025, "num_leaves": 40,
                "min_child_samples": 35, "subsample": 0.85, "subsample_freq": 1,
                "colsample_bytree": 0.45, "reg_alpha": 0.8, "reg_lambda": 3.0,
                "deterministic": True, "force_col_wise": True,
                "n_jobs": -1, "verbose": -1,
            },
        ),
    ]

    print("\nTraining leak-free domain-augmented v2 ensemble (GBT + Disguised-GBT v2 in-fold)...")
    ens_summary, p1_test_pred, p2_test_pred, artifact_bundle = run_domain_augmented_cv_ensemble(
        X_tr_v2,
        y_tr,
        m_tr,
        folds_all,
        X_sim_v2,
        X_te_v2,
        X_p2_v2,
        X_un_v2,
        cols_v2,
        model_configs=model_configs,
        inj_eti_weight=0.05,
        inj_trap_weight=0.50,
        sim_weight=1.2,
        max_pks_eti_mult=0.90,
    )

    # Guarded verification before replacing existing artifacts or submissions
    p2_eti_rate = ens_summary["p2_eti_rate"]
    assert p2_eti_rate < P2_ETI_RATE_GUARD, (
        f"Phase 2 ETI rate {p2_eti_rate:.4f} violates guard < {P2_ETI_RATE_GUARD:.2f}; aborting artifact & submission write!"
    )

    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    sub_p1 = pd.DataFrame({"id": m_te_p1["id"], "label": [LABELS[i] for i in p1_test_pred]})
    sub_p2 = pd.DataFrame({"id": m_te_p2["id"], "label": [LABELS[i] for i in p2_test_pred]})
    validate_submission(sub_p1, m_te_p1, name="phase1_submission")
    validate_submission(sub_p2, m_te_p2, name="phase2_submission")

    # Stage model bundle, verify reload & exact prediction match, then atomically commit files
    model_path = ARTIFACTS_DIR / "v2_lgbm_ensemble.joblib"
    model_tmp = ARTIFACTS_DIR / "v2_lgbm_ensemble.joblib.tmp"
    joblib.dump(artifact_bundle, model_tmp, compress=3)
    loaded_bundle = joblib.load(model_tmp)
    assert len(loaded_bundle["models"]) == 15
    assert np.array_equal(predict_from_saved_ensemble(loaded_bundle, X_te_v2, "p1"), p1_test_pred)
    assert np.array_equal(predict_from_saved_ensemble(loaded_bundle, X_p2_v2, "p2"), p2_test_pred)
    os.replace(model_tmp, model_path)
    print(f"Saved and verified model bundle: {model_path} ({len(loaded_bundle['models'])} LightGBM models)")

    payload = {
        "adversarial_auc": adv_payload,
        "experiments": base_experiments + [ens_summary],
    }
    exp_tmp = ARTIFACTS_DIR / "v2_lgbm_experiments.json.tmp"
    with open(exp_tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(exp_tmp, exp_path)
    print(f"Saved {exp_path}")

    p1_path = SUBMISSIONS_DIR / "phase1_submission.csv"
    p2_path = SUBMISSIONS_DIR / "phase2_submission.csv"
    p1_tmp = SUBMISSIONS_DIR / "phase1_submission.csv.tmp"
    p2_tmp = SUBMISSIONS_DIR / "phase2_submission.csv.tmp"
    sub_p1.to_csv(p1_tmp, index=False)
    sub_p2.to_csv(p2_tmp, index=False)
    os.replace(p1_tmp, p1_path)
    os.replace(p2_tmp, p2_path)
    print(f"Saved and validated submissions: {p1_path} ({len(sub_p1)} rows) and {p2_path} ({len(sub_p2)} rows)")


if __name__ == "__main__":
    main()
