"""LightGBM training, ablation, threshold calibration, and Phase 1/Phase 2 proxy evaluation."""

import json
import time
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, LABELS, LABEL_TO_IDX, P2_ETI_RATE_GUARD, SEED
from src.data import load_phase1, load_phase2, make_real_cv_folds
from src.metrics import compute_eti_metrics, compute_macro_f1, format_report


def load_cached_features(name: str) -> tuple[np.ndarray, list[str]]:
    cache_dir = ARTIFACTS_DIR / "cache"
    X = np.load(cache_dir / f"{name}.npy")
    with open(cache_dir / f"{name}_cols.json", "r") as f:
        cols = json.load(f)
    return X, cols


def optimize_class_multipliers(probs: np.ndarray, y_true: np.ndarray, max_eti_rate: float | None = None) -> np.ndarray:
    """Coordinate ascent on 9 class probability multipliers to maximize macro-F1."""
    n_classes = probs.shape[1]
    eti_idx = LABEL_TO_IDX["eti_candidate"]
    mult = np.ones(n_classes, dtype=np.float64)
    best_f1 = compute_macro_f1(y_true, (probs * mult).argmax(axis=1))

    grid = np.concatenate([np.linspace(0.3, 1.0, 15), np.linspace(1.05, 2.5, 15)])
    for _ in range(3):
        improved = False
        for c in range(n_classes):
            best_m = mult[c]
            for cand in grid:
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


def run_cv_experiment(
    name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    m_tr: pd.DataFrame,
    X_sim_real: np.ndarray,
    X_p2: np.ndarray,
    X_unlab: np.ndarray,
    cols: list[str],
    lgb_params: dict,
    sample_weights: np.ndarray | None = None,
    use_early_stopping: bool = True,
    calibrate_multipliers: bool = False,
):
    t0 = time.time()
    folds = make_real_cv_folds(m_tr)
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

        fit_kwargs = {}
        if sample_weights is not None:
            fit_kwargs["sample_weight"] = sample_weights[tr_idx]

        if use_early_stopping:
            fit_kwargs["eval_set"] = [(X_tr[va_idx], y_tr[va_idx])]
            fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=100, verbose=False)]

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

    if calibrate_multipliers:
        # Nested out-of-fold calibration: learn multipliers on 4 other folds, evaluate on held-out fold
        p1_pred = np.empty(len(val_all), dtype=int)
        sim_pred = np.empty(len(val_all), dtype=int)
        fold_mults = []
        for fold_id, (_, va_idx) in enumerate(folds):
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
        p1_pred = p1_raw_probs.argmax(axis=1)
        sim_pred = sim_raw_probs.argmax(axis=1)
        p2_pred = p2_probs.argmax(axis=1)
        unlab_pred = unlab_probs.argmax(axis=1)

    p1_f1 = compute_macro_f1(y_val, p1_pred)
    p1_eti = compute_eti_metrics(y_val, p1_pred)
    sim_f1 = compute_macro_f1(y_val, sim_pred)
    sim_eti = compute_eti_metrics(y_val, sim_pred)

    p2_eti_rate = float((p2_pred == LABEL_TO_IDX["eti_candidate"]).mean())
    unlab_eti_rate = float((unlab_pred == LABEL_TO_IDX["eti_candidate"]).mean())
    p2_counts = {LABELS[i]: int((p2_pred == i).sum()) for i in range(len(LABELS))}

    print(f"\n==================== {name} ====================")
    print(f"Elapsed: {time.time() - t0:.1f}s | Mean best_iter: {np.mean(best_iters):.0f}")
    print(f"Phase 1 Real OOF macro-F1 : {p1_f1:.4f} | ETI: recall={p1_eti['eti_recall']:.4f}, fpr={p1_eti['eti_fpr']:.4f}, f1={p1_eti['eti_f1']:.4f}, rate={p1_eti['eti_pred_rate']:.4f}")
    print(f"Disguised-GBT Proxy F1    : {sim_f1:.4f} | ETI: recall={sim_eti['eti_recall']:.4f}, fpr={sim_eti['eti_fpr']:.4f}, f1={sim_eti['eti_f1']:.4f}, rate={sim_eti['eti_pred_rate']:.4f}")
    print(f"Phase 2 Test ETI rate     : {p2_eti_rate:.4f} (Guard < {P2_ETI_RATE_GUARD:.2f}) | Unlab ETI rate: {unlab_eti_rate:.4f}")
    print(f"Phase 2 Test Class Counts : {p2_counts}")

    top_imp = sorted(zip(cols, importances.tolist()), key=lambda x: x[1], reverse=True)[:15]
    print("Top 15 features:", [(c, round(v, 1)) for c, v in top_imp])
    print("\nPhase 1 Real OOF Classification Report:")
    print(format_report(y_val, p1_pred))

    return {
        "name": name,
        "p1_oof_macro_f1": p1_f1,
        "p1_eti": p1_eti,
        "disguised_macro_f1": sim_f1,
        "disguised_eti": sim_eti,
        "p2_eti_rate": p2_eti_rate,
        "unlab_eti_rate": unlab_eti_rate,
        "p2_counts": p2_counts,
        "mean_multipliers": mean_mult.tolist(),
        "oof_p1": oof_p1,
        "oof_sim": oof_sim,
        "p2_probs": p2_probs,
        "unlab_probs": unlab_probs,
        "top_features": top_imp,
    }


def main():
    _, m_tr, _, _ = load_phase1()
    X_tr, cols = load_cached_features("p1_train_v1")
    X_sim, _ = load_cached_features("p1_real_disguised_v1")
    X_p2, _ = load_cached_features("p2_test_v1")
    X_unlab, _ = load_cached_features("p2_unlab_v1")
    y_tr = m_tr["label"].map(LABEL_TO_IDX).to_numpy()

    # 1. Same LightGBM hyperparams as starter (to isolate feature engineering gain!)
    res_v1_bal = run_cv_experiment(
        "v1_features_starter_lgbm_balanced",
        X_tr, y_tr, m_tr, X_sim, X_p2, X_unlab, cols,
        lgb_params={
            "n_estimators": 400,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "class_weight": "balanced",
            "n_jobs": -1,
            "verbose": -1,
        },
        use_early_stopping=False,
        calibrate_multipliers=False,
    )

    # 2. Regularized LightGBM without balanced distortion + nested multiplier calibration
    # Downweight synthetic injected rows slightly (0.7) vs real/instrument_variant (1.0)
    sw = np.ones(len(m_tr), dtype=np.float32)
    sw[m_tr["origin"].isin(["injected_eti", "injected_trap"]).to_numpy()] = 0.7

    res_v1_reg = run_cv_experiment(
        "v1_features_reg_lgbm_unweighted_cal",
        X_tr, y_tr, m_tr, X_sim, X_p2, X_unlab, cols,
        lgb_params={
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
        },
        sample_weights=sw,
        use_early_stopping=True,
        calibrate_multipliers=True,
    )

    summary = []
    for r in [res_v1_bal, res_v1_reg]:
        summary.append({k: v for k, v in r.items() if k not in {"oof_p1", "oof_sim", "p2_probs", "unlab_probs"}})
    with open(ARTIFACTS_DIR / "v1_lgbm_experiments.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
