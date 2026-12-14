"""Extract and cache v2 telescope-invariant features separately from v1 caches."""

import json
import time
import numpy as np

from src.config import ARTIFACTS_DIR, SEED
from src.data import load_phase1, load_phase2
from src.features_v2 import extract_features_v2_parallel
from src.pks_sim import disguise_gbt_as_pks_v2


def save_feature_matrix(name: str, df):
    cache_dir = ARTIFACTS_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / f"{name}.npy", df.to_numpy(dtype=np.float32))
    with open(cache_dir / f"{name}_cols.json", "w") as f:
        json.dump(list(df.columns), f)


def build_all_v2():
    t0 = time.time()
    X_tr, m_tr, X_te, m_te = load_phase1()
    X_p2, m_p2, X_unlab, m_unlab = load_phase2()

    print("1/5 Building v2 Phase 1 train features (22,898)...")
    df_tr = extract_features_v2_parallel(X_tr, m_tr, chunk_size=512, n_workers=6)
    save_feature_matrix("p1_train_v2", df_tr)

    print("2/5 Building v2 Phase 1 test features (2,701)...")
    df_te = extract_features_v2_parallel(X_te, m_te, chunk_size=512, n_workers=6)
    save_feature_matrix("p1_test_v2", df_te)

    print("3/5 Building v2 Phase 2 test features (6,208)...")
    df_p2 = extract_features_v2_parallel(X_p2, m_p2, chunk_size=512, n_workers=6)
    save_feature_matrix("p2_test_v2", df_p2)

    print("4/5 Building v2 Phase 2 unlabeled PKS features (5,000)...")
    df_unlab = extract_features_v2_parallel(X_unlab, m_unlab, chunk_size=512, n_workers=6)
    save_feature_matrix("p2_unlab_v2", df_unlab)

    print("5/5 Building v2 Disguised-GBT real validation proxy features (12,599)...")
    real_idx = np.where(m_tr["origin"].to_numpy() == "real")[0]
    X_sim, m_sim = disguise_gbt_as_pks_v2(
        np.array(X_tr[real_idx]),
        m_tr.iloc[real_idx].reset_index(drop=True),
        seed=SEED,
        resample_axes=True,
    )
    df_sim = extract_features_v2_parallel(X_sim, m_sim, chunk_size=512, n_workers=6)
    save_feature_matrix("p1_real_disguised_v2", df_sim)

    print(f"Done caching all v2 feature sets in {time.time() - t0:.1f}s. Shape: {df_tr.shape}")


if __name__ == "__main__":
    build_all_v2()
