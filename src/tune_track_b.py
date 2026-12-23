import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

# Reuse project paths, defanger, Track B features, and shared baseline helpers.
from src.eda import PROJECT_ROOT, defang_url
from src.features import HOST_ONLY_FEATURES, extract_features_batch
from src.train_baseline import (
    MAX_FPR,
    N_SPLITS,
    RANDOM_STATE,
    SANITY_PROBE_URLS,
    load_training_data,
    recall_at_max_fpr,
)


# ==============================================================================
# BLOCK 1: OUTPUT PATHS (Saved under models/, which is ignored by .gitignore)
# ==============================================================================
MODELS_DIR = PROJECT_ROOT / "models"
CANDIDATE_MODEL_PATH = MODELS_DIR / "track_b_candidate.joblib"
CANDIDATE_META_PATH = MODELS_DIR / "track_b_metadata.json"


# ==============================================================================
# BLOCK 2: LIGHTWEIGHT TUNING CANDIDATES (4 RandomForest + 4 HistGBM)
# Every config keeps early_stopping=False (HistGBM) and fixed random_state
# so host-grouped CV stays strictly leak-free and reproducible.
# ==============================================================================
CANDIDATES = [
    # --- RandomForest family (Bagging: parallel trees) ---
    {
        "name": "RF_d20_leaf2_n100",
        "family": "RandomForest",
        "params": {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 2, "max_features": "sqrt"},
    },
    {
        "name": "RF_d16_leaf5_n150",
        "family": "RandomForest",
        "params": {"n_estimators": 150, "max_depth": 16, "min_samples_leaf": 5, "max_features": "sqrt"},
    },
    {
        "name": "RF_d24_leaf4_n150",
        "family": "RandomForest",
        "params": {"n_estimators": 150, "max_depth": 24, "min_samples_leaf": 4, "max_features": "sqrt"},
    },
    {
        "name": "RF_d18_leaf10_n150",
        "family": "RandomForest",
        "params": {"n_estimators": 150, "max_depth": 18, "min_samples_leaf": 10, "max_features": "sqrt"},
    },
    # --- HistGBM family (Boosting: sequential error-correcting trees) ---
    {
        "name": "HGB_lr05_iter200_l31",
        "family": "HistGBM",
        "params": {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 0.0},
    },
    {
        "name": "HGB_lr05_iter300_l31_l2",
        "family": "HistGBM",
        "params": {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 30, "l2_regularization": 1.0},
    },
    {
        "name": "HGB_lr03_iter400_l31_l2",
        "family": "HistGBM",
        "params": {"max_iter": 400, "learning_rate": 0.03, "max_leaf_nodes": 31, "min_samples_leaf": 40, "l2_regularization": 5.0},
    },
    {
        "name": "HGB_lr05_iter250_l63_l2",
        "family": "HistGBM",
        "params": {"max_iter": 250, "learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 50, "l2_regularization": 1.0},
    },
]


# ==============================================================================
# BLOCK 3: MODEL BUILDER (Turns a config dict into a fresh untrained estimator)
# ==============================================================================
def build_model(config):
    """Instantiate a fresh RandomForest or HistGBM model from its config dict."""
    if config["family"] == "RandomForest":
        return RandomForestClassifier(
            **config["params"],
            random_state=RANDOM_STATE,
            n_jobs=-1,  # Use all CPU cores for faster training
        )
    if config["family"] == "HistGBM":
        return HistGradientBoostingClassifier(
            **config["params"],
            early_stopping=False,  # Keep grouping leak-free (no hidden 10% random split)
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown model family: {config['family']}")


# ==============================================================================
# BLOCK 4: EVALUATE ONE CANDIDATE ACROSS ALL 5 SHARED FOLDS
# Measures ranking (AUC), target Recall@1%FPR, calibration (Brier/LogLoss),
# hard-subset recall, and per-fold threshold stability.
# ==============================================================================
def evaluate_candidate(config, X_track_b, y, folds, hard_mask):
    """Run 5-fold StratifiedGroupKFold CV for one candidate and return all metrics."""
    t0 = time.perf_counter()

    # Fill with NaN so the assert below proves every single row got predicted once.
    oof_probs = np.full(len(y), np.nan, dtype=float)
    fold_thresholds = []
    fold_recalls = []

    for train_idx, val_idx in folds:
        model = build_model(config)
        model.fit(X_track_b.iloc[train_idx], y[train_idx])

        val_probs = model.predict_proba(X_track_b.iloc[val_idx])[:, 1]
        oof_probs[val_idx] = val_probs

        # Measure how steady the 1%-FPR cutoff and Recall stay from fold to fold.
        f_rec, _, f_thresh = recall_at_max_fpr(y[val_idx], val_probs, max_fpr=MAX_FPR)
        fold_recalls.append(f_rec)
        fold_thresholds.append(f_thresh)

    assert not np.isnan(oof_probs).any(), f"Missing OOF predictions for {config['name']}"
    elapsed = time.perf_counter() - t0

    # Overall threshold-independent ranking metrics.
    roc_auc = float(roc_auc_score(y, oof_probs))
    pr_auc = float(average_precision_score(y, oof_probs))

    # Probability calibration quality (lower = better).
    brier = float(brier_score_loss(y, oof_probs))
    logloss = float(log_loss(y, oof_probs))

    # Operational metric from SCOPE.md: max Recall while keeping FPR <= 1.0%.
    rec_1pct, fpr_1pct, thresh_1pct = recall_at_max_fpr(y, oof_probs, max_fpr=MAX_FPR)

    # Hard-subset Recall: bare https://www.<host> phishing URLs ONLY (501 train rows).
    hard_phish_mask = hard_mask & (y == 1)
    hard_rec_1pct = float((oof_probs[hard_phish_mask] >= thresh_1pct).mean())

    return {
        "name": config["name"],
        "family": config["family"],
        "params": config["params"],
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "log_loss": logloss,
        "rec_1pct": rec_1pct,
        "fpr_1pct": fpr_1pct,
        "thresh_1pct": thresh_1pct,
        "hard_rec_1pct": hard_rec_1pct,
        "fold_rec_mean": float(np.mean(fold_recalls)),
        "fold_rec_std": float(np.std(fold_recalls)),
        "fold_thresh_mean": float(np.mean(fold_thresholds)),
        "fold_thresh_std": float(np.std(fold_thresholds)),
        "time_s": round(elapsed, 2),
    }


# ==============================================================================
# BLOCK 5: PRINT COMPARISON TABLE & PICK WINNER (Transparent Selection Rule)
# Rule: Highest Rec@1%FPR; tie-break by higher PR-AUC, then lower Brier score.
# ==============================================================================
def rank_and_print_results(all_results):
    """Sort all 8 configs by our explicit selection rule and display summary table."""
    ranked = sorted(
        all_results,
        key=lambda r: (round(r["rec_1pct"], 6), round(r["pr_auc"], 6), -round(r["brier"], 6)),
        reverse=True,
    )

    print("\n=== TRACK B (10 HOST-ONLY FEATURES) 5-FOLD CV TUNING RESULTS ===")
    print(
        f"  {'Rank':4s} | {'Config':24s} | {'ROC-AUC':7s} | {'PR-AUC':7s} | "
        f"{'Rec@1%':7s} | {'Hard':6s} | {'Brier':6s} | {'LogLoss':7s} | {'t@1%':6s} | {'Time':5s}"
    )
    print("  " + "-" * 112)
    for idx, r in enumerate(ranked, start=1):
        print(
            f"  #{idx:<3d} | {r['name']:24s} | {r['roc_auc']:7.4f} | {r['pr_auc']:7.4f} | "
            f"{r['rec_1pct']*100:6.2f}% | {r['hard_rec_1pct']*100:5.2f}% | "
            f"{r['brier']:6.4f} | {r['log_loss']:7.4f} | {r['thresh_1pct']:6.4f} | {r['time_s']:4.1f}s"
        )

    winner = ranked[0]
    best_rf = next(r for r in ranked if r["family"] == "RandomForest")
    best_hgb = next(r for r in ranked if r["family"] == "HistGBM")

    print("\n=== BEST OF EACH FAMILY ===")
    print(f"  Best RandomForest : {best_rf['name']} -> Rec@1%={best_rf['rec_1pct']*100:.2f}% | AUC={best_rf['roc_auc']:.4f} | Brier={best_rf['brier']:.4f}")
    print(f"  Best HistGBM      : {best_hgb['name']} -> Rec@1%={best_hgb['rec_1pct']*100:.2f}% | AUC={best_hgb['roc_auc']:.4f} | Brier={best_hgb['brier']:.4f}")
    print(f"\n[WINNER] {winner['name']} ({winner['family']})")
    print(
        f"  Fold stability -> Rec@1%: {winner['fold_rec_mean']*100:.2f}% +/- {winner['fold_rec_std']*100:.2f}% | "
        f"Threshold: {winner['fold_thresh_mean']:.4f} +/- {winner['fold_thresh_std']:.4f}"
    )
    return winner, ranked


# ==============================================================================
# BLOCK 6: REFIT WINNER, SAVE TO DISK, RELOAD, AND RUN SANITY PROBE
# Note: Saves ONLY to models/ using train.csv; test.csv stays locked for Phase 8!
# ==============================================================================
def save_and_verify_winner(winner, X_track_b, y):
    """Refit winning config on full train.csv, save joblib + JSON, reload, and probe."""
    # Refit on ALL 188,295 train.csv rows (never test.csv!).
    t0 = time.perf_counter()
    final_model = build_model(winner)
    final_model.fit(X_track_b, y)
    refit_s = time.perf_counter() - t0

    # Save compressed model binary + human-readable metadata JSON.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, CANDIDATE_MODEL_PATH, compress=3)
    size_mb = round(CANDIDATE_MODEL_PATH.stat().st_size / (1024 * 1024), 3)

    metadata = {
        "model_name": winner["name"],
        "model_family": winner["family"],
        "feature_track": "Track B (HOST_ONLY_FEATURES)",
        "feature_names": HOST_ONLY_FEATURES,
        "best_params": winner["params"],
        "random_state": RANDOM_STATE,
        "train_rows": int(len(y)),
        "threshold_1pct_fpr": winner["thresh_1pct"],
        "max_fpr_target": MAX_FPR,
        "cv_metrics_oof": {
            "roc_auc": round(winner["roc_auc"], 6),
            "pr_auc": round(winner["pr_auc"], 6),
            "brier": round(winner["brier"], 6),
            "log_loss": round(winner["log_loss"], 6),
            "recall_at_1pct_fpr": round(winner["rec_1pct"], 6),
            "actual_fpr": round(winner["fpr_1pct"], 6),
            "hard_phish_recall": round(winner["hard_rec_1pct"], 6),
            "fold_recall_mean": round(winner["fold_rec_mean"], 6),
            "fold_recall_std": round(winner["fold_rec_std"], 6),
            "fold_threshold_mean": round(winner["fold_thresh_mean"], 6),
            "fold_threshold_std": round(winner["fold_thresh_std"], 6),
        },
        "refit_seconds": round(refit_s, 2),
        "model_size_mb": size_mb,
        "selection_rule": "Highest OOF Recall@FPR<=1% (tie-break: PR-AUC, then lower Brier)",
        "test_set_touched": False,
    }
    CANDIDATE_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {CANDIDATE_MODEL_PATH} ({size_mb:.3f} MB, refit in {refit_s:.2f}s)")
    print(f"[SAVED] {CANDIDATE_META_PATH}")

    # Reload straight from disk to prove serialization works cleanly end-to-end.
    reloaded_model = joblib.load(CANDIDATE_MODEL_PATH)
    probe_df = extract_features_batch([url for _, url in SANITY_PROBE_URLS])
    probs = reloaded_model.predict_proba(probe_df[HOST_ONLY_FEATURES])[:, 1]
    thresh = winner["thresh_1pct"]

    print(f"\n=== RELOADED MODEL SANITY PROBE (t={thresh:.4f}, 6 illustrative URLs) ===")
    for i, (label, url) in enumerate(SANITY_PROBE_URLS):
        tag = "FLAG" if probs[i] >= thresh else "OK  "
        print(f"  {label:18s} | {probs[i]*100:6.2f}% [{tag}] | {defang_url(url)}")


# ==============================================================================
# BLOCK 7: MAIN ENTRYPOINT
# ==============================================================================
def main():
    # Step 1: Load train.csv and keep strictly the 10 Track B host-only features.
    X_all, y, groups, hard_mask = load_training_data()
    X_track_b = X_all[HOST_ONLY_FEATURES]

    # Step 2: Build ONE shared 5-fold StratifiedGroupKFold split and assert 0 leakage.
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(sgkf.split(X_track_b, y, groups=groups))
    for fold_num, (train_idx, val_idx) in enumerate(folds, start=1):
        overlap = len(set(groups[train_idx]) & set(groups[val_idx]))
        assert overlap == 0, f"Host leakage in fold {fold_num}: {overlap}"
    print(f"[OK] Built {N_SPLITS} shared StratifiedGroupKFold splits (0 leaked hosts)")

    # Step 3: Evaluate all 8 Track B candidates sequentially (low RAM overhead).
    all_results = []
    for i, cfg in enumerate(CANDIDATES, start=1):
        print(f"[{i}/{len(CANDIDATES)}] Evaluating {cfg['name']} ...", flush=True)
        res = evaluate_candidate(cfg, X_track_b, y, folds, hard_mask)
        print(
            f"      -> Rec@1%={res['rec_1pct']*100:.2f}% | AUC={res['roc_auc']:.4f} | "
            f"Brier={res['brier']:.4f} | t={res['thresh_1pct']:.4f} ({res['time_s']:.1f}s)"
        )
        all_results.append(res)

    # Step 4: Rank results, announce winner, refit on train.csv, and save artifacts.
    winner, _ = rank_and_print_results(all_results)
    save_and_verify_winner(winner, X_track_b, y)


if __name__ == "__main__":
    main()
