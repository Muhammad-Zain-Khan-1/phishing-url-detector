import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

# Reuse our single-source helpers from earlier phases (DRY; identical folds & metrics).
from src.eda import defang_url
from src.features import ALL_FEATURES, HOST_ONLY_FEATURES, extract_features_batch
from src.train_baseline import (
    N_SPLITS,
    RANDOM_STATE,
    SANITY_PROBE_URLS,
    evaluate_with_cv,
    load_training_data,
    make_logreg_pipeline,
)


# ==============================================================================
# BLOCK 1: MODEL FACTORIES (Fresh untrained model per CV fold)
# Note: Tree models do NOT need StandardScaler because splits depend only on
# value ordering, not feature scale.
# ==============================================================================
def make_random_forest():
    """Parallel ensemble (Bagging): 100 regularized trees to limit overfitting & RAM."""
    return RandomForestClassifier(
        n_estimators=100,        # Number of independent trees in the forest
        max_depth=20,            # Cap depth so trees stay lean on 8 GB RAM
        min_samples_leaf=2,      # Require >=2 rows per leaf to reduce memorization
        max_features="sqrt",     # Random feature subset per split for diversity
        random_state=RANDOM_STATE,
        n_jobs=-1,               # Use all CPU cores (threads share memory in sklearn RF)
    )


def make_hist_gbm():
    """Sequential ensemble (Boosting): fast histogram-binned gradient boosted trees."""
    return HistGradientBoostingClassifier(
        max_iter=200,            # Up to 200 sequential error-correcting trees
        learning_rate=0.05,      # Smaller step size pairs smoothly with 200 trees
        max_leaf_nodes=31,       # Controls each tree's complexity (default = 31)
        min_samples_leaf=20,     # Prevents tiny overfitted leaves
        early_stopping=False,    # Disable auto 10% random split (keeps grouping leak-free)
        random_state=RANDOM_STATE,
    )


# ==============================================================================
# BLOCK 2: DEFINE THE 6 EXPERIMENTS (3 model families x 2 feature tracks)
# ==============================================================================
EXPERIMENTS = [
    # --- Track A: All 17 features (includes https/www/path shortcuts) ---
    ("LogReg - Track A (17)",       make_logreg_pipeline, ALL_FEATURES),
    ("RandomForest - Track A (17)", make_random_forest,   ALL_FEATURES),
    ("HistGBM - Track A (17)",      make_hist_gbm,        ALL_FEATURES),
    # --- Track B: 10 host-only features (shortcut-resistant) ---
    ("LogReg - Track B (10)",       make_logreg_pipeline, HOST_ONLY_FEATURES),
    ("RandomForest - Track B (10)", make_random_forest,   HOST_ONLY_FEATURES),
    ("HistGBM - Track B (10)",      make_hist_gbm,        HOST_ONLY_FEATURES),
]


# ==============================================================================
# BLOCK 3: SIDE-BY-SIDE SANITY PROBE (Checks real-world deep safe URLs)
# Compares all 3 Track B models + Track A HistGBM (to test if trees fix shortcuts).
# ==============================================================================
def run_model_probe(X_all, y, results):
    """Fit 4 diagnostic models on train.csv and score 6 illustrative URLs (NOT a benchmark)."""
    print("\n=== SANITY PROBE (6 illustrative URLs - NOT an official benchmark) ===")
    probe_df = extract_features_batch([url for _, url in SANITY_PROBE_URLS])

    # Fit Track A HistGBM to confirm whether non-linear trees still fall for shortcuts.
    m_hgb_a = make_hist_gbm()
    m_hgb_a.fit(X_all[ALL_FEATURES], y)
    p_hgb_a = m_hgb_a.predict_proba(probe_df[ALL_FEATURES])[:, 1]
    t_hgb_a = results["HistGBM - Track A (17)"]["thresh_1pct"]

    # Fit all 3 Track B (shortcut-free) models for side-by-side comparison.
    m_lr_b = make_logreg_pipeline()
    m_lr_b.fit(X_all[HOST_ONLY_FEATURES], y)
    p_lr_b = m_lr_b.predict_proba(probe_df[HOST_ONLY_FEATURES])[:, 1]
    t_lr_b = results["LogReg - Track B (10)"]["thresh_1pct"]

    m_rf_b = make_random_forest()
    m_rf_b.fit(X_all[HOST_ONLY_FEATURES], y)
    p_rf_b = m_rf_b.predict_proba(probe_df[HOST_ONLY_FEATURES])[:, 1]
    t_rf_b = results["RandomForest - Track B (10)"]["thresh_1pct"]

    m_hgb_b = make_hist_gbm()
    m_hgb_b.fit(X_all[HOST_ONLY_FEATURES], y)
    p_hgb_b = m_hgb_b.predict_proba(probe_df[HOST_ONLY_FEATURES])[:, 1]
    t_hgb_b = results["HistGBM - Track B (10)"]["thresh_1pct"]

    # Print formatted table with defanged URLs.
    header = (
        f"  {'Label':18s} | {'HGB-A(17)':14s} | {'LR-B(10)':14s} | "
        f"{'RF-B(10)':14s} | {'HGB-B(10)':14s} | Defanged URL"
    )
    print(header)
    print("  " + "-" * (len(header) + 18))

    def fmt(prob, thresh):
        tag = "FLAG" if prob >= thresh else "OK  "
        return f"{prob*100:5.1f}% [{tag}]"

    for i, (label, url) in enumerate(SANITY_PROBE_URLS):
        print(
            f"  {label:18s} | {fmt(p_hgb_a[i], t_hgb_a):14s} | "
            f"{fmt(p_lr_b[i], t_lr_b):14s} | {fmt(p_rf_b[i], t_rf_b):14s} | "
            f"{fmt(p_hgb_b[i], t_hgb_b):14s} | {defang_url(url)}"
        )


# ==============================================================================
# BLOCK 4: MAIN ENTRYPOINT (Builds ONE shared fold set & evaluates all 6 models)
# ==============================================================================
def main():
    # Step 1: Load train.csv only and extract all 17 features once.
    X_all, y, groups, hard_mask = load_training_data()

    # Step 2: Create ONE shared 5-fold StratifiedGroupKFold split and assert 0 leakage.
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(sgkf.split(X_all, y, groups=groups))
    for fold_num, (train_idx, val_idx) in enumerate(folds, start=1):
        overlap = len(set(groups[train_idx]) & set(groups[val_idx]))
        assert overlap == 0, f"Host leakage in fold {fold_num}: {overlap}"
    print(f"[OK] Built {N_SPLITS} shared StratifiedGroupKFold splits (0 leaked hosts)")

    # Step 3: Evaluate every model x feature track on the exact same folds.
    results = {}
    for name, factory, feature_cols in EXPERIMENTS:
        res = evaluate_with_cv(
            name=name,
            model_factory=factory,
            X=X_all[feature_cols],
            y=y,
            folds=folds,
            hard_mask=hard_mask,
        )
        results[name] = res

    # Step 4: Print side-by-side summary table comparing all 6 runs.
    print("\n=== 5-FOLD CV MODEL COMPARISON (train.csv ONLY) ===")
    print(
        f"  {'Model':28s} | {'ROC-AUC':7s} | {'PR-AUC':7s} | "
        f"{'Rec@1%FPR':9s} | {'t@1%FPR':7s} | {'Hard Rec':8s}"
    )
    print("  " + "-" * 80)
    for name, _, _ in EXPERIMENTS:
        r = results[name]
        print(
            f"  {r['name']:28s} | {r['roc_auc']:7.4f} | {r['pr_auc']:7.4f} | "
            f"{r['rec_1pct']*100:8.2f}% | {r['thresh_1pct']:7.4f} | {r['hard_rec_1pct']*100:7.2f}%"
        )

    # Step 5: Run real-world sanity check on 6 illustrative URLs.
    run_model_probe(X_all, y, results)


if __name__ == "__main__":
    main()
