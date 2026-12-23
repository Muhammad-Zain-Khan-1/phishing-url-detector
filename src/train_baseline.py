import time
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Reuse our single-source project path, defanger, and feature extractor.
from src.eda import PROJECT_ROOT, defang_url
from src.features import ALL_FEATURES, HOST_ONLY_FEATURES, extract_features_batch


# ==============================================================================
# BLOCK 1: CONFIGURATION (Keep key settings in one place at the top)
# ==============================================================================
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
N_SPLITS = 5         # 5-fold cross-validation inside train.csv only
RANDOM_STATE = 42    # Fixed seed so results stay reproducible every run
MAX_FPR = 0.01       # Target from SCOPE.md: at most 1% False Positive Rate

# 6 illustrative URLs to sanity-check real-world behavior (inert text, no web calls).
SANITY_PROBE_URLS = [
    ("Safe bare www", "https://www.google.com"),
    ("Safe deep (Wiki)", "https://en.wikipedia.org/wiki/Phishing"),
    ("Safe deep (GitHub)", "https://github.com/scikit-learn/scikit-learn"),
    ("Safe deep (Python)", "https://docs.python.org/3/library/urllib.parse.html"),
    ("Phish obvious", "http://secure-paypal-login.verify-account.xyz/auth"),
    ("Phish bare www", "https://www.secure-paypal-login-1234.com"),
]


# ==============================================================================
# BLOCK 2: LOAD TRAINING DATA & BUILD FEATURES (test.csv stays untouched)
# ==============================================================================
def load_training_data():
    """Load train.csv only, extract all 17 lexical features, and pull CV metadata."""
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Missing {TRAIN_PATH}. Run src.prepare_data first.")

    # Load only the columns we need (metadata columns are NEVER passed to the model).
    usecols = ["url", "is_phishing", "host_clean", "is_bare_https_www"]
    df = pd.read_csv(TRAIN_PATH, usecols=usecols)

    # Convert every raw URL string into our 17 numeric features using src/features.py.
    t0 = time.perf_counter()
    X_all = extract_features_batch(df["url"])
    elapsed = time.perf_counter() - t0
    print(f"[OK] Loaded train.csv: {len(df):,} rows | Extracted {X_all.shape[1]} features in {elapsed:.2f}s")

    # Separate target labels (y), grouping keys (host_clean), and hard-subset tag.
    y = df["is_phishing"].to_numpy()
    groups = df["host_clean"].to_numpy()
    hard_mask = (df["is_bare_https_www"] == 1).to_numpy()
    return X_all, y, groups, hard_mask


# ==============================================================================
# BLOCK 3: MODEL FACTORIES (Fresh untrained model per fold)
# ==============================================================================
def make_dummy_model():
    """Always predicts the most frequent class (legit = 0) as a sanity floor."""
    return DummyClassifier(strategy="most_frequent")


def make_logreg_pipeline():
    """Scale features INSIDE each fold, then fit Logistic Regression."""
    # Pipeline ensures StandardScaler only learns mean/std from training folds (no leakage).
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


# ==============================================================================
# BLOCK 4: METRIC HELPER (Find best Recall while keeping FPR <= 1%)
# ==============================================================================
def recall_at_max_fpr(y_true, y_prob, max_fpr=MAX_FPR):
    """Return (recall, actual_fpr, threshold) for the highest Recall with FPR <= max_fpr."""
    # roc_curve tries every useful probability cutoff and sorts FPR from 0.0 to 1.0.
    fprs, tprs, thresholds = roc_curve(y_true, y_prob)

    # Keep only cutoffs whose False Positive Rate stays at or below our budget (1%).
    allowed_indices = np.where(fprs <= max_fpr)[0]
    best_idx = allowed_indices[-1]  # Last allowed point gives the highest Recall (TPR).

    return float(tprs[best_idx]), float(fprs[best_idx]), float(thresholds[best_idx])


# ==============================================================================
# BLOCK 5: 5-FOLD STRATIFIED GROUP CV LOOP (Zero host leakage across folds)
# ==============================================================================
def evaluate_with_cv(name, model_factory, X, y, folds, hard_mask):
    """Run CV using pre-built folds, compute out-of-fold metrics, and return summary."""
    t0 = time.perf_counter()

    # Fill with NaN first so our assert proves EVERY row gets predicted exactly once.
    oof_probs = np.full(len(y), np.nan, dtype=float)

    for fold_num, (train_idx, val_idx) in enumerate(folds, start=1):
        # Grab this fold's 4 training parts (train_idx) and 1 validation part (val_idx).
        X_train = X.iloc[train_idx]
        y_train = y[train_idx]
        X_val = X.iloc[val_idx]

        # Build a brand-new model, fit on train fold only, predict phishing probability.
        model = model_factory()
        model.fit(X_train, y_train)
        oof_probs[val_idx] = model.predict_proba(X_val)[:, 1]

    # Guardrail: stop immediately if any row was skipped.
    assert not np.isnan(oof_probs).any(), f"NaN found in OOF probabilities for {name}"
    elapsed = time.perf_counter() - t0

    # --- Overall ranking metrics (independent of any single threshold) ---
    roc_auc = roc_auc_score(y, oof_probs)
    pr_auc = average_precision_score(y, oof_probs)

    # --- Metrics at default 0.50 threshold (for comparison) ---
    y_pred_05 = (oof_probs >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred_05, labels=[0, 1]).ravel()
    fpr_05 = fp / (fp + tn)
    recall_05 = tp / (tp + fn)
    precision_05 = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    # --- Metrics at our target operational threshold (FPR <= 1.0%) ---
    rec_1pct, fpr_1pct, thresh_1pct = recall_at_max_fpr(y, oof_probs, max_fpr=MAX_FPR)

    # --- Hard-subset Recall: bare https://www.<host> phishing URLs ONLY ---
    hard_phish_mask = hard_mask & (y == 1)
    hard_rec_1pct = float((oof_probs[hard_phish_mask] >= thresh_1pct).mean())

    # Print clear per-model report.
    print(f"\n--- {name} ({elapsed:.2f}s) ---")
    print(f"  ROC-AUC                 : {roc_auc:.4f}")
    print(f"  PR-AUC                  : {pr_auc:.4f}")
    print(
        f"  At default t=0.50       : Precision={precision_05*100:.2f}% | "
        f"Recall={recall_05*100:.2f}% | FPR={fpr_05*100:.2f}%"
    )
    print(
        f"  At FPR<=1% (t={thresh_1pct:.4f}) : Recall={rec_1pct*100:.2f}% | "
        f"Actual FPR={fpr_1pct*100:.2f}% | Hard-Phish Recall={hard_rec_1pct*100:.2f}%"
    )

    return {
        "name": name,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "rec_1pct": rec_1pct,
        "fpr_1pct": fpr_1pct,
        "thresh_1pct": thresh_1pct,
        "hard_rec_1pct": hard_rec_1pct,
    }


# ==============================================================================
# BLOCK 6: QUICK REAL-WORLD SANITY PROBE (Shows shortcut bias directly)
# ==============================================================================
def run_sanity_probe(X_all, y, thresh_a, thresh_b):
    """Fit Track A and Track B on train.csv and score 6 illustrative URLs (NOT a benchmark)."""
    print("\n=== QUICK SANITY PROBE (6 illustrative URLs - NOT an official benchmark) ===")
    probe_df = extract_features_batch([url for _, url in SANITY_PROBE_URLS])

    # Fit each Track on full train.csv solely for this quick diagnostic print.
    model_a = make_logreg_pipeline()
    model_a.fit(X_all[ALL_FEATURES], y)
    probs_a = model_a.predict_proba(probe_df[ALL_FEATURES])[:, 1]

    model_b = make_logreg_pipeline()
    model_b.fit(X_all[HOST_ONLY_FEATURES], y)
    probs_b = model_b.predict_proba(probe_df[HOST_ONLY_FEATURES])[:, 1]

    # Display defanged URLs side-by-side with each model's phishing probability.
    header = f"  {'Label':20s} | {'Track A (17)':16s} | {'Track B (10)':16s} | Defanged URL"
    print(header)
    print("  " + "-" * (len(header) + 20))
    for i, (tag, url) in enumerate(SANITY_PROBE_URLS):
        flag_a = "FLAG" if probs_a[i] >= thresh_a else "OK  "
        flag_b = "FLAG" if probs_b[i] >= thresh_b else "OK  "
        print(
            f"  {tag:20s} | {probs_a[i]*100:6.2f}% [{flag_a}]   | "
            f"{probs_b[i]*100:6.2f}% [{flag_b}]   | {defang_url(url)}"
        )


# ==============================================================================
# BLOCK 7: MAIN ENTRYPOINT (Orchestrates everything cleanly)
# ==============================================================================
def main():
    # Step 1: Load train.csv and compute all 17 features once (fast, low RAM).
    X_all, y, groups, hard_mask = load_training_data()
    hard_legit_n = int((hard_mask & (y == 0)).sum())
    hard_phish_n = int((hard_mask & (y == 1)).sum())
    print(f"[INFO] Train class balance: phish={int(y.sum()):,} ({y.mean()*100:.2f}%) | legit={int((y==0).sum()):,}")
    print(f"[INFO] Train hard subset (bare https://www.<host>): legit={hard_legit_n:,}, phish={hard_phish_n:,}")

    # Step 2: Build ONE shared list of 5 host-grouped folds and verify 0 host leakage.
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(sgkf.split(X_all, y, groups=groups))
    for fold_num, (train_idx, val_idx) in enumerate(folds, start=1):
        overlap = len(set(groups[train_idx]) & set(groups[val_idx]))
        assert overlap == 0, f"Host leakage in fold {fold_num}: {overlap}"
    print(f"[OK] Built {N_SPLITS} StratifiedGroupKFold splits (0 leaked hosts in every fold)")

    # Step 3: Evaluate all 3 baselines on the EXACT same 5 folds.
    res_dummy = evaluate_with_cv(
        "DummyClassifier (most_frequent)",
        make_dummy_model,
        X_all[ALL_FEATURES],
        y,
        folds,
        hard_mask,
    )
    res_track_a = evaluate_with_cv(
        "LogReg - Track A (ALL 17 features, with shortcuts)",
        make_logreg_pipeline,
        X_all[ALL_FEATURES],
        y,
        folds,
        hard_mask,
    )
    res_track_b = evaluate_with_cv(
        "LogReg - Track B (10 HOST-ONLY features, shortcut-free)",
        make_logreg_pipeline,
        X_all[HOST_ONLY_FEATURES],
        y,
        folds,
        hard_mask,
    )

    # Step 4: Compact comparison table.
    print("\n=== 5-FOLD CV BASELINE COMPARISON (train.csv ONLY) ===")
    print(f"  {'Model':42s} | {'ROC-AUC':7s} | {'PR-AUC':7s} | {'Rec@1%FPR':9s} | {'Hard Rec':8s}")
    print("  " + "-" * 85)
    for r in [res_dummy, res_track_a, res_track_b]:
        short_name = r["name"][:42]
        print(
            f"  {short_name:42s} | {r['roc_auc']:7.4f} | {r['pr_auc']:7.4f} | "
            f"{r['rec_1pct']*100:8.2f}% | {r['hard_rec_1pct']*100:7.2f}%"
        )

    # Step 5: Inspect real-world behavior on 6 illustrative URLs.
    run_sanity_probe(X_all, y, res_track_a["thresh_1pct"], res_track_b["thresh_1pct"])


if __name__ == "__main__":
    main()
