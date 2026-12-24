import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

# Reuse shared project paths, defanger, feature extractor, and CV helpers.
from src.eda import PROJECT_ROOT, defang_url
from src.features import ALL_FEATURES, HOST_ONLY_FEATURES, extract_features_batch
from src.train_baseline import MAX_FPR, N_SPLITS, RANDOM_STATE, recall_at_max_fpr


# ==============================================================================
# BLOCK 1: CONFIGURATION & FILE PATHS
# ==============================================================================
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
SPLIT_META_PATH = PROJECT_ROOT / "data" / "processed" / "split_metadata.json"

MODEL_PATH = PROJECT_ROOT / "models" / "track_b_candidate.joblib"
MODEL_META_PATH = PROJECT_ROOT / "models" / "track_b_metadata.json"

# reports/ is tracked by Git, so we save ONLY aggregate metrics here (no raw URLs).
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORT_JSON_PATH = REPORTS_DIR / "test_evaluation.json"


# ==============================================================================
# BLOCK 2: LOAD MODEL, RECEIPTS, & VERIFY ZERO TRAIN/TEST LEAKAGE
# ==============================================================================
def load_and_verify_inputs():
    """Load locked Track B model, CV metadata, train.csv, and untouched test.csv."""
    for path in (TRAIN_PATH, TEST_PATH, SPLIT_META_PATH, MODEL_PATH, MODEL_META_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")

    meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
    split_meta = json.loads(SPLIT_META_PATH.read_text(encoding="utf-8"))

    # Guardrails: confirm schema matches Track B and winner was NOT picked using test.csv.
    assert meta["feature_names"] == HOST_ONLY_FEATURES, "Feature schema mismatch!"
    assert meta["test_set_touched"] is False, "Expected model trained without test.csv!"
    assert meta["model_family"] == "HistGBM", f"Unexpected family: {meta['model_family']}"

    model = joblib.load(MODEL_PATH)

    # Load train.csv and test.csv (metadata columns are strictly for checks & slicing).
    train_df = pd.read_csv(TRAIN_PATH, usecols=["url", "is_phishing", "host_clean"])
    test_df = pd.read_csv(
        TEST_PATH,
        usecols=["url", "is_phishing", "host_clean", "is_bare_https_www", "is_cross_class_host"],
    )

    # Hard check: confirm row count matches split_metadata.json and 0 rows/hosts leaked.
    assert len(test_df) == split_meta["test_rows"], "Unexpected test.csv row count!"
    url_overlap = len(set(train_df["url"].str.lower()) & set(test_df["url"].str.lower()))
    host_overlap = len(set(train_df["host_clean"]) & set(test_df["host_clean"]))
    assert url_overlap == 0, f"URL leakage found between train and test: {url_overlap}"
    assert host_overlap == 0, f"Host leakage found between train and test: {host_overlap}"

    print(f"[OK] Loaded model: {meta['model_name']} | Locked t={meta['threshold_1pct_fpr']:.4f}")
    print(f"[OK] Verified test.csv: {len(test_df):,} rows | Overlap: 0 URLs, 0 hosts")
    return model, meta, train_df, test_df


# ==============================================================================
# BLOCK 3: HELPER - COMPUTE METRICS AT A LOCKED PROBABILITY THRESHOLD
# ==============================================================================
def compute_binary_metrics(y_true, y_prob, threshold):
    """Compute ranking, calibration, confusion matrix, and rate metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ==============================================================================
# BLOCK 4: SLICE EVALUATION (Hard Bare URLs, Non-Bare, Cross-Class, Attack Cues)
# Reveals blind spots hidden inside overall averages.
# ==============================================================================
def evaluate_slices(test_df, X_test_b, y_test, y_prob, threshold):
    """Evaluate Track B performance across key diagnostic subsets of test.csv."""
    y_pred = (y_prob >= threshold).astype(int)
    hard_mask = (test_df["is_bare_https_www"] == 1).to_numpy()
    cross_mask = (test_df["is_cross_class_host"] == 1).to_numpy()

    def slice_rate(mask, positive_value):
        n = int(mask.sum())
        if n == 0:
            return {"count": 0, "hit_count": 0, "rate": None}
        hits = int((y_pred[mask] == positive_value).sum())
        return {"count": n, "hit_count": hits, "rate": float(hits / n)}

    # Note: Hard phishing has only 126 rows, so 1 URL shifts recall by ~0.79%.
    slices = {
        "hard_bare_legit_fpr": slice_rate(hard_mask & (y_test == 0), positive_value=1),
        "hard_bare_phish_recall": slice_rate(hard_mask & (y_test == 1), positive_value=1),
        "non_bare_phish_recall": slice_rate((~hard_mask) & (y_test == 1), positive_value=1),
        "cross_class_host_rows": {
            "count": int(cross_mask.sum()),
            "accuracy": float((y_pred[cross_mask] == y_test[cross_mask]).mean())
            if cross_mask.sum() > 0 else None,
        },
        "phish_ipv4_recall": slice_rate((X_test_b["is_ipv4_host"].to_numpy() == 1) & (y_test == 1), positive_value=1),
        "phish_idn_punycode_recall": slice_rate((X_test_b["has_idn_or_punycode"].to_numpy() == 1) & (y_test == 1), positive_value=1),
        "phish_at_netloc_recall": slice_rate((X_test_b["has_at_netloc"].to_numpy() == 1) & (y_test == 1), positive_value=1),
    }

    print("\n=== TRACK B DIAGNOSTIC SLICES (test.csv, locked threshold) ===")
    for label, key in [
        ("Bare https://www legit (FPR) ", "hard_bare_legit_fpr"),
        ("Bare https://www phish (Rec) ", "hard_bare_phish_recall"),
        ("Non-bare phishing      (Rec) ", "non_bare_phish_recall"),
        ("IPv4 phishing          (Rec) ", "phish_ipv4_recall"),
        ("IDN/punycode phishing  (Rec) ", "phish_idn_punycode_recall"),
        ("@ userinfo phishing    (Rec) ", "phish_at_netloc_recall"),
    ]:
        s = slices[key]
        pct = f"{s['rate']*100:6.2f}%" if s["rate"] is not None else "   N/A "
        print(f"  {label}: {pct}  ({s['hit_count']:,} / {s['count']:,})")

    cc = slices["cross_class_host_rows"]
    cc_acc = f"{cc['accuracy']*100:.2f}%" if cc["accuracy"] is not None else "N/A"
    print(f"  Cross-class noisy hosts (Acc): {cc_acc}  (n={cc['count']:,} rows)")
    print("  [Note] Bare phish slice has 126 rows (1 URL = ~0.79% swing).")
    return slices


# ==============================================================================
# BLOCK 5: PROBABILITY CALIBRATION TABLE (5 Simple Buckets)
# Checks whether "80-100% risk" really means ~80-100% actual phishing.
# ==============================================================================
def compute_calibration_table(y_true, y_prob):
    """Group probabilities into 5 bins and compare predicted risk vs. real rate."""
    buckets = [
        ("0.0 - 0.2", 0.0, 0.2, False),
        ("0.2 - 0.4", 0.2, 0.4, False),
        ("0.4 - 0.6", 0.4, 0.6, False),
        ("0.6 - 0.8", 0.6, 0.8, False),
        ("0.8 - 1.0", 0.8, 1.0, True),
    ]
    rows = []
    print("\n=== PROBABILITY CALIBRATION TABLE (test.csv) ===")
    print(f"  {'Prob Bucket':11s} | {'URLs':8s} | {'Avg Pred':8s} | {'Actual Phish':12s} | {'Gap (Pred-Act)':14s}")
    print("  " + "-" * 66)

    for label, lo, hi, inclusive_hi in buckets:
        mask = (y_prob >= lo) & (y_prob <= hi) if inclusive_hi else (y_prob >= lo) & (y_prob < hi)
        n = int(mask.sum())
        if n == 0:
            rows.append({"bucket": label, "count": 0, "mean_pred": None, "actual_rate": None})
            continue
        mean_pred = float(y_prob[mask].mean())
        actual_rate = float(y_true[mask].mean())
        gap = mean_pred - actual_rate
        print(f"  {label:11s} | {n:8,d} | {mean_pred*100:7.2f}% | {actual_rate*100:11.2f}% | {gap*100:+12.2f}%")
        rows.append({
            "bucket": label,
            "count": n,
            "mean_pred": round(mean_pred, 6),
            "actual_rate": round(actual_rate, 6),
        })
    return rows


# ==============================================================================
# BLOCK 6: TRACK A REFERENCE CHECK ON test.csv (Zero Threshold Peeking!)
# Uses the SAME HistGBM params and gets Track A's threshold from train.csv CV.
# ==============================================================================
def evaluate_track_a_reference(meta, train_df, X_test_all, y_test, hard_mask):
    """Fit Track A (17 features) on train.csv only and compare on test.csv."""
    print("\n[...] Running Track A (17 features) reference check via train.csv CV threshold...")
    t0 = time.perf_counter()
    X_train_all = extract_features_batch(train_df["url"])
    y_train = train_df["is_phishing"].to_numpy()
    groups = train_df["host_clean"].to_numpy()

    # Step 1: Pick Track A's 1% FPR threshold strictly from train.csv OOF CV.
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_a = np.full(len(y_train), np.nan, dtype=float)
    for tr_idx, va_idx in sgkf.split(X_train_all, y_train, groups=groups):
        m_fold = HistGradientBoostingClassifier(
            **meta["best_params"],
            early_stopping=False,
            random_state=RANDOM_STATE,
        )
        m_fold.fit(X_train_all.iloc[tr_idx], y_train[tr_idx])
        oof_a[va_idx] = m_fold.predict_proba(X_train_all.iloc[va_idx])[:, 1]
    assert not np.isnan(oof_a).any(), "Missing OOF predictions for Track A reference!"
    _, _, thresh_a_cv = recall_at_max_fpr(y_train, oof_a, max_fpr=MAX_FPR)

    # Step 2: Fit Track A once on full train.csv and score untouched test.csv.
    model_a = HistGradientBoostingClassifier(
        **meta["best_params"],
        early_stopping=False,
        random_state=RANDOM_STATE,
    )
    model_a.fit(X_train_all, y_train)
    probs_a = model_a.predict_proba(X_test_all)[:, 1]
    elapsed = time.perf_counter() - t0

    metrics_a = compute_binary_metrics(y_test, probs_a, thresh_a_cv)
    hard_phish_mask = hard_mask & (y_test == 1)
    hard_rec_a = float((probs_a[hard_phish_mask] >= thresh_a_cv).mean())
    hard_hits_a = int((probs_a[hard_phish_mask] >= thresh_a_cv).sum())
    hard_n = int(hard_phish_mask.sum())

    metrics_a["hard_bare_phish_recall"] = hard_rec_a
    metrics_a["hard_bare_phish_hits"] = hard_hits_a
    metrics_a["hard_bare_phish_total"] = hard_n
    print(f"[OK] Track A reference complete in {elapsed:.1f}s (CV-locked t={thresh_a_cv:.4f})")
    return metrics_a


# ==============================================================================
# BLOCK 7: ERROR ANALYSIS (Top 5 Worst Mistakes - Strictly Defanged!)
# ==============================================================================
def print_top_errors(test_df, X_test_b, y_test, y_prob, threshold, n=5):
    """Print top N highest-risk False Positives and lowest-risk False Negatives."""
    y_pred = (y_prob >= threshold).astype(int)

    def show_group(title, idxs):
        print(f"\n=== {title} (defanged; max 85 chars shown) ===")
        if len(idxs) == 0:
            print("  (None)")
            return
        for idx in idxs:
            raw = str(test_df.iloc[idx]["url"])
            safe = defang_url(raw)
            if len(safe) > 85:
                safe = safe[:82] + "..."
            row_f = X_test_b.iloc[idx]
            print(
                f"  p={y_prob[idx]*100:5.1f}% | len={int(row_f['host_length']):2d} "
                f"dots={int(row_f['host_dot_count'])} hyph={int(row_f['host_hyphen_count'])} "
                f"kw={int(row_f['host_keyword_count'])} ent={row_f['host_entropy']:.2f} | {safe}"
            )

    fp_idx = np.where((y_test == 0) & (y_pred == 1))[0]
    top_fp = fp_idx[np.argsort(y_prob[fp_idx])[::-1][:n]]
    show_group(f"TOP {n} FALSE POSITIVES (Safe URLs Flagged as Phishing)", top_fp)

    fn_idx = np.where((y_test == 1) & (y_pred == 0))[0]
    top_fn = fn_idx[np.argsort(y_prob[fn_idx])[:n]]
    show_group(f"TOP {n} FALSE NEGATIVES (Phishing URLs Scored as Safe)", top_fn)


# ==============================================================================
# BLOCK 8: MAIN ENTRYPOINT & SAVE AGGREGATE JSON REPORT
# ==============================================================================
def main():
    # Step 1: Load locked model and verify train/test isolation.
    model, meta, train_df, test_df = load_and_verify_inputs()
    locked_t = float(meta["threshold_1pct_fpr"])
    cv = meta["cv_metrics_oof"]

    # Step 2: Extract lexical features from test.csv once.
    t0 = time.perf_counter()
    X_test_all = extract_features_batch(test_df["url"])
    X_test_b = X_test_all[HOST_ONLY_FEATURES]
    y_test = test_df["is_phishing"].to_numpy()
    hard_mask = (test_df["is_bare_https_www"] == 1).to_numpy()
    print(f"[OK] Extracted test features {X_test_all.shape} in {time.perf_counter()-t0:.2f}s")

    # Step 3: Score locked Track B winner on test.csv (ONE final unbiased evaluation!).
    probs_b = model.predict_proba(X_test_b)[:, 1]
    test_b = compute_binary_metrics(y_test, probs_b, locked_t)

    # Print Confusion Matrix + CV vs. Test generalization table.
    print(f"\n=== FINAL TEST EXAM: TRACK B ({meta['model_name']}, locked t={locked_t:.4f}) ===")
    print(
        f"  Confusion Matrix : TN={test_b['tn']:,} | FP={test_b['fp']:,} | "
        f"FN={test_b['fn']:,} | TP={test_b['tp']:,}"
    )
    print(
        f"  Test Rates       : Precision={test_b['precision']*100:.2f}% | "
        f"Recall={test_b['recall']*100:.2f}% | FPR={test_b['fpr']*100:.2f}% | "
        f"F1={test_b['f1']*100:.2f}% | Acc={test_b['accuracy']*100:.2f}%"
    )
    print("\n=== CV vs. UNSEEN TEST GENERALIZATION (Track B) ===")
    print(f"  {'Metric':18s} | {'5-Fold CV':10s} | {'Locked Test':11s} | {'Diff (Test-CV)':14s}")
    print("  " + "-" * 62)
    for label, cv_val, te_val, is_pct in [
        ("ROC-AUC", cv["roc_auc"], test_b["roc_auc"], False),
        ("PR-AUC", cv["pr_auc"], test_b["pr_auc"], False),
        ("Brier (lower=ok)", cv["brier"], test_b["brier"], False),
        ("LogLoss", cv["log_loss"], test_b["log_loss"], False),
        ("Recall @ t_lock", cv["recall_at_1pct_fpr"], test_b["recall"], True),
        ("FPR @ t_lock", cv["actual_fpr"], test_b["fpr"], True),
    ]:
        diff = te_val - cv_val
        if is_pct:
            print(f"  {label:18s} | {cv_val*100:9.2f}% | {te_val*100:10.2f}% | {diff*100:+12.2f}%")
        else:
            print(f"  {label:18s} | {cv_val:10.4f} | {te_val:11.4f} | {diff:+14.4f}")

    # Step 4: Slice evaluation & calibration table.
    slices = evaluate_slices(test_df, X_test_b, y_test, probs_b, locked_t)
    cal_rows = compute_calibration_table(y_test, probs_b)

    # Step 5: Side-by-side Track A shortcut check on the SAME untouched test.csv.
    test_a = evaluate_track_a_reference(meta, train_df, X_test_all, y_test, hard_mask)
    hard_b = slices["hard_bare_phish_recall"]
    print("\n=== HOLDOUT COMPARISON: TRACK A (17) vs. TRACK B (10) ON test.csv ===")
    print(f"  {'Metric':24s} | {'Track A (17)':14s} | {'Track B (10)':14s}")
    print("  " + "-" * 58)
    print(f"  {'CV-locked threshold':24s} | {test_a['threshold']:14.4f} | {test_b['threshold']:14.4f}")
    print(f"  {'ROC-AUC':24s} | {test_a['roc_auc']:14.4f} | {test_b['roc_auc']:14.4f}")
    print(f"  {'PR-AUC':24s} | {test_a['pr_auc']:14.4f} | {test_b['pr_auc']:14.4f}")
    print(f"  {'Overall Recall @ t_lock':24s} | {test_a['recall']*100:13.2f}% | {test_b['recall']*100:13.2f}%")
    print(f"  {'Overall FPR @ t_lock':24s} | {test_a['fpr']*100:13.2f}% | {test_b['fpr']*100:13.2f}%")
    print(
        f"  {'Hard Bare Phish (n=126)':24s} | "
        f"{test_a['hard_bare_phish_recall']*100:7.2f}% ({test_a['hard_bare_phish_hits']:2d}) | "
        f"{hard_b['rate']*100:7.2f}% ({hard_b['hit_count']:2d})"
    )

    # Step 6: Inspect top 5 False Positives and False Negatives (defanged).
    print_top_errors(test_df, X_test_b, y_test, probs_b, locked_t, n=5)

    # Step 7: Save aggregate-only report JSON (safe to commit to Git).
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "model_name": meta["model_name"],
        "model_family": meta["model_family"],
        "feature_track": meta["feature_track"],
        "test_rows": int(len(test_df)),
        "test_phish_count": int(y_test.sum()),
        "test_legit_count": int((y_test == 0).sum()),
        "url_overlap_with_train": 0,
        "host_overlap_with_train": 0,
        "locked_cv_threshold": locked_t,
        "track_b_cv_metrics": cv,
        "track_b_test_metrics": test_b,
        "track_b_slices": slices,
        "track_b_calibration_bins": cal_rows,
        "track_a_reference_test_metrics": test_a,
        "contains_raw_urls": False,
    }
    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {REPORT_JSON_PATH} (aggregate metrics only; zero raw URLs)")


if __name__ == "__main__":
    main()
