import json
import time

import joblib
import matplotlib
# Use non-interactive backend so charts render straight to PNG without GUI popups.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve, roc_curve

# Reuse shared project paths, feature schema, and random seed.
from src.eda import PROJECT_ROOT
from src.features import HOST_ONLY_FEATURES, extract_features_batch
from src.train_baseline import RANDOM_STATE


# ==============================================================================
# BLOCK 1: CONFIGURATION & FILE PATHS
# All outputs go to reports/ (aggregate metrics & PNG charts only; zero raw URLs).
# ==============================================================================
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "track_b_candidate.joblib"
MODEL_META_PATH = PROJECT_ROOT / "models" / "track_b_metadata.json"
TEST_REPORT_PATH = PROJECT_ROOT / "reports" / "test_evaluation.json"
OOD_REPORT_PATH = PROJECT_ROOT / "reports" / "ood_evaluation.json"

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
EXPLAIN_JSON_PATH = PROJECT_ROOT / "reports" / "explainability.json"

PERM_REPEATS = 5  # Shuffle each feature 5 times to estimate mean +/- std drop


# ==============================================================================
# BLOCK 2: LOAD FROZEN MODEL, JSON RECEIPTS, AND DATASETS (Read-Only)
# ==============================================================================
def load_inputs():
    """Load frozen Track B model, evaluation JSONs, train.csv, and test.csv."""
    for path in (TRAIN_PATH, TEST_PATH, MODEL_PATH, MODEL_META_PATH, TEST_REPORT_PATH, OOD_REPORT_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
    test_report = json.loads(TEST_REPORT_PATH.read_text(encoding="utf-8"))
    ood_report = json.loads(OOD_REPORT_PATH.read_text(encoding="utf-8"))

    # Guardrail: verify we are explaining the exact locked Track B model.
    assert meta["feature_names"] == HOST_ONLY_FEATURES, "Feature schema mismatch!"
    assert meta["test_set_touched"] is False, "Expected model trained without test.csv!"

    model = joblib.load(MODEL_PATH)
    train_df = pd.read_csv(TRAIN_PATH, usecols=["url", "is_phishing"])
    test_df = pd.read_csv(TEST_PATH, usecols=["url", "is_phishing"])

    print(f"[OK] Loaded locked model: {meta['model_name']} | t={meta['threshold_1pct_fpr']:.4f}")
    return model, meta, test_report, ood_report, train_df, test_df


# ==============================================================================
# BLOCK 3: PERMUTATION FEATURE IMPORTANCE ON UNSEEN test.csv (ROC-AUC Drop)
# Shuffles one feature at a time and measures how much Test ROC-AUC drops.
# ==============================================================================
def compute_permutation_importance(model, X_test_b, y_test):
    """Return sorted list of permutation importances using ROC-AUC on test.csv."""
    print(f"[...] Computing permutation importance ({PERM_REPEATS} repeats, scoring=roc_auc)...")
    t0 = time.perf_counter()

    # n_jobs=1 avoids Windows multiprocessing overhead and keeps RAM usage low.
    perm = permutation_importance(
        model,
        X_test_b,
        y_test,
        scoring="roc_auc",
        n_repeats=PERM_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    elapsed = time.perf_counter() - t0

    rows = []
    for i, feat_name in enumerate(HOST_ONLY_FEATURES):
        rows.append({
            "feature": feat_name,
            "importance_mean": float(perm.importances_mean[i]),
            "importance_std": float(perm.importances_std[i]),
        })

    # Rank from highest ROC-AUC drop (most relied upon) to lowest.
    rows.sort(key=lambda r: r["importance_mean"], reverse=True)

    print(f"[OK] Permutation importance finished in {elapsed:.1f}s")
    print("\n=== TRACK B PERMUTATION IMPORTANCE (test.csv, ROC-AUC drop) ===")
    print(f"  {'Rank':4s} | {'Feature':24s} | {'Mean Drop':10s} | {'Std':8s}")
    print("  " + "-" * 56)
    for rank, r in enumerate(rows, start=1):
        print(
            f"  #{rank:<3d} | {r['feature']:24s} | "
            f"{r['importance_mean']:+10.4f} | {r['importance_std']:8.4f}"
        )
    print("  [Note] Correlated features (length, entropy, longest_label) can partially mask each other.")
    return rows


# ==============================================================================
# BLOCK 4: AUDIT THE docs.python.org (90.5%) vs en.wikipedia.org (19.8%) CLIFF
# Checks actual phishing rates of matching neighborhoods inside train.csv.
# ==============================================================================
def audit_subdomain_cliff(model, train_df):
    """Compare train.csv phishing rates around docs.python.org vs en.wikipedia.org."""
    X_tr = extract_features_batch(train_df["url"])[HOST_ONLY_FEATURES]
    y_tr = train_df["is_phishing"].to_numpy()

    # Exact baseline shared by both docs.python.org and en.wikipedia.org.
    shared_mask = (
        (X_tr["host_dot_count"] == 2)
        & (X_tr["host_hyphen_count"] == 0)
        & (X_tr["host_digit_ratio"] == 0.0)
        & (X_tr["host_keyword_count"] == 0)
        & (X_tr["is_ipv4_host"] == 0)
        & (X_tr["has_idn_or_punycode"] == 0)
        & (X_tr["has_at_netloc"] == 0)
        & (X_tr["host_length"].between(14, 17))
    ).to_numpy()

    # Compare predicted scores on the two probe URLs side-by-side.
    probes = extract_features_batch([
        "https://docs.python.org/3/library/urllib.parse.html",
        "https://en.wikipedia.org/wiki/Phishing",
    ])[HOST_ONLY_FEATURES]
    probe_probs = model.predict_proba(probes)[:, 1]

    buckets = [
        ("longest_label <= 6 (like docs.python.org)", (X_tr["host_longest_label_len"] <= 6).to_numpy()),
        ("longest_label == 7", (X_tr["host_longest_label_len"] == 7).to_numpy()),
        ("longest_label >= 8 (like en.wikipedia.org)", (X_tr["host_longest_label_len"] >= 8).to_numpy()),
    ]

    summary = []
    print("\n=== NEIGHBORHOOD AUDIT: docs[.]python[.]org vs en[.]wikipedia[.]org (train.csv) ===")
    print(f"  Model score -> docs[.]python[.]org={probe_probs[0]*100:.2f}% | en[.]wikipedia[.]org={probe_probs[1]*100:.2f}%")
    print("  Matching clean 2-dot hosts (len 14-17, no hyphens/digits/keywords/IDN):")
    for label, b_mask in buckets:
        m = shared_mask & b_mask
        n = int(m.sum())
        phish_n = int(y_tr[m].sum()) if n > 0 else 0
        rate = float(phish_n / n) if n > 0 else None
        pct_str = f"{rate*100:6.2f}%" if rate is not None else "   N/A "
        print(f"    {label:43s} -> {pct_str} phishing ({phish_n:,} / {n:,})")
        summary.append({"bucket": label, "count": n, "phish_count": phish_n, "phish_rate": rate})

    return {
        "docs_python_org_prob": float(probe_probs[0]),
        "en_wikipedia_org_prob": float(probe_probs[1]),
        "train_neighborhood_buckets": summary,
    }


# ==============================================================================
# BLOCK 5: GENERATE 4 CLEAN PRESENTATION CHARTS (Saved to reports/figures/)
# ==============================================================================
def plot_permutation_importance(perm_rows, out_path):
    """Plot horizontal bar chart of Track B permutation importances with std bars."""
    labels = [r["feature"] for r in perm_rows]
    means = np.array([r["importance_mean"] for r in perm_rows])
    stds = np.array([r["importance_std"] for r in perm_rows])
    y_pos = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    ax.barh(y_pos, means, xerr=stds, color="#1f77b4", edgecolor="#0f3d5e", capsize=3, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()  # Put most important feature at the top
    ax.axvline(0.0, color="#6c757d", linewidth=0.9, linestyle="--")

    # Add value labels slightly past the right end of each bar + error bar.
    max_edge = max(float((means + stds).max()), 0.01)
    pad = max_edge * 0.025
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(max(m + s, 0.0) + pad, i, f"{m:+.4f}", va="center", fontsize=8)

    ax.set_xlim(min(0.0, float((means - stds).min()) - pad), max_edge * 1.24)
    ax.set_xlabel("Mean Drop in Test ROC-AUC when Feature is Shuffled (5 repeats)")
    ax.set_title("Track B Permutation Importance (Unseen test.csv, n=47,075)")
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_and_pr_curves(y_test, probs_b, test_b, out_path):
    """Plot side-by-side ROC and Precision-Recall curves with locked threshold marker."""
    fprs, tprs, _ = roc_curve(y_test, probs_b)
    precisions, recalls, _ = precision_recall_curve(y_test, probs_b)
    base_rate = float(y_test.mean())
    t_lock = test_b["threshold"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)

    # Panel 1: ROC Curve
    ax1.plot(fprs, tprs, color="#1f77b4", linewidth=2, label=f"Track B (AUC = {test_b['roc_auc']:.4f})")
    ax1.plot([0, 1], [0, 1], "--", color="#6c757d", linewidth=1, label="Random (AUC = 0.5000)")
    ax1.scatter([test_b["fpr"]], [test_b["recall"]], color="#d62728", s=65, zorder=5,
                label=f"Locked t={t_lock:.4f}\nFPR={test_b['fpr']*100:.2f}%, Rec={test_b['recall']*100:.2f}%")
    ax1.set_xlabel("False Positive Rate (Safe Sites Flagged)")
    ax1.set_ylabel("True Positive Rate (Phishing Recall)")
    ax1.set_title("ROC Curve (Unseen test.csv)")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel 2: Precision-Recall Curve
    ax2.plot(recalls, precisions, color="#2ca02c", linewidth=2, label=f"Track B (PR-AUC = {test_b['pr_auc']:.4f})")
    ax2.axhline(base_rate, color="#6c757d", linestyle="--", linewidth=1,
                label=f"Dummy baseline ({base_rate:.4f})")
    ax2.scatter([test_b["recall"]], [test_b["precision"]], color="#d62728", s=65, zorder=5,
                label=f"Locked t={t_lock:.4f}\nRec={test_b['recall']*100:.2f}%, Prec={test_b['precision']*100:.2f}%")
    ax2.set_xlabel("Recall (Phishing Caught)")
    ax2.set_ylabel("Precision (Flags Actually Phishing)")
    ax2.set_title("Precision-Recall Curve (Unseen test.csv)")
    ax2.set_ylim(0.35, 1.03)
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_calibration_reliability(cal_bins, brier, out_path):
    """Plot 5-bucket reliability diagram comparing Avg Predicted vs Actual Phish Rate."""
    valid = [b for b in cal_bins if b["count"] > 0 and b["mean_pred"] is not None]
    preds = [b["mean_pred"] for b in valid]
    actuals = [b["actual_rate"] for b in valid]
    counts = [b["count"] for b in valid]

    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=150)
    ax.plot([0, 1], [0, 1], "--", color="#6c757d", linewidth=1.2, label="Perfect calibration")
    ax.plot(preds, actuals, "o-", color="#1f77b4", linewidth=2.2, markersize=8,
            label=f"Track B HistGBM (Brier = {brier:.4f})")

    # Label each bucket with its sample size (n=...).
    for p, a, n in zip(preds, actuals, counts):
        y_off = -16 if p > 0.90 else 10
        ax.annotate(f"n={n:,}", (p, a), xytext=(0, y_off), textcoords="offset points",
                    ha="center", fontsize=8, color="#222222")

    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Mean Predicted Phishing Probability")
    ax.set_ylabel("Actual Fraction of Phishing URLs")
    ax.set_title("Probability Calibration (Reliability Diagram, test.csv)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_track_a_vs_b_reality(test_report, ood_report, out_path):
    """Plot 2-panel comparison proving Track A shortcuts collapse outside PhiUSIIL."""
    ta_te = test_report["track_a_reference_test_metrics"]
    tb_te = test_report["track_b_test_metrics"]
    tb_hard = test_report["track_b_slices"]["hard_bare_phish_recall"]["rate"]
    ta_ood = ood_report["track_a_ood_comparison"]
    tb_ood = ood_report["track_b_ood_metrics"]

    # Panel 1: Recall (higher is better)
    rec_labels = ["PhiUSIIL Test\n(All Phish)", "PhiUSIIL Hard\n(Bare, n=126)", "OOD OpenPhish\n(Dec 2026, n=300)"]
    rec_a = [ta_te["recall"] * 100, ta_te["hard_bare_phish_recall"] * 100, ta_ood["openphish_recall_all"] * 100]
    rec_b = [tb_te["recall"] * 100, tb_hard * 100, tb_ood["openphish_recall_all"] * 100]

    # Panel 2: Safe-Site FPR (lower is better)
    fpr_labels = ["PhiUSIIL Test\n(Safe Sites)", "OOD Tranco\n(Bare, no www.)", "OOD Tranco\n(Deep /about/docs)"]
    fpr_a = [ta_te["fpr"] * 100, ta_ood["tranco_bare_no_www_fpr"] * 100, ta_ood["tranco_deep_path_fpr"] * 100]
    fpr_b = [tb_te["fpr"] * 100, tb_ood["tranco_fpr_all"] * 100, tb_ood["tranco_fpr_all"] * 100]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0), dpi=150)
    x = np.arange(3)
    w = 0.36

    # Draw left panel (Recall)
    b1 = ax1.bar(x - w / 2, rec_a, w, label="Track A (17 features, shortcuts)", color="#ff7f0e")
    b2 = ax1.bar(x + w / 2, rec_b, w, label="Track B (10 host-only, deployed)", color="#1f77b4")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(rec_labels, fontsize=8.5)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Recall (%)")
    ax1.set_title("Phishing Recall (Higher Is Better)")
    ax1.legend(loc="upper center", fontsize=8)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

    # Draw right panel (FPR)
    b3 = ax2.bar(x - w / 2, fpr_a, w, label="Track A (17 features, shortcuts)", color="#d62728")
    b4 = ax2.bar(x + w / 2, fpr_b, w, label="Track B (10 host-only, deployed)", color="#2ca02c")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.2f}%", ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(fpr_labels, fontsize=8.5)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("False Positive Rate (%)")
    ax2.set_title("Safe-Site False Alarms (Lower Is Better)")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.suptitle("Shortcut Bias Exposed: Track A vs. Track B Across Holdout & Real 2026 OOD", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ==============================================================================
# BLOCK 6: MAIN ENTRYPOINT
# ==============================================================================
def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    model, meta, test_report, ood_report, train_df, test_df = load_inputs()

    # Extract Track B features from unseen test.csv once.
    X_test_b = extract_features_batch(test_df["url"])[HOST_ONLY_FEATURES]
    y_test = test_df["is_phishing"].to_numpy()
    probs_b = model.predict_proba(X_test_b)[:, 1]
    test_b = test_report["track_b_test_metrics"]

    # Step 1: Permutation feature importance on unseen test.csv.
    perm_rows = compute_permutation_importance(model, X_test_b, y_test)

    # Step 2: Real train.csv neighborhood audit for docs.python.org vs en.wikipedia.org.
    cliff_audit = audit_subdomain_cliff(model, train_df)

    # Step 3: Render and save all 4 charts.
    paths = {
        "permutation_importance": FIGURES_DIR / "01_permutation_importance.png",
        "roc_and_pr_curves": FIGURES_DIR / "02_roc_and_pr_curves.png",
        "calibration_reliability": FIGURES_DIR / "03_calibration_reliability.png",
        "track_a_vs_b_reality": FIGURES_DIR / "04_track_a_vs_b_reality.png",
    }
    plot_permutation_importance(perm_rows, paths["permutation_importance"])
    plot_roc_and_pr_curves(y_test, probs_b, test_b, paths["roc_and_pr_curves"])
    plot_calibration_reliability(test_report["track_b_calibration_bins"], test_b["brier"], paths["calibration_reliability"])
    plot_track_a_vs_b_reality(test_report, ood_report, paths["track_a_vs_b_reality"])

    print("\n=== SAVED FIGURES (reports/figures/) ===")
    for key, p in paths.items():
        kb = p.stat().st_size / 1024
        print(f"  [OK] {p.name:34s} ({kb:6.1f} KB)")

    # Step 4: Save aggregate-only explainability receipt (zero raw URLs).
    summary = {
        "model_name": meta["model_name"],
        "permutation_scoring": "roc_auc",
        "permutation_repeats": PERM_REPEATS,
        "evaluated_on": "data/processed/test.csv (read-only)",
        "permutation_importance": perm_rows,
        "subdomain_cliff_audit": cliff_audit,
        "figures": [f"reports/figures/{p.name}" for p in paths.values()],
        "contains_raw_urls": False,
    }
    EXPLAIN_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {EXPLAIN_JSON_PATH} (aggregate data only; zero raw URLs)")


if __name__ == "__main__":
    main()
