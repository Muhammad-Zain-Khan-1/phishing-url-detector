import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import time
from urllib.parse import urlsplit
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

# Reuse single-source project paths, defanger, and feature extractor.
from src.eda import PROJECT_ROOT, defang_url
from src.features import ALL_FEATURES, HOST_ONLY_FEATURES, extract_features_batch
from src.train_baseline import RANDOM_STATE


# ==============================================================================
# BLOCK 1: CONFIGURATION & FILE PATHS
# Raw OOD feeds stay inside data/ood/ (ignored by Git).
# Only aggregate metrics + provenance hashes go into reports/ood_evaluation.json.
# ==============================================================================
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "track_b_candidate.joblib"
MODEL_META_PATH = PROJECT_ROOT / "models" / "track_b_metadata.json"
TEST_REPORT_PATH = PROJECT_ROOT / "reports" / "test_evaluation.json"

OOD_DIR = PROJECT_ROOT / "data" / "ood"
OPENPHISH_PATH = OOD_DIR / "openphish_feed.txt"
TRANCO_ZIP_PATH = OOD_DIR / "tranco_top1m.csv.zip"

REPORTS_DIR = PROJECT_ROOT / "reports"
OOD_REPORT_PATH = REPORTS_DIR / "ood_evaluation.json"

TIER_SAMPLE_SIZE = 1000  # 1,000 domains per rank tier -> 3,000 Tranco domains total
SAMPLE_PATH_SUFFIX = "/about/docs"  # Realistic non-root path for Track A stress test

OPENPHISH_SOURCE_URL = "https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt"
TRANCO_SOURCE_URL = "https://tranco-list.eu/top-1m.csv.zip"


# ==============================================================================
# BLOCK 2: HELPER FUNCTIONS (SHA-256 Provenance & Safe Hostname Normalization)
# ==============================================================================
def sha256_file(path):
    """Compute SHA-256 checksum in small chunks (low RAM) for provenance."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_host_clean(raw_url):
    """Normalize a URL string to host_clean using the same rules as src/features.py."""
    text = str(raw_url).strip()
    if not text:
        return ""
    probe = text if "://" in text else f"//{text}"
    try:
        parts = urlsplit(probe)
    except ValueError:
        return ""
    return (parts.hostname or "").rstrip(".").removeprefix("www.")


# ==============================================================================
# BLOCK 3: LOAD OOD FEEDS SAFELY (Zero network calls; pure text & zip reading)
# ==============================================================================
def load_openphish_urls():
    """Read, validate, and deduplicate fresh phishing URLs from OpenPhish feed.txt."""
    raw_lines = OPENPHISH_PATH.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    seen = set()
    urls = []
    skipped = 0

    for line in raw_lines:
        text = line.strip()
        if not text:
            continue
        lower = text.lower()
        # Keep valid http/https URL entries only; ignore comments or blank noise.
        if not (lower.startswith("http://") or lower.startswith("https://")):
            skipped += 1
            continue
        if lower in seen:
            continue
        seen.add(lower)
        urls.append(text)

    print(f"[OK] OpenPhish loaded: {len(urls):,} unique URLs (skipped={skipped})")
    return urls


def load_tranco_sample():
    """Read Tranco top-1m.csv straight from zip and sample 1,000 domains per rank tier."""
    tiers = {
        "1-10k": [],
        "10k-100k": [],
        "100k-1M": [],
    }
    top_10k_set = set()

    with zipfile.ZipFile(TRANCO_ZIP_PATH, "r") as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name, "r") as binary_fh:
            reader = csv.reader(io.TextIOWrapper(binary_fh, encoding="utf-8", errors="replace"))
            for row in reader:
                if len(row) < 2:
                    continue
                rank = int(row[0].strip())
                domain = row[1].strip().lower().removeprefix("www.").rstrip(".")
                if not domain:
                    continue
                if rank <= 10000:
                    tiers["1-10k"].append((rank, domain))
                    top_10k_set.add(domain)
                elif rank <= 100000:
                    tiers["10k-100k"].append((rank, domain))
                elif rank <= 1000000:
                    tiers["100k-1M"].append((rank, domain))

    # Deterministic sampling so teammates reproduce the exact same 3,000 domains.
    rng = np.random.default_rng(RANDOM_STATE)
    sampled_rows = []
    for tier_name, items in tiers.items():
        take = min(TIER_SAMPLE_SIZE, len(items))
        chosen_idx = rng.choice(len(items), size=take, replace=False)
        for idx in chosen_idx:
            rank, domain = items[int(idx)]
            sampled_rows.append({
                "rank": rank,
                "tier": tier_name,
                "domain": domain,
                "bare_url": f"https://{domain}",
                "deep_url": f"https://{domain}{SAMPLE_PATH_SUFFIX}",
            })

    tranco_df = pd.DataFrame(sampled_rows)
    print(f"[OK] Tranco sampled: {len(tranco_df):,} domains ({TIER_SAMPLE_SIZE} per tier)")
    return tranco_df, top_10k_set


# ==============================================================================
# BLOCK 4: HELPER - CHECK IF A PHISHING HOST IS (OR IS A SUBDOMAIN OF) TOP-10K
# Catches abused cloud/hosting platforms (e.g., subdomains of popular domains).
# ==============================================================================
def matches_top_10k(host, top_10k_set):
    """Return True if host or any parent domain appears in Tranco Top-10k."""
    if not host:
        return False
    parts = host.split(".")
    for i in range(len(parts) - 1):
        candidate = ".".join(parts[i:])
        if candidate in top_10k_set:
            return True
    return False


# ==============================================================================
# BLOCK 5: FIT TRACK A REFERENCE (Reuses CV-locked threshold from Phase 8 JSON)
# Fast (~3.5s) single refit on train.csv to compare Track A vs B on OOD URLs.
# ==============================================================================
def fit_track_a_reference(meta, train_df, test_report):
    """Refit Track A (17 features) on train.csv using Phase 8's CV-locked threshold."""
    t0 = time.perf_counter()
    thresh_a = float(test_report["track_a_reference_test_metrics"]["threshold"])
    X_train_all = extract_features_batch(train_df["url"])
    y_train = train_df["is_phishing"].to_numpy()

    model_a = HistGradientBoostingClassifier(
        **meta["best_params"],
        early_stopping=False,
        random_state=RANDOM_STATE,
    )
    model_a.fit(X_train_all, y_train)
    print(f"[OK] Track A reference refit in {time.perf_counter() - t0:.2f}s (locked t={thresh_a:.4f})")
    return model_a, thresh_a


# ==============================================================================
# BLOCK 6: PRINT DEFANGED EXAMPLES (Inspect Real Mistakes Safely in Terminal)
# ==============================================================================
def print_defanged_examples(title, items, limit=5):
    """Print up to `limit` defanged examples sorted by probability."""
    print(f"\n=== {title} (defanged; max 80 chars shown) ===")
    if not items:
        print("  (None)")
        return
    for prob, host, raw_url in items[:limit]:
        safe = defang_url(raw_url)
        if len(safe) > 80:
            safe = safe[:77] + "..."
        print(f"  p={prob*100:5.1f}% | host={defang_url(host):32s} | {safe}")


# ==============================================================================
# BLOCK 7: MAIN OOD EVALUATION WORKFLOW
# ==============================================================================
def main():
    # Step 1: Verify required files exist.
    for path in (TRAIN_PATH, TEST_PATH, MODEL_PATH, MODEL_META_PATH, TEST_REPORT_PATH, OPENPHISH_PATH, TRANCO_ZIP_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    # Step 2: Load locked Track B model, metadata, and PhiUSIIL host sets.
    meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
    test_report = json.loads(TEST_REPORT_PATH.read_text(encoding="utf-8"))
    assert meta["feature_names"] == HOST_ONLY_FEATURES, "Track B feature schema mismatch!"
    model_b = joblib.load(MODEL_PATH)
    thresh_b = float(meta["threshold_1pct_fpr"])

    train_df = pd.read_csv(TRAIN_PATH, usecols=["url", "is_phishing", "host_clean"])
    test_hosts = set(pd.read_csv(TEST_PATH, usecols=["host_clean"])["host_clean"].dropna())
    train_hosts = set(train_df["host_clean"].dropna())
    phiusiil_hosts = train_hosts | test_hosts
    print(f"[OK] Loaded locked Track B: {meta['model_name']} | t={thresh_b:.4f}")
    print(f"[OK] Known PhiUSIIL hosts (train + test): {len(phiusiil_hosts):,}")

    # Step 3: Load OOD feeds and record provenance SHA-256 checksums.
    openphish_urls = load_openphish_urls()
    tranco_df, top_10k_set = load_tranco_sample()
    if len(openphish_urls) == 0:
        raise ValueError("OpenPhish feed is empty. Check download before re-running.")

    op_sha256 = sha256_file(OPENPHISH_PATH)
    tr_sha256 = sha256_file(TRANCO_ZIP_PATH)

    # Step 4: Extract features for OpenPhish + Tranco (both bare and deep path versions).
    X_op_all = extract_features_batch(openphish_urls)
    X_tr_bare_all = extract_features_batch(tranco_df["bare_url"])
    X_tr_deep_all = extract_features_batch(tranco_df["deep_url"])

    # Compute normalized hosts to separate strictly unseen (zero-day-style) domains.
    op_hosts = [extract_host_clean(u) for u in openphish_urls]
    op_unseen_mask = np.array([h not in phiusiil_hosts for h in op_hosts])
    op_top10k_mask = np.array([matches_top_10k(h, top_10k_set) for h in op_hosts])

    tr_unseen_mask = np.array([d not in phiusiil_hosts for d in tranco_df["domain"]])

    # Step 5: Score with locked Track B model + live path-invariance check!
    op_probs_b = model_b.predict_proba(X_op_all[HOST_ONLY_FEATURES])[:, 1]
    tr_bare_probs_b = model_b.predict_proba(X_tr_bare_all[HOST_ONLY_FEATURES])[:, 1]
    tr_deep_probs_b = model_b.predict_proba(X_tr_deep_all[HOST_ONLY_FEATURES])[:, 1]
    assert np.allclose(tr_bare_probs_b, tr_deep_probs_b), "Track B path-invariance FAILED!"
    print("[OK] Verified live Track B path invariance on all 3,000 Tranco URLs")

    # Step 6: Score Track A reference side-by-side (shows shortcut collapse on real 2026 data).
    model_a, thresh_a = fit_track_a_reference(meta, train_df, test_report)
    op_probs_a = model_a.predict_proba(X_op_all[ALL_FEATURES])[:, 1]
    tr_bare_probs_a = model_a.predict_proba(X_tr_bare_all[ALL_FEATURES])[:, 1]
    tr_deep_probs_a = model_a.predict_proba(X_tr_deep_all[ALL_FEATURES])[:, 1]

    # Step 7: Aggregate OOD metrics.
    op_rec_b = float((op_probs_b >= thresh_b).mean())
    op_rec_b_unseen = float((op_probs_b[op_unseen_mask] >= thresh_b).mean()) if op_unseen_mask.any() else None
    op_rec_b_non_top10k = float((op_probs_b[~op_top10k_mask] >= thresh_b).mean()) if (~op_top10k_mask).any() else None
    op_rec_b_top10k = float((op_probs_b[op_top10k_mask] >= thresh_b).mean()) if op_top10k_mask.any() else None

    tr_fpr_b = float((tr_bare_probs_b >= thresh_b).mean())
    tr_fpr_b_unseen = float((tr_bare_probs_b[tr_unseen_mask] >= thresh_b).mean()) if tr_unseen_mask.any() else None

    # Combined ranking AUC (note: ~9% phish prevalence differs from PhiUSIIL's 42.7%).
    y_comb = np.concatenate([np.zeros(len(tranco_df), dtype=int), np.ones(len(openphish_urls), dtype=int)])
    p_comb_b = np.concatenate([tr_bare_probs_b, op_probs_b])
    comb_roc_b = float(roc_auc_score(y_comb, p_comb_b))
    comb_pr_b = float(average_precision_score(y_comb, p_comb_b))

    # Track A metrics for direct comparison.
    op_rec_a = float((op_probs_a >= thresh_a).mean())
    tr_bare_fpr_a = float((tr_bare_probs_a >= thresh_a).mean())
    tr_deep_fpr_a = float((tr_deep_probs_a >= thresh_a).mean())

    # Tier-by-tier Tranco FPR breakdown for Track B.
    tier_metrics = {}
    for tier_name in ("1-10k", "10k-100k", "100k-1M"):
        t_mask = (tranco_df["tier"] == tier_name).to_numpy()
        fp_count = int((tr_bare_probs_b[t_mask] >= thresh_b).sum())
        total = int(t_mask.sum())
        tier_metrics[tier_name] = {
            "count": total,
            "fp_count": fp_count,
            "fpr": float(fp_count / total) if total else None,
        }

    # Print clean summary tables.
    print("\n=== OOD-PHISH: OPENPHISH COMMUNITY FEED (Dec 2026, fresh live feed) ===")
    print(f"  Total unique URLs         : {len(openphish_urls):,}")
    print(f"  Strictly unseen hosts     : {int(op_unseen_mask.sum()):,} / {len(openphish_urls):,} (not in PhiUSIIL)")
    print(f"  On/under Tranco Top-10k   : {int(op_top10k_mask.sum()):,} / {len(openphish_urls):,} (shared/abused hosting)")
    print(f"  Track B Recall (all)      : {op_rec_b*100:.2f}% ({int((op_probs_b >= thresh_b).sum()):,} / {len(openphish_urls):,})")
    print(f"  Track B Recall (unseen)   : {op_rec_b_unseen*100:.2f}% ({int((op_probs_b[op_unseen_mask] >= thresh_b).sum()):,} / {int(op_unseen_mask.sum()):,})")
    if op_rec_b_non_top10k is not None:
        print(f"  Track B Recall (non-10k)  : {op_rec_b_non_top10k*100:.2f}% ({int((op_probs_b[~op_top10k_mask] >= thresh_b).sum()):,} / {int((~op_top10k_mask).sum()):,})")
    if op_rec_b_top10k is not None:
        print(f"  Track B Recall (on-10k)   : {op_rec_b_top10k*100:.2f}% ({int((op_probs_b[op_top10k_mask] >= thresh_b).sum()):,} / {int(op_top10k_mask.sum()):,})")

    print("\n=== OOD-BENIGN: TRANCO TOP-1M SAMPLE (no www. prefix!) ===")
    print(f"  Total sampled domains     : {len(tranco_df):,}")
    print(f"  Strictly unseen domains   : {int(tr_unseen_mask.sum()):,} / {len(tranco_df):,} (not in PhiUSIIL)")
    print(f"  Track B FPR (all)         : {tr_fpr_b*100:.2f}% ({int((tr_bare_probs_b >= thresh_b).sum()):,} / {len(tranco_df):,})")
    print(f"  Track B FPR (unseen)      : {tr_fpr_b_unseen*100:.2f}% ({int((tr_bare_probs_b[tr_unseen_mask] >= thresh_b).sum()):,} / {int(tr_unseen_mask.sum()):,})")
    for tier_name, tm in tier_metrics.items():
        print(f"    Tier {tier_name:8s} FPR      : {tm['fpr']*100:.2f}% ({tm['fp_count']} / {tm['count']})")

    print("\n=== COMBINED OOD RANKING (Tranco=0 vs OpenPhish=1; ~9% phish rate) ===")
    print(f"  Track B ROC-AUC           : {comb_roc_b:.4f}   (PhiUSIIL test was 0.8343)")
    print(f"  Track B PR-AUC            : {comb_pr_b:.4f}   (note: lower phish base rate shifts PR-AUC)")

    print("\n=== REAL-WORLD SHORTCUT TEST: TRACK A (17) vs TRACK B (10) ON OOD ===")
    print(f"  {'Metric':34s} | {'Track A (17)':13s} | {'Track B (10)':13s}")
    print("  " + "-" * 66)
    print(f"  {'OpenPhish Recall (all)':34s} | {op_rec_a*100:12.2f}% | {op_rec_b*100:12.2f}%")
    print(f"  {'Tranco Bare (no www.) FPR':34s} | {tr_bare_fpr_a*100:12.2f}% | {tr_fpr_b*100:12.2f}%")
    print(f"  {'Tranco Deep (/about/docs) FPR':34s} | {tr_deep_fpr_a*100:12.2f}% | {tr_fpr_b*100:12.2f}%")

    # Step 8: Show top recurring OpenPhish hosts + defanged FPs/FNs for insight.
    top_hosts = Counter(op_hosts).most_common(5)
    print("\n=== TOP 5 RECURRING OPENPHISH HOSTS (defanged counts only) ===")
    for host, cnt in top_hosts:
        print(f"  {cnt:3d} URLs | {defang_url(host)}")

    fp_rows = sorted(
        [(float(tr_bare_probs_b[i]), tranco_df.iloc[i]["domain"], tranco_df.iloc[i]["bare_url"])
         for i in range(len(tranco_df)) if tr_bare_probs_b[i] >= thresh_b],
        key=lambda x: x[0],
        reverse=True,
    )
    fn_rows = sorted(
        [(float(op_probs_b[i]), op_hosts[i], openphish_urls[i])
         for i in range(len(openphish_urls)) if op_probs_b[i] < thresh_b],
        key=lambda x: x[0],
    )
    print_defanged_examples("TOP 5 OOD FALSE POSITIVES (Tranco safe flagged by Track B)", fp_rows, limit=5)
    print_defanged_examples("TOP 5 OOD FALSE NEGATIVES (OpenPhish missed by Track B)", fn_rows, limit=5)

    # Step 9: Save aggregate-only OOD report JSON (ZERO raw URLs!).
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": meta["model_name"],
        "locked_cv_threshold_b": thresh_b,
        "locked_cv_threshold_a": thresh_a,
        "sources": {
            "openphish_url": OPENPHISH_SOURCE_URL,
            "openphish_sha256": op_sha256,
            "openphish_unique_urls": int(len(openphish_urls)),
            "tranco_url": TRANCO_SOURCE_URL,
            "tranco_sha256": tr_sha256,
            "tranco_sampled_domains": int(len(tranco_df)),
            "tranco_tier_sample_size": TIER_SAMPLE_SIZE,
            "sampling_seed": RANDOM_STATE,
        },
        "track_b_ood_metrics": {
            "openphish_recall_all": op_rec_b,
            "openphish_unseen_count": int(op_unseen_mask.sum()),
            "openphish_recall_unseen": op_rec_b_unseen,
            "openphish_top10k_overlap_count": int(op_top10k_mask.sum()),
            "openphish_recall_non_top10k": op_rec_b_non_top10k,
            "openphish_recall_on_top10k": op_rec_b_top10k,
            "tranco_fpr_all": tr_fpr_b,
            "tranco_unseen_count": int(tr_unseen_mask.sum()),
            "tranco_fpr_unseen": tr_fpr_b_unseen,
            "tranco_tier_fpr": tier_metrics,
            "combined_roc_auc": comb_roc_b,
            "combined_pr_auc": comb_pr_b,
            "path_invariance_verified": True,
        },
        "track_a_ood_comparison": {
            "openphish_recall_all": op_rec_a,
            "tranco_bare_no_www_fpr": tr_bare_fpr_a,
            "tranco_deep_path_fpr": tr_deep_fpr_a,
        },
        "contains_raw_urls": False,
    }
    OOD_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OOD_REPORT_PATH} (aggregate metrics only; zero raw URLs)")


if __name__ == "__main__":
    main()
