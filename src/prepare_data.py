import hashlib
import json
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

# Reuse shared project paths and safe URL parser (no duplicated logic).
from src.eda import PROJECT_ROOT, RAW_CSV_PATH
from src.eda_audit import parse_url_parts

EXPECTED_RAW_SHA256 = "A236549CD369CD80BD478FF8E1779CBF44C58D5C3F79F7A51A1ADBED7D06D1C6"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RANDOM_STATE = 42
N_SPLITS = 5  # 5 folds -> 1 fold (~20%) test, 4 folds (~80%) train


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute uppercase SHA-256 hex digest in 1 MB chunks (low RAM)."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest().upper()


def main() -> None:
    # Step 1: Verify raw dataset integrity before reading a single row.
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(f"Raw dataset missing: {RAW_CSV_PATH}")

    actual_sha256 = compute_sha256(RAW_CSV_PATH)
    if actual_sha256 != EXPECTED_RAW_SHA256:
        raise ValueError(
            f"SHA-256 mismatch!\nExpected: {EXPECTED_RAW_SHA256}\nActual:   {actual_sha256}"
        )
    print(f"[OK] Raw SHA-256 verified: {actual_sha256[:16]}...")

    # Step 2: Load only URL and label (drop all 54 precomputed/HTML columns).
    raw_df = pd.read_csv(RAW_CSV_PATH, usecols=["URL", "label"])
    rows_raw = len(raw_df)

    # Confirm expected inverted raw labels (verified in Phase 3: 0=phish, 1=legit).
    unique_labels = set(raw_df["label"].unique())
    if unique_labels != {0, 1}:
        raise ValueError(f"Unexpected raw label values: {unique_labels}")

    # Preserve stripped raw URL string so casing/encoding cues stay intact for Phase 5.
    df = pd.DataFrame({
        "url": raw_df["URL"].astype(str).str.strip(),
        "is_phishing": (raw_df["label"] == 0).astype(int),
    })
    df["url_norm"] = df["url"].str.lower()

    # Step 3: Guard against conflicting labels, then deduplicate normalized URLs.
    label_counts = df.groupby("url_norm")["is_phishing"].nunique()
    conflicting_urls = int((label_counts > 1).sum())
    if conflicting_urls > 0:
        raise ValueError(f"Found {conflicting_urls} normalized URLs with conflicting labels.")

    df = df.drop_duplicates(subset=["url_norm"], keep="first").reset_index(drop=True)
    rows_clean = len(df)
    rows_dropped_dups = rows_raw - rows_clean
    print(f"[OK] Deduplicated: {rows_raw:,} -> {rows_clean:,} rows ({rows_dropped_dups:,} dropped, 0 conflicts)")

    # Step 4: Parse URLs once to extract host_clean and slice metadata.
    # NOTE: Metadata columns below are NEVER passed to models as input features!
    parsed = pd.DataFrame([parse_url_parts(u) for u in df["url"]], index=df.index)
    host_clean = parsed["host"].str.removeprefix("www.")
    empty_host_count = int((host_clean == "").sum())
    # If a host is ever empty, fall back to url_norm so groupby never collapses blanks.
    df["host_clean"] = host_clean.where(host_clean != "", df["url_norm"])

    # Flag bare https://www.<host> URLs strictly for Phase 8 hard-subset evaluation.
    df["is_bare_https_www"] = (
        (parsed["scheme_kind"] == "https")
        & parsed["host"].str.startswith("www.")
        & (parsed["path"] == "")
        & (parsed["query"] == "")
        & (parsed["fragment"] == "")
    ).astype(int)

    # Flag hostnames that appear in both classes (kept together in the same fold).
    host_nlabels = df.groupby("host_clean")["is_phishing"].nunique()
    cross_class_hosts = set(host_nlabels[host_nlabels > 1].index)
    df["is_cross_class_host"] = df["host_clean"].isin(cross_class_hosts).astype(int)

    # Step 5: Diagnostic only - measure leakage under a naive stratified random split.
    rand_train_idx, rand_test_idx = train_test_split(
        df.index,
        test_size=0.20,
        stratify=df["is_phishing"],
        random_state=RANDOM_STATE,
    )
    rand_train_hosts = set(df.loc[rand_train_idx, "host_clean"])
    rand_test_hosts = df.loc[rand_test_idx, "host_clean"]
    naive_leaked_hosts = len(rand_train_hosts & set(rand_test_hosts))
    naive_leaked_rows = int(rand_test_hosts.isin(rand_train_hosts).sum())

    # Step 6: Primary leak-free split (StratifiedGroupKFold on host_clean).
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(sgkf.split(df, df["is_phishing"], groups=df["host_clean"]))

    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    test_df = df.iloc[test_idx].copy().reset_index(drop=True)

    # Step 7: Hard assertions - fail loudly if even 1 URL or host leaks across splits.
    url_overlap = len(set(train_df["url_norm"]) & set(test_df["url_norm"]))
    host_overlap = len(set(train_df["host_clean"]) & set(test_df["host_clean"]))
    assert url_overlap == 0, f"URL leakage detected: {url_overlap}"
    assert host_overlap == 0, f"Host leakage detected: {host_overlap}"
    assert len(train_df) + len(test_df) == rows_clean, "Row count mismatch after split."

    # Step 8: Save processed splits + audit metadata JSON.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_cols = [
        "url",
        "is_phishing",
        "host_clean",
        "is_bare_https_www",
        "is_cross_class_host",
    ]
    train_path = PROCESSED_DIR / "train.csv"
    test_path = PROCESSED_DIR / "test.csv"
    meta_path = PROCESSED_DIR / "split_metadata.json"

    train_df[output_cols].to_csv(train_path, index=False, encoding="utf-8")
    test_df[output_cols].to_csv(test_path, index=False, encoding="utf-8")

    metadata = {
        "raw_sha256": actual_sha256,
        "random_state": RANDOM_STATE,
        "split_method": f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, fold=0)",
        "rows_raw": rows_raw,
        "rows_dropped_duplicates": rows_dropped_dups,
        "rows_clean": rows_clean,
        "empty_host_fallbacks": empty_host_count,
        "cross_class_hosts_total": len(cross_class_hosts),
        "cross_class_rows_total": int(df["is_cross_class_host"].sum()),
        "train_rows": len(train_df),
        "train_phish_count": int(train_df["is_phishing"].sum()),
        "train_phish_pct": round(float(train_df["is_phishing"].mean() * 100), 2),
        "test_rows": len(test_df),
        "test_phish_count": int(test_df["is_phishing"].sum()),
        "test_phish_pct": round(float(test_df["is_phishing"].mean() * 100), 2),
        "test_bare_https_www_phish": int(
            ((test_df["is_bare_https_www"] == 1) & (test_df["is_phishing"] == 1)).sum()
        ),
        "test_bare_https_www_legit": int(
            ((test_df["is_bare_https_www"] == 1) & (test_df["is_phishing"] == 0)).sum()
        ),
        "url_overlap": url_overlap,
        "host_overlap": host_overlap,
        "naive_random_leaked_hosts": naive_leaked_hosts,
        "naive_random_leaked_test_rows": naive_leaked_rows,
        "model_input_column": "url",
        "metadata_only_columns": ["host_clean", "is_bare_https_www", "is_cross_class_host"],
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Print summary for verification.
    print("\n=== SPLIT VERIFICATION SUMMARY ===")
    print(f"Naive random 80/20 WOULD leak : {naive_leaked_hosts:,} hosts ({naive_leaked_rows:,} test rows)")
    print(f"Our StratifiedGroupKFold leak : {url_overlap} URLs, {host_overlap} hosts")
    print(
        f"Train: {len(train_df):,} rows ({len(train_df) / rows_clean * 100:.2f}%) | "
        f"Phish: {metadata['train_phish_count']:,} ({metadata['train_phish_pct']:.2f}%)"
    )
    print(
        f"Test : {len(test_df):,} rows ({len(test_df) / rows_clean * 100:.2f}%) | "
        f"Phish: {metadata['test_phish_count']:,} ({metadata['test_phish_pct']:.2f}%)"
    )
    print(
        f"Test hard-slice (bare https://www.<host>): "
        f"legit={metadata['test_bare_https_www_legit']:,}, phish={metadata['test_bare_https_www_phish']:,}"
    )
    print(
        f"Cross-class hostnames: {metadata['cross_class_hosts_total']:,} hosts "
        f"({metadata['cross_class_rows_total']:,} rows; kept grouped together)"
    )
    print(f"Empty host fallbacks: {empty_host_count}")
    print(f"\n[SAVED] {train_path}")
    print(f"[SAVED] {test_path}")
    print(f"[SAVED] {meta_path}")


if __name__ == "__main__":
    main()
