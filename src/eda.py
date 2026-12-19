from pathlib import Path
import re
import pandas as pd

# Build the dataset path relative to this script so it works on any machine.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"


def defang_url(url: object) -> str:
    """Make a URL non-clickable for safe terminal display."""
    if pd.isna(url):
        return "<MISSING>"
    text = str(url).strip()
    # Break scheme and dots so terminals do not turn phishing URLs into live links.
    text = re.sub(r"https://", "hxxps://", text, flags=re.IGNORECASE)
    text = re.sub(r"http://", "hxxp://", text, flags=re.IGNORECASE)
    text = text.replace(".", "[.]")
    return text


def find_column(columns: pd.Index, target_lower: str) -> str | None:
    """Find a column name matching target_lower regardless of letter case."""
    for col in columns:
        if col.strip().lower() == target_lower:
            return col
    return None


def main() -> None:
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_CSV_PATH}")

    # Read strictly in read-only mode (never write back to data/raw/).
    df = pd.read_csv(RAW_CSV_PATH)

    # Report shape and RAM footprint before any heavy work.
    mem_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
    print("=== 1. SHAPE & MEMORY ===")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    print(f"Approx. RAM usage: {mem_mb:.2f} MB")

    # List every column so we decide later which columns to drop.
    print("\n=== 2. COLUMNS & DTYPES ===")
    for i, col in enumerate(df.columns, start=1):
        print(f"{i:2d}. {col} ({df[col].dtype})")

    # Check missing cells and exact duplicate rows.
    print("\n=== 3. MISSING VALUES & FULL-ROW DUPLICATES ===")
    total_missing = int(df.isna().sum().sum())
    print(f"Total missing cells: {total_missing}")
    if total_missing > 0:
        missing_by_col = df.isna().sum()
        print(missing_by_col[missing_by_col > 0])
    print(f"Exact duplicate rows: {int(df.duplicated().sum()):,}")

    # Auto-detect URL and label columns without assuming exact capitalization.
    url_col = find_column(df.columns, "url")
    label_col = find_column(df.columns, "label")
    if url_col is None or label_col is None:
        print("\n[STOP] Could not auto-detect 'url' or 'label' column.")
        print(f"Detected url_col={url_col!r}, label_col={label_col!r}")
        return

    # Class balance including any NaN labels.
    print(f"\n=== 4. LABEL DISTRIBUTION (column: {label_col!r}) ===")
    counts = df[label_col].value_counts(dropna=False)
    pcts = df[label_col].value_counts(normalize=True, dropna=False) * 100
    for val in counts.index:
        print(f"Label {val!r}: {int(counts[val]):,} rows ({pcts[val]:.2f}%)")

    # Count unique vs repeated URLs.
    print(f"\n=== 5. URL DUPLICATES (column: {url_col!r}) ===")
    unique_urls = int(df[url_col].nunique(dropna=False))
    dup_urls = int(df[url_col].duplicated().sum())
    print(f"Unique URLs: {unique_urls:,}")
    print(f"Extra duplicate URL rows: {dup_urls:,}")

    # Inspect reproducible random defanged samples per label to verify label meaning.
    print("\n=== 6. DEFANGED RANDOM SAMPLE URLS BY LABEL ===")
    for val in sorted(df[label_col].dropna().unique()):
        print(f"\n--- Sample rows where {label_col} == {val!r} ---")
        subset = df.loc[df[label_col] == val, url_col]
        samples = subset.sample(n=min(8, len(subset)), random_state=42).tolist()
        for idx, raw_url in enumerate(samples, start=1):
            print(f"  {idx}. {defang_url(raw_url)}")


if __name__ == "__main__":
    main()
