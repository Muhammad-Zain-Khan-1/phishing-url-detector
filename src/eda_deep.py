from collections import Counter
import math
import pandas as pd

# Reuse helpers from earlier EDA scripts (DRY; zero duplicated logic).
from src.eda import RAW_CSV_PATH, defang_url
from src.eda_audit import parse_url_parts


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits per character) for a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def main() -> None:
    # Load only the 5 columns needed for this diagnostic (low RAM).
    cols = ["URL", "Domain", "TLD", "IsHTTPS", "label"]
    df = pd.read_csv(RAW_CSV_PATH, usecols=cols)

    # Confirm verified label meaning (Step 7: 0=phishing, 1=legitimate).
    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(f"Unexpected label values: {df['label'].unique()}")

    parsed = pd.DataFrame([parse_url_parts(u) for u in df["URL"]], index=df.index)
    parsed["URL"] = df["URL"]
    parsed["is_phishing"] = (df["label"] == 0).astype(int)
    parsed["is_https"] = (parsed["scheme_kind"] == "https").astype(int)
    parsed["has_www"] = parsed["host"].str.startswith("www.")
    parsed["host_clean"] = parsed["host"].str.removeprefix("www.")
    parsed["csv_is_https"] = df["IsHTTPS"]
    parsed["csv_domain_clean"] = df["Domain"].astype(str).str.strip().str.lower().str.removeprefix("www.")
    parsed["csv_tld_clean"] = df["TLD"].astype(str).str.strip().str.lower()

    legit_mask = parsed["is_phishing"] == 0
    phish_mask = parsed["is_phishing"] == 1

    # --- SECTION 1: 493 IsHTTPS MISMATCHES ---
    print("=== 1. PARSED https:// vs CSV IsHTTPS CROSS-TAB ===")
    print(
        pd.crosstab(
            parsed["is_https"],
            parsed["csv_is_https"],
            rownames=["parsed_https"],
            colnames=["csv_IsHTTPS"],
        )
    )
    mismatches = parsed[parsed["is_https"] != parsed["csv_is_https"]]
    print(f"\nSample IsHTTPS mismatch rows (defanged, up to 5 of {len(mismatches):,}):")
    for _, row in mismatches.head(5).iterrows():
        cls = "phish" if row["is_phishing"] == 1 else "legit"
        print(
            f"  [{cls}] parsed={row['is_https']} csv={row['csv_is_https']} | "
            f"{defang_url(row['URL'])}"
        )

    # --- SECTION 2: 58 CROSS-CLASS HOSTNAMES ---
    print("\n=== 2. CROSS-CLASS HOSTNAMES (IN BOTH LEGIT & PHISH) ===")
    host_stats = parsed.groupby("host_clean")["is_phishing"].agg(total="size", phish="sum")
    host_stats["legit"] = host_stats["total"] - host_stats["phish"]
    both_hosts = host_stats[(host_stats["legit"] > 0) & (host_stats["phish"] > 0)]
    print(f"Total cross-class clean hostnames: {len(both_hosts):,}")
    for h in both_hosts.index[:5]:
        print(f"\n  Host: {defang_url(h)}")
        sub = parsed[parsed["host_clean"] == h]
        for label_val, name in [(0, "legit"), (1, "phish")]:
            examples = sub.loc[sub["is_phishing"] == label_val, "URL"].head(2).tolist()
            for u in examples:
                print(f"    [{name}] {defang_url(u)}")

    # --- SECTION 3: SHORTCUT-FREE HOSTNAME SIGNALS ---
    print("\n=== 3. BARE WRAPPER CHECK (https://www.<host>, NO PATH/QUERY/FRAG) ===")
    is_bare_https_www = (
        (parsed["scheme_kind"] == "https")
        & parsed["has_www"]
        & (parsed["path"] == "")
        & (parsed["query"] == "")
        & (parsed["fragment"] == "")
    )
    legit_bare = is_bare_https_www[legit_mask].sum()
    phish_bare = is_bare_https_www[phish_mask].sum()
    print(f"Legit matching bare https://www.<host>: {legit_bare:,} / {legit_mask.sum():,} ({legit_bare / legit_mask.sum() * 100:.2f}%)")
    print(f"Phish matching bare https://www.<host>: {phish_bare:,} / {phish_mask.sum():,} ({phish_bare / phish_mask.sum() * 100:.2f}%)")

    # Compute pure host_clean features (no scheme, no www., no path).
    hosts = parsed["host_clean"].tolist()
    parsed["host_len"] = [len(h) for h in hosts]
    parsed["dot_count"] = [h.count(".") for h in hosts]
    parsed["hyphen_count"] = [h.count("-") for h in hosts]
    parsed["digit_ratio"] = [
        (sum(ch.isdigit() for ch in h) / len(h)) if h else 0.0 for h in hosts
    ]
    parsed["host_entropy"] = [shannon_entropy(h) for h in hosts]

    print("\n=== 4. HOSTNAME-ONLY STATS (ALL ROWS, www. STRIPPED) ===")
    feats = [
        ("host_len", "Host length"),
        ("dot_count", "Dot count"),
        ("hyphen_count", "Hyphen count"),
        ("digit_ratio", "Digit ratio"),
        ("host_entropy", "Shannon entropy"),
    ]
    for col, title in feats:
        ls = parsed.loc[legit_mask, col]
        ps = parsed.loc[phish_mask, col]
        print(
            f"  {title:16s} | Legit: med={ls.median():.2f}, p95={ls.quantile(0.95):.2f}, >0={(ls > 0).mean()*100:5.1f}% "
            f"| Phish: med={ps.median():.2f}, p95={ps.quantile(0.95):.2f}, >0={(ps > 0).mean()*100:5.1f}%"
        )

    # Compare the EXACT hard subset (bare https://www.<host>) so shortcut effect = 0.
    print("\n=== 5. HOSTNAME-ONLY STATS ON HARD SUBSET (BARE https://www.<host> ONLY) ===")
    hard_legit = legit_mask & is_bare_https_www
    hard_phish = phish_mask & is_bare_https_www
    print(f"Subset size -> Legit: {hard_legit.sum():,} | Phish: {hard_phish.sum():,}")
    for col, title in feats:
        ls = parsed.loc[hard_legit, col]
        ps = parsed.loc[hard_phish, col]
        print(
            f"  {title:16s} | Legit: med={ls.median():.2f}, p95={ls.quantile(0.95):.2f}, >0={(ls > 0).mean()*100:5.1f}% "
            f"| Phish: med={ps.median():.2f}, p95={ps.quantile(0.95):.2f}, >0={(ps > 0).mean()*100:5.1f}%"
        )

    # --- SECTION 6: CSV Domain & TLD CHECK ---
    print("\n=== 6. CSV Domain & TLD AUDIT ===")
    domain_mismatch = int((parsed["host_clean"] != parsed["csv_domain_clean"]).sum())
    print(f"Mismatch between parsed host_clean and CSV Domain (no www.): {domain_mismatch:,}")
    if domain_mismatch > 0:
        dm = parsed[parsed["host_clean"] != parsed["csv_domain_clean"]].head(5)
        for _, row in dm.iterrows():
            print(f"  parsed={defang_url(row['host_clean'])} | csv={defang_url(row['csv_domain_clean'])}")

    print("\nTop 8 TLDs in Legit (% of legit):")
    for tld, pct in (parsed.loc[legit_mask, "csv_tld_clean"].value_counts(normalize=True).head(8) * 100).items():
        print(f"  .{defang_url(tld):12s}: {pct:5.2f}%")

    print("\nTop 8 TLDs in Phish (% of phish):")
    for tld, pct in (parsed.loc[phish_mask, "csv_tld_clean"].value_counts(normalize=True).head(8) * 100).items():
        print(f"  .{defang_url(tld):12s}: {pct:5.2f}%")


if __name__ == "__main__":
    main()
