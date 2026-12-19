import re
from urllib.parse import urlsplit
import pandas as pd

# Reuse project path and safe defanging helper instead of duplicating them.
from src.eda import RAW_CSV_PATH, defang_url

# Simple IPv4 pattern (octet range 0-255 checked separately below).
IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")


def is_ipv4_host(host: str) -> bool:
    """Return True if host is a valid dotted-quad IPv4 address."""
    if not IPV4_RE.match(host):
        return False
    return all(0 <= int(part) <= 255 for part in host.split("."))


def parse_url_parts(raw: object) -> dict:
    """Safely parse URL components as inert text (zero network requests)."""
    text = "" if pd.isna(raw) else str(raw).strip()
    lower = text.lower()

    # Record raw scheme explicitly before adding // for missing-scheme parsing.
    if lower.startswith("https://"):
        scheme_kind = "https"
    elif lower.startswith("http://"):
        scheme_kind = "http"
    elif "://" in text:
        scheme_kind = "other"
    else:
        scheme_kind = "missing"

    has_non_ascii = any(ord(ch) > 127 for ch in text)
    if not text:
        return {
            "scheme_kind": scheme_kind,
            "host": "",
            "path": "",
            "query": "",
            "fragment": "",
            "has_at_netloc": False,
            "has_non_ascii": has_non_ascii,
            "parse_error": True,
            "url_len": 0,
        }

    # Prefix // when scheme is absent so urlsplit treats the domain as netloc.
    probe = text if "://" in text else f"//{text}"
    try:
        parts = urlsplit(probe)
        host = (parts.hostname or "").lower()
        return {
            "scheme_kind": scheme_kind,
            "host": host,
            "path": parts.path,
            "query": parts.query,
            "fragment": parts.fragment,
            "has_at_netloc": "@" in parts.netloc,
            "has_non_ascii": has_non_ascii,
            "parse_error": False,
            "url_len": len(text),
        }
    except ValueError:
        # Bad IPv6 brackets or malformed ports raise ValueError in urlsplit.
        return {
            "scheme_kind": scheme_kind,
            "host": "",
            "path": "",
            "query": "",
            "fragment": "",
            "has_at_netloc": False,
            "has_non_ascii": has_non_ascii,
            "parse_error": True,
            "url_len": len(text),
        }


def main() -> None:
    # Load only the 3 columns needed for this audit to stay memory-light.
    df = pd.read_csv(RAW_CSV_PATH, usecols=["URL", "label", "IsHTTPS"])

    # Guard against unexpected labels before remapping (verified in Step 7: 0=phish, 1=legit).
    unique_labels = set(df["label"].unique())
    if unique_labels != {0, 1}:
        raise ValueError(f"Unexpected label values: {unique_labels}")

    # Standardize in memory so 1 = phishing (positive class), 0 = legitimate.
    is_phishing = (df["label"] == 0).astype(int)

    # Parse every URL with a plain loop (much faster than df.apply on rows).
    parsed = pd.DataFrame([parse_url_parts(u) for u in df["URL"]], index=df.index)
    parsed["URL"] = df["URL"]
    parsed["url_norm"] = df["URL"].astype(str).str.strip().str.lower()
    parsed["is_phishing"] = is_phishing
    parsed["raw_is_https"] = df["IsHTTPS"]

    # Derive boolean flags used for the shortcut audit.
    parsed["is_https"] = parsed["scheme_kind"] == "https"
    parsed["is_http"] = parsed["scheme_kind"] == "http"
    parsed["is_other_or_missing"] = ~parsed["scheme_kind"].isin(["http", "https"])
    parsed["has_www"] = parsed["host"].str.startswith("www.")
    parsed["has_nonroot_path"] = ~parsed["path"].isin(["", "/"])
    parsed["is_root_slash_only"] = parsed["path"] == "/"
    parsed["has_query"] = parsed["query"] != ""
    parsed["has_fragment"] = parsed["fragment"] != ""
    parsed["has_ipv4"] = parsed["host"].map(is_ipv4_host)
    parsed["host_clean"] = parsed["host"].str.removeprefix("www.")

    # --- SECTION 1: DUPLICATE URL & LABEL CONFLICT AUDIT ---
    print("=== 1. DUPLICATE URL & CONFLICTING LABEL AUDIT ===")
    exact_counts = parsed.groupby("URL")["is_phishing"].agg(total="size", n_labels="nunique")
    exact_dup_groups = exact_counts[exact_counts["total"] > 1]
    exact_conflicts = exact_counts[exact_counts["n_labels"] > 1]

    norm_counts = parsed.groupby("url_norm")["is_phishing"].agg(total="size", n_labels="nunique")
    norm_extra_rows = int((norm_counts["total"] - 1).sum())
    norm_conflicts = norm_counts[norm_counts["n_labels"] > 1]

    print(f"Exact duplicate URL groups (unique URLs appearing >1x): {len(exact_dup_groups):,}")
    print(f"Exact conflicting-label URLs (both phish & legit): {len(exact_conflicts):,}")
    print(f"Normalized (strip+lower) extra duplicate rows: {norm_extra_rows:,}")
    print(f"Normalized conflicting-label URLs: {len(norm_conflicts):,}")

    # Show up to 5 defanged examples (conflicts first if any, otherwise repeats).
    sample_idx = exact_conflicts.index[:5] if len(exact_conflicts) > 0 else exact_dup_groups.index[:5]
    tag = "conflicting" if len(exact_conflicts) > 0 else "repeated"
    print(f"\nSample {tag} exact URLs (defanged):")
    for u in sample_idx:
        sub = parsed.loc[parsed["URL"] == u, "is_phishing"]
        n_phish = int((sub == 1).sum())
        n_legit = int((sub == 0).sum())
        print(f"  - {defang_url(u)} | legit={n_legit}, phish={n_phish}")

    # --- SECTION 2: SHORTCUT BIAS AUDIT (LEGIT vs PHISH) ---
    print("\n=== 2. SHORTCUT BIAS AUDIT (Remapped: 0=Legit, 1=Phish) ===")
    legit_mask = parsed["is_phishing"] == 0
    phish_mask = parsed["is_phishing"] == 1

    flags = [
        ("is_https", "Scheme is https://"),
        ("is_http", "Scheme is http://"),
        ("is_other_or_missing", "Scheme missing/other"),
        ("has_www", "Host starts with www."),
        ("has_nonroot_path", "Has path beyond '/'"),
        ("is_root_slash_only", "Path is '/' only"),
        ("has_query", "Has query string (?)"),
        ("has_fragment", "Has fragment (#)"),
        ("has_ipv4", "Host is raw IPv4"),
        ("has_at_netloc", "Has '@' in netloc"),
        ("has_non_ascii", "Contains non-ASCII chars"),
        ("parse_error", "URL parse error"),
    ]
    for col, desc in flags:
        legit_pct = parsed.loc[legit_mask, col].mean() * 100
        phish_pct = parsed.loc[phish_mask, col].mean() * 100
        print(f"  {desc:26s} | Legit: {legit_pct:6.2f}% | Phish: {phish_pct:6.2f}%")

    # Check whether the CSV's IsHTTPS column matches our URL scheme parsing.
    https_mismatch = int((parsed["is_https"].astype(int) != parsed["raw_is_https"]).sum())
    print(f"\nMismatch between parsed https:// and CSV IsHTTPS col: {https_mismatch:,}")
    print("Scheme breakdown (all rows):")
    for k, v in parsed["scheme_kind"].value_counts().items():
        print(f"  {k:8s}: {int(v):,}")

    # --- SECTION 3: URL LENGTH DISTRIBUTION ---
    print("\n=== 3. URL LENGTH PERCENTILES ===")
    for name, mask in [("Legit", legit_mask), ("Phish", phish_mask)]:
        s = parsed.loc[mask, "url_len"]
        print(
            f"  {name:5s}: min={s.min()}, median={s.median():.0f}, "
            f"p95={s.quantile(0.95):.0f}, max={s.max()}"
        )

    # --- SECTION 4: HOSTNAME REPETITION & CROSS-CLASS OVERLAP ---
    print("\n=== 4. HOSTNAME REPETITION & OVERLAP (www. stripped) ===")
    non_empty = parsed[parsed["host_clean"] != ""]
    empty_hosts = int((parsed["host_clean"] == "").sum())
    host_stats = non_empty.groupby("host_clean")["is_phishing"].agg(total="size", phish="sum")
    host_stats["legit"] = host_stats["total"] - host_stats["phish"]

    repeated_hosts = host_stats[host_stats["total"] > 1]
    rows_on_repeated_hosts = int(repeated_hosts["total"].sum())
    both_classes = host_stats[(host_stats["legit"] > 0) & (host_stats["phish"] > 0)]

    print(f"Rows with empty parsed host: {empty_hosts:,}")
    print(f"Unique clean hostnames: {len(host_stats):,}")
    print(f"Hostnames appearing >1x: {len(repeated_hosts):,} ({rows_on_repeated_hosts:,} total rows)")
    print(f"Hostnames appearing in BOTH legit & phish: {len(both_classes):,}")

    print("\nTop 10 most repeated hostnames (defanged):")
    top10 = host_stats.sort_values("total", ascending=False).head(10)
    for host, row in top10.iterrows():
        safe_host = host.replace(".", "[.]")
        print(f"  {safe_host:35s} | total={int(row['total']):4d} | legit={int(row['legit']):4d} | phish={int(row['phish']):4d}")


if __name__ == "__main__":
    main()
