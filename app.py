import ipaddress
import json
import re
from urllib.parse import urlsplit

import joblib
import pandas as pd
import streamlit as st

# Reuse single-source project paths, defanger, and Track B feature extractor
# so inference matches training & evaluation identically (zero training-serving skew).
from src.eda import PROJECT_ROOT, defang_url
from src.features import HOST_ONLY_FEATURES, extract_features_batch


# ==============================================================================
# BLOCK 1: PAGE CONFIG & PATHS (st.set_page_config MUST be first Streamlit call)
# ==============================================================================
st.set_page_config(
    page_title="Phishing URL Detector (Track B)",
    layout="wide",
)

MODEL_PATH = PROJECT_ROOT / "models" / "track_b_candidate.joblib"
MODEL_META_PATH = PROJECT_ROOT / "models" / "track_b_metadata.json"
TEST_REPORT_PATH = PROJECT_ROOT / "reports" / "test_evaluation.json"
OOD_REPORT_PATH = PROJECT_ROOT / "reports" / "ood_evaluation.json"
EXPLAIN_REPORT_PATH = PROJECT_ROOT / "reports" / "explainability.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

MAX_URL_LENGTH = 4096
CAUTION_FLOOR = 0.40  # Backed by test.csv calibration: 0.4-0.6 -> 49.3%, 0.6-0.8 -> 70.1%

# Matches the 12 English lure substrings used in src/features.py & MODEL_CARD.md.
LURE_KEYWORDS = (
    "login", "signin", "verify", "secure", "account", "password",
    "update", "confirm", "wallet", "webscr", "paypal", "support",
)

# Short, plain-English role descriptions for the 10 Track B features.
FEATURE_DESCRIPTIONS = {
    "host_length": "Total character length of normalized hostname (host_clean)",
    "host_dot_count": "Number of dots in host_clean (includes multi-part TLDs like .com.my)",
    "host_hyphen_count": "Number of hyphens (-) in host_clean",
    "host_digit_ratio": "Share of characters in host_clean that are digits (0-9)",
    "host_entropy": "Shannon entropy (bits/char) measuring character randomness",
    "host_longest_label_len": "Length of longest dot-separated label in host_clean",
    "host_keyword_count": "Hits against 12 English phishing-lure substrings",
    "is_ipv4_host": "1 if host_clean is a raw dotted-quad IPv4 address",
    "has_idn_or_punycode": "1 if host_clean has non-ASCII chars or xn-- punycode",
    "has_at_netloc": "1 if URL authority contains '@' userinfo deception",
}

# Safe demo presets (stored defanged; refanged strictly in memory when analyzed).
DEMO_PRESETS = {
    "Google (bare safe)": "hxxps://www[.]google[.]com",
    "Wikipedia (deep safe)": "hxxps://en[.]wikipedia[.]org/wiki/Phishing",
    "GitHub (HTTP safe)": "hxxp://github[.]com/scikit-learn/scikit-learn",
    "Python Docs (2-dot FP)": "hxxps://docs[.]python[.]org/3/library/urllib[.]parse[.]html",
    "Fake PayPal (bare https)": "hxxps://www[.]secure-paypal-login-1234[.]com",
}


# ==============================================================================
# BLOCK 2: CACHED ARTIFACT LOADERS (Loaded ONCE per server process, not per click)
# ==============================================================================
@st.cache_resource
def load_model_and_metadata():
    """Load the frozen Track B joblib model and its JSON receipt."""
    if not MODEL_PATH.exists() or not MODEL_META_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts not found in models/. Run `python -m src.tune_track_b` first."
        )
    meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
    if meta.get("feature_names") != HOST_ONLY_FEATURES:
        raise ValueError("Feature schema mismatch between model metadata and src/features.py.")
    model = joblib.load(MODEL_PATH)
    return model, meta


@st.cache_data
def load_json_if_exists(path_str):
    """Safely load an aggregate report JSON file (or return None if missing)."""
    from pathlib import Path

    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# ==============================================================================
# BLOCK 3: SAFE OFFLINE URL VALIDATION & IN-MEMORY NORMALIZATION
# Never makes network requests, DNS queries, or HTTP fetches.
# ==============================================================================
def refang_in_memory(raw_text):
    """Convert defanged notation (hxxps://, [.]) to plain text strictly in memory."""
    text = raw_text.strip()
    was_defanged = False

    if re.match(r"^hxxps?://", text, flags=re.IGNORECASE):
        text = re.sub(r"^hxxp", "http", text, count=1, flags=re.IGNORECASE)
        was_defanged = True
    if "[.]" in text or "(.)" in text:
        text = text.replace("[.]", ".").replace("(.)", ".")
        was_defanged = True
    return text, was_defanged


def parse_and_validate_url(raw_input):
    """Validate user text as an inert URL string and return metadata dict or error."""
    if not raw_input or not raw_input.strip():
        return None, "Please enter a URL or domain name to analyze."

    cleaned, was_defanged = refang_in_memory(raw_input)
    if len(cleaned) > MAX_URL_LENGTH:
        return None, f"Input exceeds maximum supported length ({MAX_URL_LENGTH} characters)."
    if any(ch.isspace() for ch in cleaned):
        return None, "Input contains whitespace. Enter a single URL or domain (e.g., example.com)."

    # Detect explicit scheme safely before calling urlsplit.
    scheme = ""
    if "://" in cleaned:
        probe = cleaned
        scheme_candidate = cleaned.split("://", 1)[0].lower()
        if scheme_candidate not in ("http", "https"):
            return None, f"Unsupported scheme '{scheme_candidate}://'. Enter an http://, https://, or bare domain URL."
        scheme = scheme_candidate
    else:
        # Reject opaque non-web schemes like javascript:, file:, data:, mailto:.
        lower = cleaned.lower()
        if re.match(r"^(javascript|data|file|mailto|vbscript):", lower):
            return None, "Non-web schemes (javascript:, file:, data:, mailto:) are not supported."
        probe = f"//{cleaned}"

    try:
        parts = urlsplit(probe)
        host_raw = (parts.hostname or "").rstrip(".").lower()
    except ValueError:
        return None, "Could not parse that URL syntax safely. Check brackets, ports, or special characters."

    if not host_raw:
        return None, "Could not extract a hostname from that input."

    # Allow dotted hostnames, IPv4 addresses, or localhost; reject bare words like "hello".
    is_ip = False
    try:
        ipaddress.IPv4Address(host_raw)
        is_ip = True
    except ValueError:
        pass

    if not is_ip and "." not in host_raw and host_raw != "localhost":
        return None, "Input does not look like a full domain or IPv4 address (missing dot separator)."

    host_clean = host_raw.removeprefix("www.")
    has_non_root_path = bool((parts.path and parts.path != "/") or parts.query or parts.fragment)

    return {
        "parse_url": cleaned,
        "display_input": defang_url(cleaned),
        "host_clean": host_clean,
        "display_host": defang_url(host_clean),
        "scheme": scheme,
        "has_non_root_path": has_non_root_path,
        "was_defanged": was_defanged,
    }, None


# ==============================================================================
# BLOCK 4: PLAIN-ENGLISH SIGNAL EXPLANATIONS & CAVEATS
# Translates the 10 extracted Track B values into clear analyst notes.
# ==============================================================================
def build_explanation_notes(feat_row, parsed, prob, threshold):
    """Return lists of (risk_signals, caveat_notes) grounded in MODEL_CARD findings."""
    signals = []
    caveats = []

    host_clean = parsed["host_clean"]
    length = int(feat_row["host_length"])
    dots = int(feat_row["host_dot_count"])
    hyphens = int(feat_row["host_hyphen_count"])
    digit_ratio = float(feat_row["host_digit_ratio"])
    entropy = float(feat_row["host_entropy"])
    longest = int(feat_row["host_longest_label_len"])
    kw_count = int(feat_row["host_keyword_count"])

    if int(feat_row["has_at_netloc"]) == 1:
        signals.append("Contains '@' in the URL authority - classic userinfo deception trick.")
    if int(feat_row["is_ipv4_host"]) == 1:
        signals.append("Uses a raw IPv4 address instead of a registered domain name (96/96 phishing in test.csv).")
    if int(feat_row["has_idn_or_punycode"]) == 1:
        signals.append("Contains non-ASCII characters or 'xn--' Punycode encoding.")
        caveats.append(
            "OOD Caveat: 4 of the Top 5 Tranco false positives were legitimate international Punycode domains."
        )
    if kw_count > 0:
        matched = [kw for kw in LURE_KEYWORDS if kw in host_clean]
        kw_text = ", ".join(matched) if matched else f"{kw_count} hit(s)"
        signals.append(f"English lure keyword substring hit(s) in hostname: {kw_text}.")
    if hyphens >= 2:
        signals.append(f"Elevated hyphen count ({hyphens}) - common in brand-impersonation subdomains.")
    if digit_ratio >= 0.10:
        signals.append(f"Elevated digit ratio ({digit_ratio*100:.1f}% of hostname characters are digits).")
    if length >= 25:
        signals.append(f"Long hostname ({length} chars) - host_length is the #1 permutation-importance feature.")
    if entropy >= 3.80:
        signals.append(f"High character entropy ({entropy:.2f} bits/char) - can indicate generated subdomains.")
    if dots >= 2:
        signals.append(
            f"Multi-dot hostname ({dots} dots) - higher baseline risk in PhiUSIIL (note: counts multi-part TLDs like .com.my)."
        )
        if hyphens == 0 and digit_ratio == 0.0 and kw_count == 0 and longest <= 6 and 14 <= length <= 17:
            caveats.append(
                "Neighborhood Caveat: Clean 2-dot hosts (len 14-17, longest label <= 6) were 88.4% phishing in train.csv, "
                "which can elevate risk scores on legitimate sites like docs[.]python[.]org."
            )

    if parsed["has_non_root_path"]:
        caveats.append(
            "Path/query/fragment ignored intentionally: Track B avoids PhiUSIIL shortcut bias, so compromised "
            "legitimate domains hiding lures only in the path can slip through."
        )
    if not signals:
        signals.append("No major lexical red flags fired in host_clean (short, clean hostname structure).")
    if prob < threshold and not signals:
        caveats.append("Short clean domains can still be phishing without DNS/WHOIS age or page content.")

    return signals, caveats


# ==============================================================================
# BLOCK 5: SESSION-STATE CALLBACK FOR ONE-CLICK DEMO PRESETS
# Modifying st.session_state["url_input"] inside on_click avoids Streamlit errors.
# ==============================================================================
def set_preset_url(url_value):
    """Callback that loads a safe defanged preset URL into the input box."""
    st.session_state["url_input"] = url_value
    st.session_state["auto_analyze"] = True


# ==============================================================================
# BLOCK 6: TAB 1 - INTERACTIVE OFFLINE URL CHECKER
# ==============================================================================
def render_checker_tab(model, meta):
    """Render the main offline URL risk scoring UI."""
    threshold = float(meta["threshold_1pct_fpr"])

    st.subheader("Offline Lexical URL Risk Check")
    st.caption(
        "Parsed strictly as inert text on your local CPU. Zero network calls, zero live HTML fetching, "
        "zero DNS/WHOIS lookups."
    )

    if "url_input" not in st.session_state:
        st.session_state["url_input"] = ""
    if "auto_analyze" not in st.session_state:
        st.session_state["auto_analyze"] = False

    # One-click demo preset row (all defanged for safety).
    st.markdown("**Quick demo presets (safe defanged strings):**")
    preset_cols = st.columns(len(DEMO_PRESETS))
    for col, (label, preset_val) in zip(preset_cols, DEMO_PRESETS.items()):
        col.button(
            label,
            key=f"preset_{label}",
            on_click=set_preset_url,
            args=(preset_val,),
            width="stretch",
        )

    url_text = st.text_input(
        "Enter a URL or domain to inspect (raw or defanged hxxps://...[.]...)",
        key="url_input",
        placeholder="e.g., https://github.com/scikit-learn/scikit-learn or hxxps://www[.]google[.]com",
    )
    analyze_clicked = st.button("Analyze URL Offline", type="primary")

    should_run = analyze_clicked or st.session_state.pop("auto_analyze", False)
    if not should_run:
        st.info("Pick a demo preset above or type a URL, then click **Analyze URL Offline**.")
        return

    parsed, err = parse_and_validate_url(url_text)
    if err:
        st.warning(err)
        return

    # Extract exact 10 Track B features using shared src/features.py extractor.
    feat_df = extract_features_batch([parsed["parse_url"]])[HOST_ONLY_FEATURES]
    feat_row = feat_df.iloc[0]
    prob = float(model.predict_proba(feat_df)[0, 1])

    st.divider()

    # Separate Transport Security Badge (explicitly decoupled from phishing score).
    if parsed["scheme"] == "http":
        st.warning(
            "**Transport Security Check [UNENCRYPTED HTTP]:** Data sent over `http://` travels in plaintext "
            "(separate from phishing risk - avoid entering passwords or card details)."
        )
    elif parsed["scheme"] == "https":
        st.info(
            "**Transport Security Check [HTTPS]:** Encrypted transport scheme detected. Note: HTTPS alone does "
            "not prove a site is safe (~48.7% of PhiUSIIL phishing URLs also use HTTPS)."
        )
    else:
        st.caption("Transport Security Check: No scheme provided (cannot assess HTTP vs. HTTPS encryption).")

    # Core verdict metrics row.
    if prob >= threshold:
        verdict = "[FLAGGED] High Risk"
    elif prob >= CAUTION_FLOOR:
        verdict = "[CAUTION] Elevated"
    else:
        verdict = "[OK] Below Threshold"

    c1, c2, c3 = st.columns(3)
    c1.metric("Phishing Risk Score", f"{prob * 100:.2f}%")
    c2.metric("Verdict (Track B)", verdict)
    c3.metric("Locked Cutoff (t)", f"{threshold:.4f}")

    st.progress(min(max(prob, 0.0), 1.0))

    if prob >= threshold:
        st.error(
            f"Risk score **{prob*100:.2f}%** meets or exceeds the locked CV threshold (**{threshold*100:.2f}%** "
            f"at ~1.0% target FPR). Treat with high caution and verify through an independent channel."
        )
    elif prob >= CAUTION_FLOOR:
        st.warning(
            f"Risk score **{prob*100:.2f}%** is below the locked **{threshold*100:.2f}%** alert cutoff, "
            "but sits in the elevated calibration band (0.40-0.80: ~49%-70% phishing in test.csv)."
        )
    else:
        st.success(
            f"Risk score **{prob*100:.2f}%** is below the caution band. Remember: a hostname-only model "
            "cannot detect compromised legitimate sites or path-only phishing lures."
        )

    # Echo parsed strings strictly defanged inside code blocks (never clickable).
    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Defanged input (inert text):**")
        st.code(parsed["display_input"], language=None)
    with d2:
        st.markdown("**Normalized host_clean scored by model:**")
        st.code(parsed["display_host"], language=None)
    if parsed["was_defanged"]:
        st.caption("Defanged notation was normalized strictly in memory for lexical scoring (never visited).")

    # Plain-English signal breakdown + caveats.
    signals, caveats = build_explanation_notes(feat_row, parsed, prob, threshold)
    s_col, cav_col = st.columns(2)
    with s_col:
        st.markdown("**Observed hostname signals:**")
        for note in signals:
            st.markdown(f"- {note}")
    with cav_col:
        st.markdown("**Relevant caveats & blind spots:**")
        if caveats:
            for note in caveats:
                st.markdown(f"- {note}")
        else:
            st.markdown("- No extra slice caveats triggered for this hostname.")

    # Full 10-feature table inside clean dataframe.
    with st.expander("Inspect all 10 extracted Track B features", expanded=True):
        rows = []
        for fname in HOST_ONLY_FEATURES:
            val = feat_row[fname]
            val_fmt = f"{float(val):.4f}" if isinstance(val, float) and fname in ("host_digit_ratio", "host_entropy") else str(int(val))
            rows.append({
                "Feature": fname,
                "Value": val_fmt,
                "What It Measures": FEATURE_DESCRIPTIONS.get(fname, ""),
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ==============================================================================
# BLOCK 7: TAB 2 - BENCHMARKS & EVALUATION CHARTS (Loaded from reports/)
# ==============================================================================
def render_benchmarks_tab(test_report, ood_report):
    """Display locked holdout metrics, OOD metrics, and all 4 saved PNG charts."""
    st.subheader("Verified Evaluation Metrics & Charts")

    if test_report and ood_report:
        tb_te = test_report["track_b_test_metrics"]
        tb_hard = test_report["track_b_slices"]["hard_bare_phish_recall"]
        ta_te = test_report["track_a_reference_test_metrics"]
        tb_ood = ood_report["track_b_ood_metrics"]
        ta_ood = ood_report["track_a_ood_comparison"]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Test ROC-AUC", f"{tb_te['roc_auc']:.4f}")
        m2.metric("Test Recall", f"{tb_te['recall']*100:.2f}%")
        m3.metric("Test FPR", f"{tb_te['fpr']*100:.2f}%")
        m4.metric("Hard Bare Phish", f"{tb_hard['rate']*100:.2f}%", f"{tb_hard['hit_count']}/{tb_hard['count']}")
        m5.metric("Tranco OOD FPR", f"{tb_ood['tranco_fpr_all']*100:.2f}%", f"vs Track A {ta_ood['tranco_bare_no_www_fpr']*100:.0f}%")

        st.markdown("**Holdout & Dec 2026 OOD Summary (Track B vs. Rejected Track A)**")
        comp_df = pd.DataFrame([
            {
                "Benchmark": f"PhiUSIIL Test (n={test_report['test_rows']:,})",
                "Track B Recall": f"{tb_te['recall']*100:.2f}%",
                "Track B FPR": f"{tb_te['fpr']*100:.2f}%",
                "Track A Recall": f"{ta_te['recall']*100:.2f}%",
                "Track A FPR": f"{ta_te['fpr']*100:.2f}%",
            },
            {
                "Benchmark": f"Hard Bare Phish (n={tb_hard['count']})",
                "Track B Recall": f"{tb_hard['rate']*100:.2f}% ({tb_hard['hit_count']})",
                "Track B FPR": "-",
                "Track A Recall": f"{ta_te['hard_bare_phish_recall']*100:.2f}% ({ta_te['hard_bare_phish_hits']})",
                "Track A FPR": "-",
            },
            {
                "Benchmark": f"OOD OpenPhish (n={ood_report['sources']['openphish_unique_urls']})",
                "Track B Recall": f"{tb_ood['openphish_recall_all']*100:.2f}% (non-10k: {tb_ood['openphish_recall_non_top10k']*100:.2f}%)",
                "Track B FPR": "-",
                "Track A Recall": f"{ta_ood['openphish_recall_all']*100:.2f}%",
                "Track A FPR": "-",
            },
            {
                "Benchmark": f"OOD Tranco Bare no-www (n={ood_report['sources']['tranco_sampled_domains']:,})",
                "Track B Recall": "-",
                "Track B FPR": f"{tb_ood['tranco_fpr_all']*100:.2f}%",
                "Track A Recall": "-",
                "Track A FPR": f"{ta_ood['tranco_bare_no_www_fpr']*100:.2f}%",
            },
        ])
        st.dataframe(comp_df, width="stretch", hide_index=True)
    else:
        st.warning("Report JSON files not found in reports/. Run Phase 8 and Phase 9 evaluation scripts.")

    st.divider()
    chart_specs = [
        ("04_track_a_vs_b_reality.png", "Track A vs. Track B: Shortcut bias exposed on holdout & Dec 2026 OOD"),
        ("01_permutation_importance.png", "Permutation importance on unseen test.csv (ROC-AUC drop)"),
        ("02_roc_and_pr_curves.png", "ROC and Precision-Recall curves at locked t=0.8055"),
        ("03_calibration_reliability.png", "5-bucket probability calibration diagram (test.csv)"),
    ]
    r1c1, r1c2 = st.columns(2)
    r2c1, r2c2 = st.columns(2)
    for col, (filename, caption) in zip((r1c1, r1c2, r2c1, r2c2), chart_specs):
        img_path = FIGURES_DIR / filename
        with col:
            if img_path.exists():
                st.image(str(img_path), caption=caption, width="stretch")
            else:
                st.info(f"Missing figure: {filename}")


# ==============================================================================
# BLOCK 8: TAB 3 - MODEL CARD SUMMARY, CAVEATS & SAFETY
# ==============================================================================
def render_about_tab(meta, explain_report):
    """Display model receipt, key limitations, and responsible-use notes."""
    st.subheader("Model Receipt & Limitations")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Frozen Model Artifact**")
        receipt = {
            "model_name": meta["model_name"],
            "model_family": meta["model_family"],
            "feature_track": meta["feature_track"],
            "train_rows": meta["train_rows"],
            "threshold_1pct_fpr": round(float(meta["threshold_1pct_fpr"]), 4),
            "model_size_mb": meta["model_size_mb"],
            "test_set_touched_during_training": meta["test_set_touched"],
            "best_params": meta["best_params"],
        }
        st.json(receipt)

    with c2:
        st.markdown("**Known Limitations (See MODEL_CARD.md)**")
        st.markdown(
            "- **IDN / Punycode FPs:** 4 of Top 5 Tranco OOD false positives were legitimate `xn--` domains.\n"
            "- **Shared Hosting & Subdomains:** `*.vercel.app` / `*.pages.dev` inflated OpenPhish recall "
            "(standalone non-Top-10k recall was `40.23%`); legitimate multi-dot subdomains carry higher FP risk.\n"
            "- **Path-Only Phishing:** Track B ignores URL paths, queries, and HTML content intentionally.\n"
            "- **English-Only Keywords:** Non-English lures (e.g., Spanish) score `host_keyword_count = 0`.\n"
            "- **Short Clean Domains:** Newly registered clean domains lack lexical red flags without WHOIS/DNS.\n"
            "- **Academic / Triage Use Only:** Do not deploy as a sole production security gateway."
        )

    if explain_report and "subdomain_cliff_audit" in explain_report:
        audit = explain_report["subdomain_cliff_audit"]
        st.markdown("**Why `docs[.]python[.]org` Scores High (Empirical `train.csv` Audit)**")
        st.caption(
            f"Model scores -> docs[.]python[.]org: {audit['docs_python_org_prob']*100:.2f}% | "
            f"en[.]wikipedia[.]org: {audit['en_wikipedia_org_prob']*100:.2f}%"
        )
        st.dataframe(pd.DataFrame(audit["train_neighborhood_buckets"]), width="stretch", hide_index=True)

    st.divider()
    st.markdown(
        "**Team:** Muhammad Zain Khan (`BITF24A031`), Muhammad Abu Hurairah Nazar (`BITF24A037`), "
        "Abdul Ghani (`BITF24A003`) - University of the Punjab, Lahore."
    )


# ==============================================================================
# BLOCK 9: MAIN APP ENTRYPOINT
# ==============================================================================
def main():
    st.title("Phishing URL Detector (Track B - Offline Lexical)")
    st.caption(
        "Leak-free, shortcut-resistant URL risk triage powered by HistGradientBoostingClassifier "
        "(10 host-only features, locked CV threshold t=0.8055)."
    )

    try:
        model, meta = load_model_and_metadata()
    except Exception as exc:
        st.error(f"Startup check failed: {exc}")
        st.stop()

    test_report = load_json_if_exists(str(TEST_REPORT_PATH))
    ood_report = load_json_if_exists(str(OOD_REPORT_PATH))
    explain_report = load_json_if_exists(str(EXPLAIN_REPORT_PATH))

    tab_check, tab_bench, tab_about = st.tabs([
        "URL Risk Checker",
        "Benchmarks & Charts",
        "About & Caveats",
    ])

    with tab_check:
        render_checker_tab(model, meta)
    with tab_bench:
        render_benchmarks_tab(test_report, ood_report)
    with tab_about:
        render_about_tab(meta, explain_report)


if __name__ == "__main__":
    main()
