from collections import Counter
import ipaddress
import math
import re
from urllib.parse import urlsplit
import pandas as pd

# Track B: strictly hostname/authority signals (NO scheme, www., path, query, or fragment).
HOST_ONLY_FEATURES = [
    "host_length",
    "host_dot_count",
    "host_hyphen_count",
    "host_digit_ratio",
    "host_entropy",
    "host_longest_label_len",
    "host_keyword_count",
    "is_ipv4_host",
    "has_idn_or_punycode",
    "has_at_netloc",
]

# Extra URL/wrapper signals (added ONLY in Track A so we can measure shortcut bias directly).
URL_WRAPPER_FEATURES = [
    "url_length",
    "is_https",
    "has_www",
    "path_length",
    "query_length",
    "has_fragment",
    "percent_encoded_count",
]

# Track A: full 17 lexical features computed solely from the raw URL string.
ALL_FEATURES = HOST_ONLY_FEATURES + URL_WRAPPER_FEATURES

FLOAT_FEATURES = {"host_digit_ratio", "host_entropy"}

# Matches hex percent-encoding sequences such as %3a, %2f, %3b in raw URLs.
PERCENT_HEX_RE = re.compile(r"%[0-9a-fA-F]{2}")

# Transparent phishing/auth keyword list scanned on host_clean only (no path bias).
# Trade-off: substring matching catches concatenated lures (e.g., "securelogin"),
# though rare legitimate hosts containing "support" or "update" can also trigger.
SUSPICIOUS_KEYWORDS = (
    "login",
    "signin",
    "verify",
    "secure",
    "account",
    "password",
    "update",
    "confirm",
    "wallet",
    "webscr",
    "paypal",
    "support",
)


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits per character) of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    entropy = -sum((c / length) * math.log2(c / length) for c in counts.values())
    # Avoid returning IEEE-754 negative zero (-0.0) on single-character strings.
    return 0.0 if entropy == 0.0 else entropy


def is_ipv4_address(host: str) -> bool:
    """Return True strictly for valid dotted-quad IPv4 addresses."""
    try:
        ipaddress.IPv4Address(host)
        return True
    except ValueError:
        return False


def has_idn_or_punycode(host: str) -> bool:
    """Detect punycode labels (xn--) or raw non-ASCII homograph characters."""
    if not host:
        return False
    if any(ord(ch) > 127 for ch in host):
        return True
    return any(label.startswith("xn--") for label in host.split("."))


def _zero_features() -> dict[str, int | float]:
    """Return a valid all-zero feature dictionary for empty or malformed inputs."""
    return {name: (0.0 if name in FLOAT_FEATURES else 0) for name in ALL_FEATURES}


def extract_features(raw_url: object) -> dict[str, int | float]:
    """Extract 17 inert lexical features from a single URL (zero network access)."""
    if raw_url is None or pd.isna(raw_url):
        return _zero_features()

    # Keep original casing in text so raw URL cues stay intact.
    text = str(raw_url).strip()
    if not text:
        return _zero_features()

    # Record raw scheme before prepending '//' for missing-scheme parsing.
    lower = text.lower()
    is_https = 1 if lower.startswith("https://") else 0
    probe = text if "://" in text else f"//{text}"

    try:
        parts = urlsplit(probe)
    except ValueError:
        # Malformed IPv6 brackets or invalid URL syntax: return safe zeros, never crash.
        zeros = _zero_features()
        zeros["url_length"] = len(text)
        zeros["is_https"] = is_https
        zeros["percent_encoded_count"] = len(PERCENT_HEX_RE.findall(text))
        return zeros

    # urlsplit().hostname is lowercased and strips userinfo + port automatically.
    # Strip trailing FQDN dot before checking www. and computing host metrics.
    raw_host = (parts.hostname or "").rstrip(".")
    has_www = 1 if raw_host.startswith("www.") else 0
    host_clean = raw_host.removeprefix("www.")

    # Compute Track B hostname/authority metrics on host_clean.
    host_len = len(host_clean)
    host_digits = sum(ch.isdigit() for ch in host_clean)
    labels = [lbl for lbl in host_clean.split(".") if lbl]
    longest_label = max((len(lbl) for lbl in labels), default=0)
    keyword_hits = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in host_clean)

    # Return keys in deterministic ALL_FEATURES order.
    return {
        "host_length": host_len,
        "host_dot_count": host_clean.count("."),
        "host_hyphen_count": host_clean.count("-"),
        "host_digit_ratio": (host_digits / host_len) if host_len else 0.0,
        "host_entropy": shannon_entropy(host_clean),
        "host_longest_label_len": longest_label,
        "host_keyword_count": keyword_hits,
        "is_ipv4_host": 1 if is_ipv4_address(host_clean) else 0,
        "has_idn_or_punycode": 1 if has_idn_or_punycode(host_clean) else 0,
        "has_at_netloc": 1 if "@" in parts.netloc else 0,
        "url_length": len(text),
        "is_https": is_https,
        "has_www": has_www,
        "path_length": len(parts.path),
        "query_length": len(parts.query),
        "has_fragment": 1 if parts.fragment != "" else 0,
        # Count %XX encoding on the raw un-decoded URL so obfuscation is preserved.
        "percent_encoded_count": len(PERCENT_HEX_RE.findall(text)),
    }


def extract_features_batch(urls) -> pd.DataFrame:
    """Convert an iterable/Series of raw URLs into an ordered feature DataFrame."""
    rows = [extract_features(u) for u in urls]
    return pd.DataFrame(rows, columns=ALL_FEATURES)
