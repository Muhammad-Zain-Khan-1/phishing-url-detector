import math
import pandas as pd
import pytest

from src.features import (
    ALL_FEATURES,
    HOST_ONLY_FEATURES,
    URL_WRAPPER_FEATURES,
    extract_features,
    extract_features_batch,
    shannon_entropy,
)


def test_schema_and_subsets():
    assert len(HOST_ONLY_FEATURES) == 10
    assert len(URL_WRAPPER_FEATURES) == 7
    assert len(ALL_FEATURES) == 17
    assert set(HOST_ONLY_FEATURES).isdisjoint(set(URL_WRAPPER_FEATURES))
    feats = extract_features("https://www.google.com")
    assert list(feats.keys()) == ALL_FEATURES
    assert all(math.isfinite(v) for v in feats.values())


def test_legit_bare_homepage():
    feats = extract_features("https://www.google.com")
    assert feats["host_length"] == 10
    assert feats["host_dot_count"] == 1
    assert feats["host_hyphen_count"] == 0
    assert feats["host_digit_ratio"] == 0.0
    assert feats["host_longest_label_len"] == 6
    assert feats["host_keyword_count"] == 0
    assert feats["is_ipv4_host"] == 0
    assert feats["has_idn_or_punycode"] == 0
    assert feats["has_at_netloc"] == 0
    assert feats["url_length"] == 22
    assert feats["is_https"] == 1
    assert feats["has_www"] == 1
    assert feats["path_length"] == 0
    assert feats["query_length"] == 0
    assert feats["has_fragment"] == 0
    assert feats["percent_encoded_count"] == 0


def test_www_and_trailing_dot_invariance_on_host_features():
    f_with_www = extract_features("https://www.example.com")
    f_no_www = extract_features("https://example.com")
    f_trailing_dot = extract_features("https://www.example.com.")
    f_uppercase = extract_features("HTTPS://WWW.EXAMPLE.COM/SomePath")
    for col in HOST_ONLY_FEATURES:
        assert f_with_www[col] == f_no_www[col]
        assert f_with_www[col] == f_trailing_dot[col]
        assert f_with_www[col] == f_uppercase[col]
    # Wrapper flags still record the raw differences for Track A.
    assert f_with_www["has_www"] == 1
    assert f_no_www["has_www"] == 0
    assert f_uppercase["path_length"] == 9


def test_missing_scheme_parses_host_correctly():
    feats = extract_features("example.com/login?a=1")
    assert feats["is_https"] == 0
    assert feats["host_length"] == 11
    assert feats["host_dot_count"] == 1
    assert feats["path_length"] == 6
    assert feats["query_length"] == 3


def test_ipv4_and_https_in_query_trap():
    # Mirrors real Phase 3 broken CSV IsHTTPS row (plaintext http:// with https%3a in query).
    url = "http://43.134.167.94/servicelogin?continue=https%3a%2f%2faccounts.google.com%2f"
    feats = extract_features(url)
    assert feats["is_https"] == 0
    assert feats["is_ipv4_host"] == 1
    assert feats["percent_encoded_count"] == 4
    assert feats["query_length"] > 0


def test_invalid_ipv4_not_flagged():
    feats = extract_features("http://999.999.999.999/test")
    assert feats["is_ipv4_host"] == 0


def test_userinfo_at_port_and_punycode_edge_case():
    # Mirrors real Phase 3 CSV Domain mismatch row.
    url = "http://paypal.com:911@xn--80aaahorunoimsf3p.xn--p1ai"
    feats = extract_features(url)
    assert feats["has_at_netloc"] == 1
    assert feats["has_idn_or_punycode"] == 1
    assert feats["host_length"] == len("xn--80aaahorunoimsf3p.xn--p1ai")
    # Fake "paypal" sits in userinfo, NOT the real destination host.
    assert feats["host_keyword_count"] == 0


def test_raw_non_ascii_homograph():
    # \u0430 is Cyrillic 'a' (written as ASCII escape so file encoding stays pure ASCII).
    feats = extract_features("https://\u0430pple.com/signin")
    assert feats["has_idn_or_punycode"] == 1


def test_extreme_length_and_html_entity_query():
    long_url = "http://example.com/" + ("a" * 6500)
    feats_long = extract_features(long_url)
    assert feats_long["url_length"] == 6519
    assert math.isfinite(feats_long["host_entropy"])

    amp_url = "http://43.128.92.128/login?a=1&amp;b=2#top"
    feats_amp = extract_features(amp_url)
    assert feats_amp["is_ipv4_host"] == 1
    assert feats_amp["has_fragment"] == 1
    assert feats_amp["query_length"] == len("a=1&amp;b=2")


@pytest.mark.parametrize("bad_input", ["", "   ", None, float("nan"), "http://[broken"])
def test_empty_and_malformed_inputs_never_crash(bad_input):
    feats = extract_features(bad_input)
    assert list(feats.keys()) == ALL_FEATURES
    assert all(math.isfinite(v) for v in feats.values())


def test_shannon_entropy_edge_cases():
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert math.isclose(shannon_entropy("ab"), 1.0)


def test_extract_features_batch():
    df = extract_features_batch([
        "https://www.google.com",
        "http://secure-login.xyz/auth",
        None,
    ])
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (3, 17)
    assert list(df.columns) == ALL_FEATURES
    assert int(df.isna().sum().sum()) == 0
    assert df.loc[1, "host_keyword_count"] == 2
