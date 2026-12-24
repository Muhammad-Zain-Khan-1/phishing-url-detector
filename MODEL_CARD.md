# Model Card: Phishing URL Detector (Track B - Host-Only Lexical Model)

**Model ID:** `HGB_lr05_iter250_l63_l2`  
**Model Family:** `sklearn.ensemble.HistGradientBoostingClassifier`  
**Version:** 1.0 (Academic Semester Build - December 2026)  
**Artifact Path (local, gitignored):** `models/track_b_candidate.joblib` (`0.720 MB`) + `models/track_b_metadata.json`  
**Authors:** Muhammad Zain Khan (`BITF24A031`), Muhammad Abu Hurairah Nazar (`BITF24A037`), Abdul Ghani (`BITF24A003`) - University of the Punjab, Lahore  
**Runtime Environment:** Python `3.13.5` (Windows x64), `scikit-learn`, `joblib`, offline CPU inference

---

## 1. Model Details

* **Task:** Binary classification of raw URL strings (`1 = phishing`, `0 = legitimate`).
* **Design Principle:** Completely **offline and inert** URL lexical parsing. Zero live HTTP requests, zero HTML fetching, zero DNS/WHOIS lookups.
* **Hyperparameters:**
  * `max_iter = 250`
  * `learning_rate = 0.05`
  * `max_leaf_nodes = 63`
  * `min_samples_leaf = 50`
  * `l2_regularization = 1.0`
  * `early_stopping = False` (disabled explicitly to avoid scikit-learn's internal random 10% holdout breaking host-grouped splits)
  * `random_state = 42`
* **Locked Operating Threshold:** `t = 0.8055` (selected strictly from 5-fold `StratifiedGroupKFold` out-of-fold CV on `train.csv` to satisfy `FPR <= 1.0%`; per-fold mean `0.8046 +/- 0.0068`).
* **Model Size & Refit Time:** `0.720 MB` (`compress=3`), refit on all `188,295` training rows in `3.47s`.

---

## 2. Intended Use & Out-of-Scope Uses

### Intended Use
* **Educational demonstration and decision-support triage** illustrating leak-free tabular ML, shortcut-bias auditing, and offline URL lexical scoring.
* **Secondary warning signal** alongside transport-security warnings (note: `http://` is surfaced separately as an *unencrypted transport* alert rather than a phishing score).

### Out-of-Scope / Do Not Use For
* **Sole production security gateway** or autonomous email/browser blocking (too many clean-looking phishing domains slip past hostname-only features).
* **Detecting compromised legitimate domains or path-only phishing lures**, since Track B intentionally ignores URL paths, queries, fragments, and page content.
* **Replacing WHOIS age checks, DNS/TLS reputation, blocklists, or browser Safe Browsing.**

---

## 3. Data, Label Convention & Leakage Controls

### Training & Holdout Dataset
* **Source:** PhiUSIIL Phishing URL Dataset (`54.22 MB`, exact SHA-256 recorded in `DATA_PROVENANCE.md`).
* **Original Rows:** `235,795` -> **`425` duplicates removed** -> **`235,370` clean rows** (`219,094` unique normalized `host_clean` values).
* **Data Quality Findings (Phase 3 EDA):**
  * Labels in the raw CSV are inverted relative to phishing-detection convention; `src/prepare_data.py` flips them so **`1 = phishing`**, **`0 = legitimate`**.
  * Raw CSV precomputed columns were discarded after finding `493` incorrect `IsHTTPS` values and `36` flawed `Domain` strings.
  * **Severe dataset shortcut bias:** `100.00%` of legitimate rows in PhiUSIIL are bare `https://www.<host>` homepages (no path/query/fragment), while `58.65%` of phishing rows omit `www.` and `48.74%` of phishing rows already use `https://`.
* **Leak-Free Split (`src/prepare_data.py`):** 80/20 `StratifiedGroupKFold` grouped on `host_clean` (scheme, port, `www.`, trailing dot, path, query, and fragment stripped):
  * `data/processed/train.csv`: `188,295` rows (`80,416` phishing = `42.71%`; `107,879` legit = `57.29%`; hard bare `https://www.<host>` slice: `107,879` legit, `501` phishing).
  * `data/processed/test.csv`: `47,075` rows (`20,104` phishing = `42.71%`; `26,971` legit = `57.29%`; hard bare `https://www.<host>` slice: `26,971` legit, `126` phishing; `26` cross-class noisy host rows).
  * **Verified overlap between `train.csv` and `test.csv`:** **`0` URLs, `0` hostnames**.

### Out-of-Distribution (OOD) Evaluation Data (Dec 2026)
Exact source URLs, timestamps, and SHA-256 checksums are recorded in `reports/ood_evaluation.json`:
* **OOD-Phish:** OpenPhish Community Feed (`300` unique URLs; `295` unseen in PhiUSIIL; `213` on/under Tranco Top-10k shared hosting).
* **OOD-Benign:** Tranco Top-1M stratified sample (`3,000` domains: `1,000` each from ranks `1-10k`, `10k-100k`, `100k-1M`, formatted **without `www.`**; `2,731` unseen in PhiUSIIL).

---

## 4. Feature Engineering (`src/features.py`)

Single source-of-truth module shared across training, evaluation, and the Streamlit app (eliminating training-serving skew). Verified by `16` passing `pytest` unit tests (`tests/test_features.py`).

### Track B - Deployed (`HOST_ONLY_FEATURES`, 10 features)
Strictly hostname/authority features computed on `host_clean`:
1. `host_length` - character length of `host_clean`
2. `host_dot_count` - number of `.` separators (note: counts multi-part ccTLD dots like `.com.my`)
3. `host_hyphen_count` - number of `-` characters
4. `host_digit_ratio` - fraction of characters that are digits
5. `host_entropy` - Shannon entropy (bits/character) measuring randomness
6. `host_longest_label_len` - length of the longest `.`-separated label
7. `host_keyword_count` - substring hits against 12 English lure keywords (`login`, `signin`, `verify`, `secure`, `account`, `password`, `update`, `confirm`, `wallet`, `webscr`, `paypal`, `support`)
8. `is_ipv4_host` - strict dotted-quad validation via `ipaddress.IPv4Address`
9. `has_idn_or_punycode` - detects non-ASCII homographs (`ord > 127`) or `xn--` labels
10. `has_at_netloc` - detects `@` userinfo deception in the URL authority

### Track A - Rejected Ablation Control (`ALL_FEATURES`, 17 features)
Adds 7 URL/wrapper features (`url_length`, `is_https`, `has_www`, `path_length`, `query_length`, `has_fragment`, `percent_encoded_count`). Track A was **not deployed** because those wrapper columns exploit PhiUSIIL's `https://www.` collection bias.

---

## 5. Quantitative Evaluation Results

### A. 5-Fold `StratifiedGroupKFold` CV (`train.csv`, `n = 188,295`)

| Model | Track | ROC-AUC | PR-AUC | Recall @ 1% FPR | Hard Bare Phish Rec (`n=501`) | Brier | LogLoss | Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DummyClassifier` (`most_frequent`) | - | `0.5000` | `0.4271` | `0.00%` | `0.00%` | - | - | `inf` |
| `LogisticRegression` | B (10) | `0.8003` | `0.8324` | `47.09%` | `38.52%` | - | - | `0.8266` |
| `RandomForest` (`d24, leaf4, n150`) | B (10) | `0.8432` | `0.8602` | `52.66%` | `38.92%` | `0.1384` | `0.4271` | `0.7600` |
| **`HistGBM` (`lr05, iter250, l63, l2`)** | **B (10)** | **`0.8447`** | **`0.8615`** | **`53.11%`** (`+/-1.54%`) | **`37.92%`** | **`0.1372`** | **`0.4225`** | **`0.8055`** |

### B. One-Time Unseen Holdout Exam (`test.csv`, `n = 47,075`, Locked `t = 0.8055`)

* **Confusion Matrix:** `TN = 26,694` | `FP = 277` | `FN = 10,205` | `TP = 9,899`
* **Operational Rates:** Precision **`97.28%`** | Recall **`49.24%`** | FPR **`1.03%`** | F1 **`65.38%`** | Accuracy **`77.73%`**

| Metric | 5-Fold CV | Locked Test (`test.csv`) | Shift (Test - CV) |
| :--- | :---: | :---: | :---: |
| ROC-AUC | `0.8447` | `0.8343` | `-0.0103` |
| PR-AUC | `0.8615` | `0.8457` | `-0.0157` |
| Brier Score (lower is better) | `0.1372` | `0.1490` | `+0.0118` |
| LogLoss (lower is better) | `0.4225` | `0.4503` | `+0.0278` |
| Recall @ `t = 0.8055` | `53.11%` | `49.24%` | `-3.87%` |
| FPR @ `t = 0.8055` | `1.00%` | `1.03%` | `+0.03%` |

### C. Diagnostic Slices (`test.csv`, Track B at `t = 0.8055`)

| Slice | Result | Count | Notes |
| :--- | :---: | :---: | :--- |
| Bare `https://www.<host>` legit (FPR) | `1.03%` | `277 / 26,971` | Matches target closely |
| Bare `https://www.<host>` phishing (Recall) | `41.27%` | `52 / 126` | Small slice (`1 URL ~ 0.79%`) |
| Non-bare phishing (Recall) | `49.29%` | `9,847 / 19,978` | Consistent without wrapper cues |
| IPv4 phishing (Recall) | `100.00%` | `96 / 96` | Caught cleanly |
| IDN / Punycode phishing (Recall) | `100.00%` | `21 / 21` | High in-distribution cue; causes OOD FPs |
| `@` userinfo phishing (Recall) | `100.00%` | `2 / 2` | Tiny sample; do not over-generalize |
| Cross-class noisy hosts (Accuracy) | `46.15%` | `n = 26` | Expected near coin-flip on conflicting labels |

### D. Probability Calibration (`test.csv`, Track B)

| Prob Bucket | URLs | Avg Predicted Prob | Actual Phish Rate | Gap (Pred - Act) |
| :--- | :---: | :---: | :---: | :---: |
| `0.0 - 0.2` | `14,802` | `16.77%` | `16.71%` | `+0.06%` |
| `0.2 - 0.4` | `18,227` | `25.82%` | `30.31%` | `-4.49%` |
| `0.4 - 0.6` | `2,485` | `47.81%` | `49.30%` | `-1.48%` |
| `0.6 - 0.8` | `1,311` | `71.25%` | `70.10%` | `+1.15%` |
| `0.8 - 1.0` | `10,250` | `97.51%` | `97.19%` | `+0.32%` |

See `reports/figures/02_roc_and_pr_curves.png` and `reports/figures/03_calibration_reliability.png`.

### E. Out-of-Distribution Evaluation (Dec 2026 - OpenPhish & Tranco)

| Slice | Track B Result | Count | Notes |
| :--- | :---: | :---: | :--- |
| OpenPhish Recall (all) | `81.33%` | `244 / 300` | Fresh live feed (Dec 2026) |
| OpenPhish Recall (unseen hosts) | `81.69%` | `241 / 295` | Not present in PhiUSIIL |
| OpenPhish Recall (`on-10k` subdomains) | `98.12%` | `209 / 213` | Caveat: abused `*.vercel.app` / `*.pages.dev` style hosts |
| OpenPhish Recall (`non-10k` standalone) | `40.23%` | `35 / 87` | Honest standalone phishing difficulty |
| Tranco FPR (all, no `www.`) | `1.47%` | `44 / 3,000` | Live path invariance verified (`bare == /about/docs`) |
| Tranco FPR (unseen domains) | `1.57%` | `43 / 2,731` | `+0.54` pts vs. PhiUSIIL `test.csv` |
| Tranco Tier `1-10k` FPR | `0.70%` | `7 / 1,000` | Popular root domains |
| Tranco Tier `10k-100k` FPR | `2.20%` | `22 / 1,000` | Higher mid-tier diversity |
| Tranco Tier `100k-1M` FPR | `1.50%` | `15 / 1,000` | Long-tail safe domains |
| Combined OOD ROC-AUC | `0.9259` | `n = 3,300` | Composition shift caveat (71% OpenPhish on shared hosting) |
| Combined OOD PR-AUC | `0.8417` | `n = 3,300` | Not directly comparable (9.09% vs. 42.71% base rate) |

### F. Shortcut-Bias Ablation: Why Track A (17 Features) Was Rejected

| Benchmark | Track A (17 features, CV `t=0.0271`) | Track B (10 host-only, CV `t=0.8055`) |
| :--- | :---: | :---: |
| PhiUSIIL Test ROC-AUC | `0.9983` | `0.8343` |
| PhiUSIIL Test Overall Recall | `99.61%` | `49.24%` |
| PhiUSIIL Test Overall FPR | `1.10%` | `1.03%` |
| PhiUSIIL Hard Bare Phish (`n = 126`) | **`38.10%` (`48 / 126`)** | **`41.27%` (`52 / 126`)** |
| Dec 2026 OpenPhish Recall (`n = 300`) | `100.00%` | `81.33%` |
| Dec 2026 Tranco Bare (no `www.`) FPR | **`100.00%` (`3,000 / 3,000`)** | **`1.47%` (`44 / 3,000`)** |
| Dec 2026 Tranco Deep (`/about/docs`) FPR | **`100.00%` (`3,000 / 3,000`)** | **`1.47%` (`44 / 3,000`)** |

See `reports/figures/04_track_a_vs_b_reality.png`. On an illustrative sanity probe, Track A also scored `hxxps://www[.]secure-paypal-login-1234[.]com` at just `11.9%` risk (flagging it only because `t = 0.0217`).

---

## 6. Explainability & Neighborhood Audit (`reports/explainability.json`)

Permutation importance measured read-only on unseen `test.csv` (`5` repeats, `ROC-AUC` drop; see `reports/figures/01_permutation_importance.png`):

| Rank | Feature | Mean ROC-AUC Drop | Std |
| :---: | :--- | :---: | :---: |
| 1 | `host_length` | `+0.2237` | `0.0021` |
| 2 | `host_longest_label_len` | `+0.1222` | `0.0018` |
| 3 | `host_digit_ratio` | `+0.0453` | `0.0015` |
| 4 | `host_dot_count` | `+0.0318` | `0.0013` |
| 5 | `host_hyphen_count` | `+0.0226` | `0.0011` |
| 6 | `host_entropy` | `+0.0178` | `0.0003` |
| 7 | `host_keyword_count` | `+0.0037` | `0.0003` |
| 8 | `has_idn_or_punycode` | `+0.0001` | `0.0000` |
| 9 | `is_ipv4_host` | `+0.0000` | `0.0000` |
| 10 | `has_at_netloc` | `+0.0000` | `0.0000` |

*Caveats:* Correlated features (`host_length`, `host_longest_label_len`, `host_entropy`) partially mask one another when shuffled individually. Rare flags (`is_ipv4_host`, `has_idn_or_punycode`, `has_at_netloc`) show near-zero *global* drop because they appear in under `0.21%` of `test.csv` and overlap with digit/dot counts.

### Neighborhood Audit: Why `docs[.]python[.]org` (`90.46%`) Differs from `en[.]wikipedia[.]org` (`19.78%`)
Both clean 2-dot hosts share 7 of 10 identical Track B features. In `train.csv` (matching clean 2-dot hosts, length `14-17`, zero hyphens/digits/keywords/IDN):
* `host_longest_label_len <= 6` (like `docs[.]python[.]org`): **`88.39%` phishing (`1,865 / 2,110`)**
* `host_longest_label_len == 7`: **`47.61%` phishing (`667 / 1,401`)**
* `host_longest_label_len >= 8` (like `en[.]wikipedia[.]org`): **`23.58%` phishing (`959 / 4,067`)**

The sharp probability jump reflects empirical `train.csv` base rates, not a broken tree split.

---

## 7. Known Limitations & Failure Modes

1. **IDN / Punycode False Positives on OOD:** `4` of the Top `5` Tranco OOD false positives were legitimate `xn--` domains (`99.6%-99.9%`), because `21 / 21` punycode hosts in PhiUSIIL `test.csv` were phishing.
2. **Legitimate Multi-Dot Subdomains & Shared Hosting:** Long government/academic subdomains (e.g., `.gouv.fr`, `.bayern.de`), short 2-dot docs sites (`docs[.]python[.]org`), and legitimate developer apps on `*.vercel.app` / `*.pages.dev` carry elevated false-positive risk.
3. **Compromised Legitimate Sites / Path-Only Phishing:** Track B intentionally ignores URL paths, so compromised sites (e.g., `roadoneautomotive[.]com/wp-includes/...` at `17.1%`) slip through.
4. **English-Only Keyword List:** Non-English phishing lures (e.g., Spanish `verificatuinformacion[.]com` at `19.8%`) receive `host_keyword_count = 0`.
5. **Short, Clean Newly Registered Domains:** Domains such as `ss[.]com[.]my` (`2.6%`) or `primehubcenter[.]sbs` (`17.3%`) lack lexical red flags; hostname-only features hit a hard ceiling (~`38-41%` recall on disguised bare domains) without DNS/WHOIS age or page content.
6. **Multi-Part TLD Dot Inflation & Non-Dotted IP Formats:** `host_dot_count` counts dots inside `.com.my` / `.com.au`; hex/integer IP obfuscations (e.g., `0x7f000001`) are not matched by `ipaddress.IPv4Address`.
7. **Substring Keyword False Triggers:** `"support"` inside `support[.]solwininfotech[.]com` triggers `host_keyword_count = 1`.
8. **Single-Snapshot OOD Sample:** OpenPhish (`n = 300`) reflects a single December 2026 feed snapshot; ongoing drift monitoring is required before real-world use.

---

## 8. Ethical, Safety & Future Improvements

* **Safety:** All raw datasets (`data/`) and phishing feeds (`data/ood/`) remain gitignored. Only aggregate metrics and defanged examples appear in tracked reports and docs.
* **Future v2 Roadmap:** Add Public Suffix List (PSL) registrable-domain parsing (fixing `.com.my` dot inflation), replace hard punycode reliance with balanced multilingual benign IDN training data, add curated legitimate free-hosting subdomain samples (`*.github.io`, `*.vercel.app`), expand multilingual phishing keywords, and optionally evaluate `XGBoost` / `SHAP` on a fresh untouched holdout set.
