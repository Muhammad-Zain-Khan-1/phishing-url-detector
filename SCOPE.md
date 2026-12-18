# Scope & Risk Contract — Lexical Phishing URL Pre-Screener

## 1. Business Problem
Static blocklists miss newly registered zero-day phishing domains, while fetching live webpage HTML adds latency and exposes users to drive-by malware. This tool acts as a fast, offline first-stage lexical pre-screening filter that flags suspicious URLs from the URL string alone before a user visits them.

## 2. ML Problem
Supervised binary classification over raw URL strings mapped to 17 deterministic lexical features.
- Positive class (to be verified in raw CSV before remapping): phishing.
- Model progression: Dummy baseline -> Scaled Logistic Regression -> Random Forest -> HistGradientBoostingClassifier.

## 3. Success Metrics & Operating Target
- Primary ranking metric: PR-AUC (Average Precision) across out-of-fold validation predictions.
- Production threshold rule: Maximize Recall (catch phishing) subject to FPR <= 1.0% on out-of-fold validation predictions (starting target; may be adjusted if OOD recall dictates).
- Supporting diagnostics: Precision, Recall, F1, ROC-AUC, confusion matrix, calibration curve / Brier score, and measured single-URL latency (p50/p95).
- Zero-day check: Fresh OpenPhish URLs (Recall) paired with a fresh matched legitimate URL set containing deep paths/queries (False Positive Rate).

## 4. Data & Leakage Rules
- Training/internal eval: PhiUSIIL Phishing URL Dataset (UCI Machine Learning Repository), HTML/webpage-derived columns strictly excluded.
- Raw data is treated as read-only.
- Split hygiene: Stratified 80/20 holdout (test set touched ONCE after tuning) plus a registered-domain group split check to detect same-domain memorization.
- Label encoding in the downloaded CSV will be verified explicitly during EDA before modeling.

## 5. Non-Goals & Known Limitations
- NOT a standalone antivirus or full website inspector (cannot detect compromised clean sites, shorteners, or clean HTTPS phishing domains without lexical anomalies).
- No live webpage fetching, no deep learning, no Docker/cloud deployment in this MVP.

## 6. Safety Rules
- Never fetch, ping, DNS-resolve, curl, or open any phishing URL in a browser. Treat all URLs strictly as inert text strings and defang (e.g., hxxps:// / example[.]com) when displaying or logging examples in docs.

## 7. Hardware & Storage Constraints
- Project root, virtual environment, data, and package caches stay on D:\ (avoid C:\ due to low free space).
- Machine: Core i7 13th Gen, 8 GB RAM; keep CV grids and Random Forest size memory-safe.
- Solo implementation; target delivery ASAP.
