# Phishing URL Detector (Leak-Free, Shortcut-Resistant ML Pipeline)

An offline, CPU-friendly machine learning pipeline and web app for phishing URL risk scoring, built with strict **data hygiene**, **host-grouped cross-validation**, and **real-world shortcut-bias auditing**.

Raw URLs are parsed **strictly as inert text** (zero network requests, zero HTML fetching, zero live DNS lookups).

![Track A vs Track B Reality Check](reports/figures/04_track_a_vs_b_reality.png)

---

## Why This Project Is Different

On the popular **PhiUSIIL Phishing URL Dataset** (`235,795` raw rows), `100.00%` of legitimate URLs are bare `https://www.<host>` homepages (no path, no query). A model trained on standard lexical URL features (**Track A, 17 features**) achieves **`99.61%` recall** on paper - yet falsely flags **`100.00%` (`3,000 / 3,000`)** of modern non-`www.` Tranco Top-1M websites in real-world December 2026 testing.

This repository isolates and solves that shortcut trap by deploying **Track B (10 host-only features)** using **`HistGradientBoostingClassifier` (`HGB_lr05_iter250_l63_l2`, `0.720 MB`)**, locked via 5-fold `StratifiedGroupKFold` grouped on `host_clean` (`0` overlapping URLs or hosts between train and test).

---

## Verified Performance Snapshot

| Evaluation Set | Metric | Track B (Deployed, `t=0.8055`) | Track A (Rejected, `t=0.0271`) |
| :--- | :--- | :---: | :---: |
| **PhiUSIIL CV** (`n=188,295`) | Recall @ 1% FPR / ROC-AUC | `53.11%` / `0.8447` | `99.61%` / `0.9984` (ref) |
| **PhiUSIIL Test** (`n=47,075`) | Recall / FPR / ROC-AUC | `49.24%` / `1.03%` / `0.8343` | `99.61%` / `1.10%` / `0.9983` |
| **Hard Bare Phish** (`n=126`) | Recall (no wrapper cues) | **`41.27%` (`52 / 126`)** | `38.10%` (`48 / 126`) |
| **OOD OpenPhish** (Dec 2026, `n=300`) | Recall (all / non-Top-10k) | `81.33%` / `40.23%` | `100.00%` (always flags!) |
| **OOD Tranco** (no `www.`, `n=3,000`) | Safe-Site FPR (bare & deep) | **`1.47%` (`44 / 3,000`)** | **`100.00%` (`3,000 / 3,000`)** |

See **[`MODEL_CARD.md`](MODEL_CARD.md)** for full calibration tables, diagnostic slices, permutation importance, the `docs[.]python[.]org` neighborhood audit, and known limitations (including Punycode/IDN false positives and path-only phishing blind spots).

---

## Project Structure

```text
phishing-url-detector/
  app.py                        # Offline 3-tab Streamlit URL checker UI
  SCOPE.md                      # Project scope contract & target constraints
  DATA_PROVENANCE.md            # PhiUSIIL source metadata & SHA-256 checksum
  MODEL_CARD.md                 # Full evaluation, calibration & limitations audit
  requirements.txt              # Pinned Python dependencies
  src/
    eda.py                      # Initial dataset inspection & defanger helper
    eda_audit.py                # IsHTTPS mismatch & cross-class host audit
    eda_deep.py                 # Bare homepage shortcut-bias deep dive
    prepare_data.py             # SHA-256 check, cleaning, leak-free 80/20 split
    features.py                 # Single source-of-truth 10/17 lexical extractor
    train_baseline.py           # Dummy & LogReg 5-fold StratifiedGroupKFold baselines
    train_compare.py            # LogReg vs RandomForest vs HistGBM comparison
    tune_track_b.py             # Lightweight 8-config tuning & artifact export
    evaluate_test.py            # Locked one-time holdout exam (test.csv)
    evaluate_ood.py             # Dec 2026 OpenPhish & Tranco OOD evaluation
    explain_and_plot.py         # Permutation importance, audit & 4 PNG figures
  tests/
    test_features.py            # 16 automated pytest unit & invariance checks
  reports/
    test_evaluation.json        # Aggregate holdout metrics (zero raw URLs)
    ood_evaluation.json         # Aggregate OOD metrics & feed SHA-256 hashes
    explainability.json         # Permutation importance & audit summary
    figures/                    # 4 evaluation charts (PNG)
