# Data Provenance

## Primary Training & Internal Evaluation Dataset
- **Name:** PhiUSIIL Phishing URL (Website) Dataset
- **Source:** UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
- **Citation:** Prasad, A., & Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning. Computers & Security, 136, 103545. https://doi.org/10.1016/j.cose.2023.103545
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Local Path (gitignored, read-only):** data/raw/PhiUSIIL_Phishing_URL_Dataset.csv
- **Expected Size (UCI):** ~54.2 MB uncompressed (14.7 MB download)
- **Recorded Size (bytes):** 56854345
- **SHA-256 Checksum:** A236549CD369CD80BD478FF8E1779CBF44C58D5C3F79F7A51A1ADBED7D06D1C6
- **Recorded Date:** 2026-12-19
- **Documented Class Labels (UCI page; verify directly in Phase 3 EDA):** Label 1 = legitimate, Label 0 = phishing.
- **Handling Rule:** Read-only. Never modify, save via Excel, or commit to Git.

## Out-of-Distribution (OOD) Test Sets (Planned for Phase 9)
- Fresh OpenPhish community feed (plain-text inert URLs stored locally in data/ood/, gitignored).
- Fresh matched legitimate URL set containing deep paths, query strings, and subdomains (data/ood/, gitignored).
