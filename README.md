<div align="center">

# Artifact-Aware Cross-Subject EEG Locomotion Decoding

**A Comparative Evaluation of Classical and Deep Learning Models with Clinical Neurodynamics**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Dataset: OpenNeuro ds007526](https://img.shields.io/badge/OpenNeuro-ds007526%20(v1.0.1)-2E8B57)](https://doi.org/10.18112/openneuro.ds007526.v1.0.1)
[![Preprint: Research Square](https://img.shields.io/badge/Preprint-Research%20Square%20(Prescreening)-0E5A8A)](https://www.researchsquare.com/)
[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-EDA%20%26%20Pipeline-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/sajidshahriar72543/openneuro-ds007526-eda)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-F59E0B)](LICENSE)
[![Figures & Manuscript: All Rights Reserved](https://img.shields.io/badge/Figures%20%26%20Manuscript-All%20Rights%20Reserved-B91C1C)](NOTICE)

*Official reproducible codebase, statistical validation notebooks, and figure-generation scripts.*  
*Manuscript preprint submitted to **Research Square** (2026) and prepared for peer-reviewed journal publication.*

</div>

---

## Overview

Decoding locomotion intent from non-invasive scalp electroencephalography (EEG) is essential for closed-loop lower-limb rehabilitative exoskeletons, yet clinical deployment remains limited by (1) high-amplitude gait and ocular artifacts, (2) *"artifact cheating"* in which decoders exploit non-neural noise rather than cortical dynamics, and (3) cross-subject generalization collapse.

This repository provides the reproducible experimental pipeline benchmarking **six classifiers across five model families** on the **OpenNeuro `ds007526`** cohort (**$N = 144$** participants: 116 Parkinson's disease patients, 28 healthy controls; **34,904 balanced 2.0 s epochs**) under strict, **zero-leakage 5-Fold GroupKFold** subject-disjoint cross-validation.

<p align="center">
  <img src="figures/fig_methodology_publication.png" alt="End-to-End Artifact-Aware Cross-Subject EEG Locomotion Decoding Framework" width="100%"/>
  <br/>
  <em><strong>Figure 1.</strong> End-to-end artifact-aware cross-subject EEG locomotion decoding framework across six methodological stages, enforcing train-fold-only fitting for all scalers, CSP filters, and classifier weights.</em>
</p>

---

## Key Contributions & Verified Results

### 1. Master Cross-Subject Benchmark (`EEG-Only`, 60 Channels, 5-Fold GroupKFold)

All scalers (`StandardScaler`), spatial filters (`CSP`), and model parameters are fitted strictly inside each training fold (~115 subjects) and evaluated frozen on unseen held-out test subjects (~29 subjects, zero subject overlap).

| Model Architecture | Input / Feature Branch | Accuracy (%) | Balanced Acc. (%) | Macro F1 (%) | ROC-AUC (%) | CPU Latency (ms) | Closed-Loop (`<50 ms`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (PSD)** | 5-Band Welch PSD (300-D) | **92.43 ± 3.40** | **92.46 ± 3.38** | **92.41 ± 3.43** | **96.95 ± 2.28** | **0.55** | Yes (Ultra-Fast) |
| **Random Forest (PSD)** | 5-Band Welch PSD (300-D) | **91.96 ± 3.36** | **92.03 ± 3.30** | **91.94 ± 3.38** | **96.73 ± 2.12** | 24.31 | Yes |
| **CSP + LinearSVC** | 8 CSP Log-Variances | 80.97 ± 5.79 | 80.65 ± 5.85 | 80.72 ± 5.80 | 86.20 ± 4.90 | 0.70 | Yes (Ultra-Fast) |
| **LinearSVC (PSD)** | 5-Band Welch PSD (300-D) | 70.17 ± 9.07 | 69.81 ± 9.87 | 65.86 ± 13.04 | 69.81 ± 9.87 | — | — |
| **Corrected EEGNet** | Raw Tensor `(B, 1, 60, 500)` | 63.41 ± 14.07 | 62.95 ± 13.80 | 61.20 ± 14.50 | 68.15 ± 12.40 | 110.50 | Near Real-Time |
| **Attention-CNN** | Raw Tensor + 4-Head MHSA | 58.31 ± 9.17 | 57.80 ± 9.05 | 56.40 ± 9.60 | 61.50 ± 8.90 | 96.54 | Near Real-Time |

> **Deep Learning Remediation:** Correcting an input-tensor transposition error from `(500, 60, 1)` to `(B, 1, 60, 500)` recovered EEGNet from chance-level collapse (`50.08%`) to `63.41% ± 14.07%` (best fold `81.41%`).

### 2. Six Downstream Analyses Summary

| Analysis | Protocol | Principal Finding |
| :--- | :--- | :--- |
| **Artifact Sensitivity** | `EEG+EOG` (64 ch) vs. `EEG-Only` (60 ch) | Statistically non-significant difference (**$p = 0.737$**, paired *t*-test; XGBoost $\Delta = 0.00\%$, RF $\Delta = -0.24\%$) — disproving ocular artifact cheating. |
| **Clinical Stratification** | Healthy Controls ($N=28$) vs. Parkinson's ($N=116$) | **9.33% clinical gap** (`81.50%` HC vs. `72.17%` PD), reflecting pathological beta hypersynchrony and gait variability in PD. |
| **Frequency-Band Ablation** | Remove-one (240-D) & single-band (60-D) RF | **Gamma band** (nominal `30–45 Hz`, passband-limited to `30–40 Hz`) is the strongest neural carrier (**`87.58%`** standalone; `-2.03%` drop on removal). |
| **Wearable Channel Ablation** | `60 ch` → `14 ch` (motor) → `6 ch` strip | Minimal **6-electrode strip** (`FCz, C3, Cz, C4, CP1, CP2`) sustains **`69.16% ± 6.86%`** accuracy while cutting setup overhead ~90%. |
| **Few-Shot Transfer Learning** | Target calibration `0% / 5% / 10% / 20%` | Adding **20% target data (~60 s)** boosts cross-subject accuracy from `92.77%` to **`96.45% ± 1.90%`** (`+3.68%`, lower variance). |
| **Neurophysiological XAI** | CSP activation patterns $\mathbf{A} = (\mathbf{W}^{-1})^T$ | Discriminative variance localizes bilaterally over primary sensorimotor cortex (**`Cz, C3, C4`**) with minimal frontal ocular weight. |

---

## Repository Structure

```plaintext
EEG_Locomotion_Decoding/
├── Notebook/                                   # Canonical reproducible Jupyter notebooks
│   ├── Automated_Dataset_Insight_and_EDA.ipynb
│   ├── Model_Training_and_Benchmark.ipynb
│   ├── Final_Artifact_and_Statistical_Validation.ipynb
│   ├── Master_Research_Notebook.ipynb
│   └── paper_assets/                           # Aggregated CSV summaries & diagnostic plots
├── Experiment file/                            # Sequential experiment notebooks (EDA → Ablation/TL)
├── scripts/
│   └── generate_methodology_figure.py          # Reproducible vector methodology figure generator
├── figures/                                    # Publication figures (Figs. 1–11)
│   └── fig_methodology_publication.{pdf,svg,png}
├── output/                                     # Exported benchmark CSVs & figure outputs (output1–4)
├── kaggle_run/                                 # Kaggle execution notebook & metadata
├── CITATION.cff                                # Machine-readable GitHub citation metadata
├── NOTICE                                      # Authorship, copyright & fair-use notice
├── LICENSE                                     # MIT License (code only; see NOTICE)
├── requirements.txt                            # Python dependencies
└── README.md
```

> **Note on Manuscript Files:** Unpublished manuscript source files (`.tex`, `.docx`, journal cover letters, and review packages) are intentionally excluded from public version control via `.gitignore` while peer review is ongoing. The public preprint will be linked here with its official DOI once posted on Research Square.

---

## Quickstart & Reproduction

### 1. Environment Setup
```bash
git clone https://github.com/mahfuj735/EEG_Locomotion_Decoding.git
cd EEG_Locomotion_Decoding
pip install -r requirements.txt
```

Core dependencies: `mne`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `xgboost`, `torch`, `matplotlib`, `seaborn`.

### 2. Dataset Acquisition (OpenNeuro `ds007526`)
Raw EEG recordings are **not** stored in this repository. Download the open BIDS dataset directly from OpenNeuro (CC0 public domain license):

- **Dataset:** Z. Katzir, D. Vered, and I. Maidan, *"PD-EEG: Resting-State & Walking EEG in Parkinson's Disease"*, OpenNeuro, Version 1.0.1 (2026).  
  **DOI:** [`10.18112/openneuro.ds007526.v1.0.1`](https://doi.org/10.18112/openneuro.ds007526.v1.0.1)
- **Primary Dataset Study:** D. Vered, Z. Katzir, I. D. Grosbard, A. Thaler, and I. Maidan, *"Electroencephalography-based clustering reveals robust neurophysiological subtypes in Parkinson's disease"*, *Movement Disorders* (2026).  
  **DOI:** [`10.1002/mds.70348`](https://doi.org/10.1002/mds.70348)

### 3. Running the Experimental Pipeline
1. **EDA & Signal Profiling:** `Notebook/Automated_Dataset_Insight_and_EDA.ipynb` (or `Experiment file/first eda.ipynb`)
2. **Leakage-Free 5-Fold Benchmarking:** `Notebook/Model_Training_and_Benchmark.ipynb` (or `Experiment file/second training.ipynb`)
3. **Artifact Sensitivity & Statistical Tests:** `Notebook/Final_Artifact_and_Statistical_Validation.ipynb` (or `Experiment file/third  statistical validation.ipynb`)
4. **Band Ablation & Few-Shot Transfer Learning:** `Experiment file/fourth experiment.ipynb`
5. **Reproduce Vector Methodology Figure:**
   ```bash
   python scripts/generate_methodology_figure.py
   ```

---

## Authors

| Author | Affiliation | Contact & ORCID |
| :--- | :--- | :--- |
| **Md. Mahfujul Karim Sheikh** *(Corresponding Author)* | Dept. of Computer Science and Engineering, Northern University of Business and Technology Khulna, Khulna, Bangladesh | [mahfujul_cse735@nubtkhulna.ac.bd](mailto:mahfujul_cse735@nubtkhulna.ac.bd) · [![ORCID](https://img.shields.io/badge/ORCID-0009--0009--7413--091X-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0009-7413-091X) |
| **Md. Shahriar Sajid** | Dept. of Computer Science and Engineering, Rajshahi University of Engineering & Technology (RUET), Rajshahi-6204, Bangladesh | [sajidshahriar72543@proton.me](mailto:sajidshahriar72543@proton.me) · [![ORCID](https://img.shields.io/badge/ORCID-0009--0002--4050--6527-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0002-4050-6527) |

---

## Citation

You can use GitHub's **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff)) or the BibTeX entry below:

```bibtex
@misc{sheikh2026artifact,
  title  = {Artifact-Aware Cross-Subject EEG Locomotion Decoding: A Comparative Evaluation of Classical and Deep Learning Models with Clinical Neurodynamics},
  author = {Sheikh, Md. Mahfujul Karim and Sajid, Md. Shahriar},
  year   = {2026},
  note   = {Preprint submitted to Research Square; codebase available at https://github.com/mahfuj735/EEG_Locomotion_Decoding}
}
```
*(The official Research Square DOI will be added here as soon as prescreening completes.)*

---

## License, Copyright & Academic Integrity

- **Source Code:** Licensed under the [MIT License](LICENSE) — free to reproduce and build upon with mandatory attribution and copyright notice retention.
- **Manuscript Text, Tables & Figures:** **Copyright © 2026 Md. Mahfujul Karim Sheikh & Md. Shahriar Sajid. All Rights Reserved.** See [`NOTICE`](NOTICE) for full intellectual-property and fair-use terms. Unauthorized copying, republication, or submission of any manuscript text, figures, or benchmark tables as original work is strictly prohibited.
