# Cross-Transformer Fusion Audit Report: Face + Fingerprint

This report details the forensic biometric evaluation for active combination **`'face_fp'`** (Face + Fingerprint) evaluated using the **Cross-Transformer Biometric Fusion** model (`transformer_model.pt`).

## 1. Executive Performance Summary

- **Active Combination Key**: `' face_fp '`
- **Included Modalities**: Face + Fingerprint
- **Equal Error Rate (EER)**: **3.8141%**
- **EER Operating Threshold**: **0.0486**
- **Calibrated Decision Threshold**: **0.0610**
- **Area Under ROC Curve (AUC)**: **0.993247**
- **Rank-1 Identification Rate**: **97.19%**
- **Rank-5 Identification Rate**: **98.75%**
- **Mean Reciprocal Rank (MRR)**: **0.980060**

## 2. Score Statistics

| Metric | Genuine Fused Scores | Imposter Fused Scores |
| --- | --- | --- |
| **Mean** | 0.785359 | 0.043597 |
| **Median** | 0.892822 | 0.042735 |
| **Std Dev** | 0.250694 | 0.002708 |
| **Minimum** | 0.043141 | 0.041924 |
| **Maximum** | 0.907577 | 0.145961 |

## 3. Verification Operating Points

| Target FAR | Actual FAR | Threshold | True Accept Rate (TAR) | False Reject Rate (FRR) |
| --- | --- | --- | --- | --- |
| 1.0% | 1.0000% | 0.0519 | 95.94% | 4.06% |
| 0.1% | 0.1000% | 0.0749 | 94.06% | 5.94% |
| 0.01% | 0.0100% | 0.1009 | 92.81% | 7.19% |

