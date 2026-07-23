# Cross-Transformer Fusion Audit Report: Face + Iris + Fingerprint

This report details the forensic biometric evaluation for active combination **`'face_iris_fp'`** (Face + Iris + Fingerprint) evaluated using the **Cross-Transformer Biometric Fusion** model (`transformer_model.pt`).

## 1. Executive Performance Summary

- **Active Combination Key**: `' face_iris_fp '`
- **Included Modalities**: Face + Iris + Fingerprint
- **Equal Error Rate (EER)**: **0.0128%**
- **EER Operating Threshold**: **0.0470**
- **Calibrated Decision Threshold**: **0.0470**
- **Area Under ROC Curve (AUC)**: **0.999952**
- **Rank-1 Identification Rate**: **100.00%**
- **Rank-5 Identification Rate**: **100.00%**
- **Mean Reciprocal Rank (MRR)**: **1.000000**

## 2. Score Statistics

| Metric | Genuine Fused Scores | Imposter Fused Scores |
| --- | --- | --- |
| **Mean** | 0.770960 | 0.042903 |
| **Median** | 0.897478 | 0.042834 |
| **Std Dev** | 0.260550 | 0.000336 |
| **Minimum** | 0.047048 | 0.042238 |
| **Maximum** | 0.905871 | 0.047410 |

## 3. Verification Operating Points

| Target FAR | Actual FAR | Threshold | True Accept Rate (TAR) | False Reject Rate (FRR) |
| --- | --- | --- | --- | --- |
| 1.0% | 1.0000% | 0.0442 | 100.00% | 0.00% |
| 0.1% | 0.1000% | 0.0462 | 100.00% | 0.00% |
| 0.01% | 0.0100% | 0.0474 | 98.50% | 1.50% |

