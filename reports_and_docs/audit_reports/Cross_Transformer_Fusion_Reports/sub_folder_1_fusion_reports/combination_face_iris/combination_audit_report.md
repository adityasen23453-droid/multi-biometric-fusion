# Cross-Transformer Fusion Audit Report: Face + Iris

This report details the forensic biometric evaluation for active combination **`'face_iris'`** (Face + Iris) evaluated using the **Cross-Transformer Biometric Fusion** model (`transformer_model.pt`).

## 1. Executive Performance Summary

- **Active Combination Key**: `' face_iris '`
- **Included Modalities**: Face + Iris
- **Equal Error Rate (EER)**: **0.0256%**
- **EER Operating Threshold**: **0.0459**
- **Calibrated Decision Threshold**: **0.0459**
- **Area Under ROC Curve (AUC)**: **0.999941**
- **Rank-1 Identification Rate**: **100.00%**
- **Rank-5 Identification Rate**: **100.00%**
- **Mean Reciprocal Rank (MRR)**: **1.000000**

## 2. Score Statistics

| Metric | Genuine Fused Scores | Imposter Fused Scores |
| --- | --- | --- |
| **Mean** | 0.808167 | 0.042786 |
| **Median** | 0.896137 | 0.042704 |
| **Std Dev** | 0.225596 | 0.000330 |
| **Minimum** | 0.045913 | 0.042238 |
| **Maximum** | 0.899430 | 0.046934 |

## 3. Verification Operating Points

| Target FAR | Actual FAR | Threshold | True Accept Rate (TAR) | False Reject Rate (FRR) |
| --- | --- | --- | --- | --- |
| 1.0% | 1.0000% | 0.0440 | 100.00% | 0.00% |
| 0.1% | 0.1000% | 0.0456 | 100.00% | 0.00% |
| 0.01% | 0.0100% | 0.0478 | 99.50% | 0.50% |

