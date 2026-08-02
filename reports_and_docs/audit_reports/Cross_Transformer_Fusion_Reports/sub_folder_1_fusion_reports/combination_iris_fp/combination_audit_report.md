# Cross-Transformer Fusion Audit Report: Iris + Fingerprint

This report details the forensic biometric evaluation for active combination **`'iris_fp'`** (Iris + Fingerprint) evaluated using the **Cross-Transformer Biometric Fusion** model (`transformer_model.pt`).

## 1. Executive Performance Summary

- **Active Combination Key**: `' iris_fp '`
- **Included Modalities**: Iris + Fingerprint
- **Equal Error Rate (EER)**: **1.0000%**
- **EER Operating Threshold**: **0.0449**
- **Calibrated Decision Threshold**: **0.0448**
- **Area Under ROC Curve (AUC)**: **0.999593**
- **Rank-1 Identification Rate**: **99.00%**
- **Rank-5 Identification Rate**: **100.00%**
- **Mean Reciprocal Rank (MRR)**: **0.994167**

## 2. Score Statistics

| Metric | Genuine Fused Scores | Imposter Fused Scores |
| --- | --- | --- |
| **Mean** | 0.759654 | 0.043469 |
| **Median** | 0.906139 | 0.043425 |
| **Std Dev** | 0.287345 | 0.000390 |
| **Minimum** | 0.044228 | 0.042892 |
| **Maximum** | 0.913893 | 0.051530 |

## 3. Verification Operating Points

| Target FAR | Actual FAR | Threshold | True Accept Rate (TAR) | False Reject Rate (FRR) |
| --- | --- | --- | --- | --- |
| 1.0% | 1.0000% | 0.0449 | 99.00% | 1.00% |
| 0.1% | 0.1000% | 0.0478 | 96.50% | 3.50% |
| 0.01% | 0.0100% | 0.0516 | 95.50% | 4.50% |

