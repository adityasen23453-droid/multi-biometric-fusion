# Cross-Transformer Modality Combinations Audit Summary

This report summarizes the performance of the **Cross-Transformer Biometric Fusion** model across all active modality combinations.

## 1. Combination Performance Table

| Active Combination Key | Included Modalities | Equal Error Rate (EER) | ROC-AUC | Rank-1 Accuracy | Decision Threshold |
| --- | --- | --- | --- | --- | --- |
| `' face_iris_fp '` | Face + Iris + Fingerprint | **0.0128%** | **0.999952** | **100.00%** | `0.0470` |
| `' face_iris '` | Face + Iris | **0.0256%** | **0.999941** | **100.00%** | `0.0459` |
| `' face_fp '` | Face + Fingerprint | **3.8141%** | **0.993247** | **97.19%** | `0.0610` |
| `' iris_fp '` | Iris + Fingerprint | **1.0000%** | **0.999593** | **99.00%** | `0.0448` |


## 2. Dynamic Feature Fusion Analysis

Thanks to the Modality Dropout applied during training (Face: 40%, Iris: 15%, Fingerprint: 15%), the PyTorch Cross-Transformer Encoder (`transformer_model.pt`) maintains strong biometric performance even when individual modalities are missing or degraded by noise.
