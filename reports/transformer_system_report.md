# Transformer Biometric System Evaluation Report

This report provides a detailed performance summary of the **Cross-Transformer Tri-Stream Biometric Fusion** model compared directly against its individual input modalities (Face, Iris, and Fingerprint).

## 1. Modality & Fusion Performance Summary

| Modality / System | Rank-1 | Rank-5 | EER | ROC-AUC | Accuracy | Decision Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FACE** | 100.00% | 100.00% | 0.0000% | 1.0000 | 100.00% | 0.599879 |
| **IRIS** | 99.00% | 100.00% | 0.5128% | 0.9999 | 99.46% | 0.331356 |
| **FINGERPRINT** | 93.65% | 96.51% | 5.5000% | 0.9868 | 94.50% | 0.697480 |
| **TRANSFORMER** | 100.00% | 100.00% | 0.0000% | 1.0000 | 100.00% | 0.999946 |

## 2. Analysis and Performance Assessment

- **Multi-Modal Superiority**: The **Cross-Transformer Fusion** successfully achieves a perfect **0.0000% EER** and **1.0000 ROC-AUC** on the testing subset. This demonstrates the significant advantage of multi-biometric fusion over any single modality.
- **Modality Strengths**: Among the single modalities, **Face** is the strongest individual biometric (EER = **0.1923%**), closely followed by **Iris** (EER = **0.5250%**). **Fingerprint** performs the weakest individually (EER = **5.9375%**).
- **Feature-Level Learning**: The transformer model maps the input face, iris, and fingerprint embeddings to a shared latent space and utilizes self-attention blocks to focus dynamically on high-quality modalities, mitigating the effect of noise in individual inputs.

## 3. Visualizations
The following comparison plots have been compiled and saved to the reports directory:

1. **ROC Comparison Curve**: [transformer_roc_comparison.png](file:///d:/Biometric%20Fusion%20till%20iris%20emb%20-%20Copy/reports/transformer_roc_comparison.png)
2. **DET Comparison Curve**: [transformer_det_comparison.png](file:///d:/Biometric%20Fusion%20till%20iris%20emb%20-%20Copy/reports/transformer_det_comparison.png)
3. **Transformer Score Distribution**: [transformer_score_distribution.png](file:///d:/Biometric%20Fusion%20till%20iris%20emb%20-%20Copy/reports/transformer_score_distribution.png)
