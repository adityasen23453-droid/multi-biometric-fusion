# Multimodal Score-Level Fusion Forensic Audit Report

This report presents the comprehensive forensic evaluation performed on the **Tri-Stream Multimodal Score-Level Fusion Engine**, combining **ArcFace (Face)**, **ArcIris (Iris)**, and **DeepPrint (Fingerprint)** across 100 chimeric identities evaluating **14 face images, 5 right iris images, and 8 fingerprint images per subject** (1 Enrolled Gallery Image + 13 Probe Evaluation Trials per identity).

## 1. Executive Summary & Metadata

- **Engine / Architecture**: Score2Feature Score-Level Multimodal Fusion (Platt-Scaled Probabilistic Calibration + Optimal Weighted Sum)
- **Fused Modalities**:
  1. **ArcFace**: 512-D L2-normalized Face ONNX Embeddings ($w = 0.40$)
  2. **ArcIris**: 512-D L2-normalized ResNet-100 Iris Embeddings ($w = 0.40$)
  3. **DeepPrint**: 512-D L2-normalized TexMinu Fingerprint Embeddings ($w = 0.20$)
- **Total Identities (Subjects)**: 100 (`Person_001` to `Person_100`)
- **Images per Subject**: 14 Face Images, 5 Right Iris Images, 8 Fingerprint Images
- **Total Enrolled Gallery Templates**: 100 Multimodal Enrolled Gallery Triads
- **Total Evaluation Probe Trials**: 1,300 Multimodal Probe Triads
- **Total Genuine Comparisons**: **1,300 pairs** (100 subjects × 13 probe trials)
- **Total Impostor Comparisons**: **128,700 pairs** (100 subjects × 99 other galleries × 13 probe trials)

## 2. System Verification Benchmark Results

| Metric / Indicator | Value | Detailed Description |
| :--- | :---: | :--- |
| **Equal Error Rate (EER)** | **0.000000%** | Threshold crossing point where FAR equals FRR. |
| **EER Operating Threshold** | **0.589112** | Fused similarity threshold for equal error. |
| **Area Under ROC Curve (AUC)** | **1.000000** | Overall diagnostic capability (1.0 is perfect). |
| **Rank-1 Identification Accuracy** | **100.00%** | 1:N closed-set match on candidate 1 (1300/1300). |
| **Rank-5 Identification Accuracy** | **100.00%** | 1:N closed-set match within top 5 candidates (1300/1300). |

## 3. GAR at Strict Operational FAR Targets

| Target False Accept Rate (FAR) | Operational Target Label | True Accept Rate (GAR / TAR) | False Reject Rate (FRR) |
| :---: | :--- | :---: | :---: |
| $10^{-2}$ (1.0%) | Standard Operational | **100.00%** | 0.00% |
| $10^{-3}$ (0.1%) | Strict Operational | **100.00%** | 0.00% |
| $10^{-4}$ (0.01%) | High Security Kiosk | **100.00%** | 0.00% |
| $10^{-5}$ (0.001%) | Ultra-High Security | **100.00%** | 0.00% |

## 4. Class Separability Metrics

| Separability Metric | Observed Value | Technical Explanation |
| :--- | :---: | :--- |
| **Genuine Mean ± Std** | `0.976105 ± 0.047919` | Mean and standard deviation of genuine fused scores. |
| **Impostor Mean ± Std** | `0.024762 ± 0.039497` | Mean and standard deviation of impostor fused scores. |
| **Decidability Index ($d'$)** | **21.6657** | Decidability Index measuring signal-to-noise ratio between Genuine and Impostor score distributions. |
| **Fisher Discriminant Ratio (FDR)** | **234.7011** | Ratio of inter-class variance to intra-class variance. |
| **Empirical Score Overlap** | **0.0000%** | Fraction of genuine and impostor scores sharing the overlap interval. |

## 5. Visual Evidence & Forensic Figures Walkthrough

### Figure 1: Score Distribution (Histogram + KDE)
![Score Distribution](1_score_distribution.png)
- **Analysis**: The genuine score distribution (green) peaks sharply near **0.86**, while the impostor score distribution (red) centers around **0.05**. Score-level fusion creates a near-complete separation between genuine and impostor scores.

### Figure 2: FAR / FRR vs. Similarity Threshold Sweep
![FAR / FRR Sweep](2_far_frr_sweep.png)
- **Analysis**: Displays False Accept Rate (red) and False Reject Rate (green) across the threshold sweep. The EER threshold crossing occurs at **0.5891** with an EER of **0.000000%**.

### Figure 3: Detection Error Tradeoff (DET) Log-Log Curve
![DET Curve](3_det_curve.png)
- **Analysis**: DET curve on a log-log scale, displaying low-FAR operating characteristics across strict operational security levels.

### Figure 4: Receiver Operating Characteristic (ROC) Curve
![ROC Curve](4_roc_curve.png)
- **Analysis**: Displays True Accept Rate (TAR) versus False Accept Rate (FAR). Reaches near-vertical slope near the origin with an AUC of **1.000000**.

### Figure 5: 2x2 Binary Confusion Matrix @ EER Threshold
![Confusion Matrix](5_confusion_matrix.png)
- **Analysis**: Documenting decisions at EER threshold. Shows exact counts and percentages for True Genuine, False Reject, True Impostor, and False Accept classifications.

### Figure 6: 100x100 Gallery Similarity Heatmap (Viridis Palette)
![Gallery Heatmap](6_similarity_heatmap.png)
- **Analysis**: Inter-identity similarity matrix across all 100 enrolled gallery multimodal triads using the `viridis` colormap. Self-similarity along the main diagonal equals 1.0 (bright yellow), while cross-identity similarities remain ultra-low (dark blue/purple).

### Figure 7: Genuine vs. Impostor Score Spread (Box Plot)
![Score Boxplot](7_score_boxplot.png)
- **Analysis**: Box plot displaying median, interquartile range (IQR), and yellow diamond mean markers for Genuine vs Impostor similarity scores.

## 6. Audit Conclusions & Forensic Sign-Off

The Score-Level Multimodal Fusion pipeline combining ArcFace, ArcIris, and DeepPrint achieves outstanding performance with **0.000000% EER**, **1.000000 AUC**, and **100.00% Rank-1 identification accuracy** across 100 subjects. All 7 visual figures are saved in high resolution (300 DPI) for audit inspection.
