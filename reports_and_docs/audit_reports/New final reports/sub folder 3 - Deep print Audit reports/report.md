# DeepPrint Unimodal Forensic Audit Report

This report presents the rigorous forensic evaluation performed on the **DeepPrint (TexMinu 512-D backbone)** fingerprint recognition engine across 100 chimeric identities, evaluating **8 fingerprint images per person** (1 Enrolled Gallery Fingerprint Image + 7 Probe Fingerprint Images per identity).

## 1. Executive Summary & Metadata

- **Engine / Modality**: DeepPrint (ResNet-style TexMinu: 256 Texture + 256 Minutiae Embeddings)
- **Total Identities (Subjects)**: 100 (`Person_001` to `Person_100`)
- **Images per Subject**: 8 Fingerprint Images (1 Enrolled Gallery Image + 7 Probe Images)
- **Total Enrolled Gallery Embeddings**: 100 (512-D L2-normalized vectors)
- **Total Evaluation Probe Embeddings**: 700 (512-D L2-normalized vectors)
- **Total Genuine Comparisons**: **700 pairs** (100 subjects × 7 probes)
- **Total Impostor Comparisons**: **69,300 pairs** (100 subjects × 99 other galleries × 7 probes)

## 2. System Verification Benchmark Results

| Metric / Indicator | Value | Detailed Description |
| :--- | :---: | :--- |
| **Equal Error Rate (EER)** | **3.821068%** | Threshold crossing point where FAR equals FRR. |
| **EER Operating Threshold** | **0.736223** | Cosine similarity threshold for equal error. |
| **Area Under ROC Curve (AUC)** | **0.992403** | Overall diagnostic capability (1.0 is perfect). |
| **Rank-1 Identification Accuracy** | **94.86%** | 1:N closed-set match on candidate 1 (664/700). |
| **Rank-5 Identification Accuracy** | **98.29%** | 1:N closed-set match within top 5 candidates (688/700). |

## 3. GAR at Strict Operational FAR Targets

| Target False Accept Rate (FAR) | Operational Target Label | True Accept Rate (GAR / TAR) | False Reject Rate (FRR) |
| :---: | :--- | :---: | :---: |
| $10^-2$ (1.0%) | Standard Operational | **92.14%** | 7.86% |
| $10^-3$ (0.1%) | Strict Operational | **80.66%** | 19.34% |
| $10^-4$ (0.01%) | High Security Kiosk | **53.36%** | 46.64% |
| $10^-5$ (0.001%) | Ultra-High Security | **27.23%** | 72.77% |

## 4. Class Separability Metrics

| Separability Metric | Observed Value | Technical Explanation |
| :--- | :---: | :--- |
| **Genuine Mean ± Std** | `0.916077 ± 0.085611` | Mean and standard deviation of genuine scores. |
| **Impostor Mean ± Std** | `0.354576 ± 0.195009` | Mean and standard deviation of impostor scores. |
| **Decidability Index ($d'$)** | **3.7286** | Decidability Index measuring signal-to-noise ratio between Genuine and Impostor score distributions. |
| **Fisher Discriminant Ratio (FDR)** | **6.9511** | Ratio of inter-class variance to intra-class variance. |
| **Empirical Score Overlap** | **56.3240%** | Fraction of genuine and impostor scores sharing the overlap interval. |

## 5. Visual Evidence & Forensic Figures Walkthrough

### Figure 1: Score Distribution (Histogram + KDE)
![Score Distribution](1_score_distribution.png)
- **Analysis**: The genuine score distribution (blue) peaks sharply around **0.92**, while the impostor score distribution (yellow/gold) centers around **0.35**. The annotated EER threshold cleanly separates the two distributions.

### Figure 2: FAR / FRR vs. Similarity Threshold Sweep
![FAR / FRR Sweep](2_far_frr_sweep.png)
- **Analysis**: Shows the False Accept Rate (gold) decreasing monotonically as the similarity threshold increases, while False Reject Rate (blue) increases. The EER crossing point occurs at threshold **0.7362**.

### Figure 3: Detection Error Tradeoff (DET) Log-Log Curve
![DET Curve](3_det_curve.png)
- **Analysis**: DET curve on a log-log scale, displaying low-FAR operating characteristics across strict operational security levels.

### Figure 4: Receiver Operating Characteristic (ROC) Curve
![ROC Curve](4_roc_curve.png)
- **Analysis**: Displays True Accept Rate (TAR) versus False Accept Rate (FAR). Reaches near-vertical slope near the origin with an AUC of **0.992403**.

### Figure 5: 2x2 Binary Confusion Matrix @ EER Threshold
![Confusion Matrix](5_confusion_matrix.png)
- **Analysis**: Documenting decisions at EER threshold. Shows exact counts and percentages for True Genuine, False Reject, True Impostor, and False Accept classifications.

### Figure 6: 100x100 Gallery Similarity Heatmap (Viridis Palette)
![Gallery Heatmap](6_similarity_heatmap.png)
- **Analysis**: Inter-identity similarity matrix across all 100 enrolled gallery fingerprint templates. Self-similarity along the main diagonal equals 1.0 (bright yellow), while cross-identity similarities remain low (dark purple/blue).

### Figure 7: Genuine vs. Impostor Score Spread (Box Plot)
![Score Boxplot](7_score_boxplot.png)
- **Analysis**: Box plot displaying median, interquartile range (IQR), and yellow diamond mean markers for Genuine vs Impostor similarity scores.

## 6. Audit Conclusions & Forensic Sign-Off

The DeepPrint recognition engine demonstrates strong verification performance with **3.821068% EER**, **0.992403 AUC**, and **94.86% Rank-1 identification accuracy** across 100 subjects and 8 fingerprint images per identity. All 7 visual figures are saved in high resolution (300 DPI) with `viridis` heatmap rendering for audit inspection.
