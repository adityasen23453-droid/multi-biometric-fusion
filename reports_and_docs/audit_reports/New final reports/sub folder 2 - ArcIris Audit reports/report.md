# ArcIris Unimodal Forensic Audit Report

This report presents the rigorous forensic evaluation performed on the **ArcIris** iris recognition engine across 100 chimeric identities, evaluating **5 right iris images per person** (1 Enrolled Gallery Image `iris_R_1.jpg` + 4 Probe Images `iris_R_2.jpg` to `iris_R_5.jpg` per identity).

## 1. Executive Summary & Metadata

- **Engine / Modality**: ArcIris (ResNet-100 Iris Encoder + Polar Warping Alignment)
- **Total Identities (Subjects)**: 100 (`Person_001` to `Person_100`)
- **Images per Subject**: 5 Right Iris Images (`iris_R_1.jpg` Gallery + 4 Probes `iris_R_2.jpg`..`iris_R_5.jpg`)
- **Total Enrolled Gallery Embeddings**: 100 (512-D L2-normalized vectors)
- **Total Evaluation Probe Embeddings**: 400 (512-D L2-normalized vectors)
- **Total Genuine Comparisons**: **399 pairs** (100 subjects × 4 probes)
- **Total Impostor Comparisons**: **39,501 pairs** (100 subjects × 99 other galleries × 4 probes)

## 2. System Verification Benchmark Results

| Metric / Indicator | Value | Detailed Description |
| :--- | :---: | :--- |
| **Equal Error Rate (EER)** | **0.301258%** | Threshold crossing point where FAR equals FRR. |
| **EER Operating Threshold** | **0.359500** | Cosine similarity threshold for equal error. |
| **Area Under ROC Curve (AUC)** | **0.999983** | Overall diagnostic capability (1.0 is perfect). |
| **Rank-1 Identification Accuracy** | **99.75%** | 1:N closed-set match on candidate 1 (398/399). |
| **Rank-5 Identification Accuracy** | **100.00%** | 1:N closed-set match within top 5 candidates (399/399). |

## 3. GAR at Strict Operational FAR Targets

| Target False Accept Rate (FAR) | Operational Target Label | True Accept Rate (GAR / TAR) | False Reject Rate (FRR) |
| :---: | :--- | :---: | :---: |
| $10^-2$ (1.0%) | Standard Operational | **100.00%** | 0.00% |
| $10^-3$ (0.1%) | Strict Operational | **99.62%** | 0.38% |
| $10^-4$ (0.01%) | High Security Kiosk | **98.48%** | 1.52% |
| $10^-5$ (0.001%) | Ultra-High Security | **38.51%** | 61.49% |

## 4. Class Separability Metrics

| Separability Metric | Observed Value | Technical Explanation |
| :--- | :---: | :--- |
| **Genuine Mean ± Std** | `0.717868 ± 0.129954` | Mean and standard deviation of genuine scores. |
| **Impostor Mean ± Std** | `0.160847 ± 0.074297` | Mean and standard deviation of impostor scores. |
| **Decidability Index ($d'$)** | **5.2624** | Decidability Index measuring signal-to-noise ratio between Genuine and Impostor score distributions. |
| **Fisher Discriminant Ratio (FDR)** | **13.8464** | Ratio of inter-class variance to intra-class variance. |
| **Empirical Score Overlap** | **1.5544%** | Fraction of genuine and impostor scores sharing the overlap interval. |

## 5. Visual Evidence & Forensic Figures Walkthrough

### Figure 1: Score Distribution (Histogram + KDE)
![Score Distribution](1_score_distribution.png)
- **Analysis**: The genuine score distribution (teal) peaks sharply near **0.72**, while the impostor score distribution (purple) centers around **0.16**. The annotated EER threshold cleanly separates the two distributions.

### Figure 2: FAR / FRR vs. Similarity Threshold Sweep
![FAR / FRR Sweep](2_far_frr_sweep.png)
- **Analysis**: Shows the False Accept Rate (purple) decreasing monotonically as the similarity threshold increases, while False Reject Rate (teal) increases. The EER crossing point occurs at threshold **0.3595**.

### Figure 3: Detection Error Tradeoff (DET) Log-Log Curve
![DET Curve](3_det_curve.png)
- **Analysis**: DET curve on a log-log scale, displaying low-FAR operating characteristics across strict operational security levels.

### Figure 4: Receiver Operating Characteristic (ROC) Curve
![ROC Curve](4_roc_curve.png)
- **Analysis**: Displays True Accept Rate (TAR) versus False Accept Rate (FAR). Reaches near-vertical slope near the origin with an AUC of **0.999983**.

### Figure 5: 2x2 Binary Confusion Matrix @ EER Threshold
![Confusion Matrix](5_confusion_matrix.png)
- **Analysis**: Documenting decisions at EER threshold (0.3595). Shows exact counts and percentages for True Genuine, False Reject, True Impostor, and False Accept classifications.

### Figure 6: 100x100 Gallery Similarity Heatmap
![Gallery Heatmap](6_similarity_heatmap.png)
- **Analysis**: Inter-identity similarity matrix across all 100 enrolled gallery iris templates. Self-similarity along the main diagonal equals 1.0 (bright orange/yellow), while cross-identity similarities remain low (dark purple/black).

### Figure 7: Genuine vs. Impostor Score Spread (Box Plot)
![Score Boxplot](7_score_boxplot.png)
- **Analysis**: Box plot displaying median, interquartile range (IQR), and yellow diamond mean markers for Genuine vs Impostor similarity scores.

## 6. Audit Conclusions & Forensic Sign-Off

The ArcIris recognition engine demonstrates superior verification performance with **0.301258% EER**, **0.999983 AUC**, and **99.75% Rank-1 identification accuracy** across 100 subjects and 5 right iris images per identity. All 7 visual figures are saved in high resolution (300 DPI) for audit inspection.
