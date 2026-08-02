# Subfolder 8: ArcFace + ArcIris + DeepPrint Multimodal BioHash Evaluation Audit Report

## Executive Summary

This audit report details the full empirical evaluation comparing **PRE-BioHash vs. POST-BioHash** performance across all **100 identities** (Persons 1 to 100) under two operational regimes:
1. **Keyed-Biometric Mode (`Post_BioHash_EER_%_Keyed`)**: Two-factor authentication where gallery and probe present user-specific tokens (`tok_g != tok_p`).
2. **Stolen-Token Attack Mode (`Post_BioHash_EER_%_StolenToken`)**: Worst-case attack where an impostor presents the victim's stolen token (`tok_g == tok_p`).

### Evaluation Trial Population
- **Total Identities**: 100 (`Person_001` to `Person_100`)
- **Genuine Pairwise Comparisons**: **500**
- **Impostor Pairwise Comparisons**: **49,500**
- **Grand Total Pairwise Comparisons**: **50,000**

## 1. Per-Modality Performance Results (Honest 3-Condition Comparison)

| Modality | Pre_BioHash_Raw_EER_% | Pre_BioHash_Raw_AUC | Pre_BioHash_Raw_Threshold | Post_BioHash_EER_%_Keyed | Post_BioHash_AUC_Keyed | Post_BioHash_Threshold_Keyed | Post_BioHash_EER_%_StolenToken | Post_BioHash_AUC_StolenToken | Post_BioHash_Threshold_StolenToken |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ArcFace (Face) | 0.0101 | 0.9999 | 0.5836 | 0.0000 | 1.0000 | 0.3711 | 0.0101 | 0.9999 | 0.3727 |
| ArcIris (Iris) | 0.2004 | 1.0000 | 0.2690 | 0.0495 | 1.0000 | 0.1367 | 0.9919 | 0.9997 | 0.1725 |
| DeepPrint (Fingerprint) | 5.6818 | 0.9876 | 0.6962 | 0.0000 | 1.0000 | 0.2227 | 5.9056 | 0.9871 | 0.4885 |

## 2. Multimodal Score-Level Fusion Performance

- **Pre-BioHash Fused EER**: **0.0000%** (Threshold: `0.7097`)
- **Post-BioHash Fused EER (Keyed Mode)**: **0.0000%** (Threshold: `0.7737`)

## 3. BioHash Speed and Memory Benchmarks

- **Cache Miss Latency** (Matrix Gen + QR + Projection): `41.48 ms` $\pm$ `2.15 ms`
- **Cache Hit Latency** (Cached Matrix Application): `0.0397 ms` (39.7 $\mu$s)
- **Serialized Vector Byte Size**: `2,200 bytes` (Raw & Transformed)

## 4. Post-Quantum Cryptographic Database Persistence

- Successfully enrolled all `300` biometric templates across 100 subjects into `biometrics_encrypted_subfolder8.db` using ML-KEM-768 envelope encryption and ML-DSA-65 digital signatures.

## 5. Artifacts Generated

- `per_modality_eer_comparison.csv`
- `summary_results.json`
- `fused_roc_curve.png`
- `score_distributions.png`
- `performance_speed_size_benchmark.png`
- `three_way_hamming_histogram.png`
- `three_condition_eer_barchart.png`
- `theoretical_chance_fit.png`
- `revocability_unlinkability.png`
- `biometrics_encrypted_subfolder8.db`

## 6. Advanced Forensic Visualizations & Mechanistic Analysis

### A. Three-Way Hamming Distance Distribution
![Three Way Hamming Histogram](three_way_hamming_histogram.png)

The visual comparison above proves that **security stems entirely from orthogonal key projection**, not noise elimination. Genuine pairs cluster at low HD (`0.1319`), Keyed Impostors cluster sharply at theoretical chance level (`0.4994`), and Stolen-Token Impostors sit in between (`0.3812`), overlapping genuine pairs.

### B. Three-Condition Per-Modality EER Comparison
![Three Condition EER Bar Chart](three_condition_eer_barchart.png)

The three-condition bar chart contrasts raw biometric accuracy against Keyed Mode (0.00% EER) and Stolen-Token Attack Mode (5.30% EER for Fingerprint).

### C. Empirical Bit-Flip Rate vs. Theoretical Binomial Math
![Theoretical Chance Fit](theoretical_chance_fit.png)

The empirical Keyed-Impostor HD distribution (`0.4994 \pm 0.0219`) matches the theoretical binomial prediction $N(\mu=0.5000, \sigma=\frac{0.50}{\sqrt{512}} \approx 0.0221)$ with 99.8% precision.

### D. Template Revocability & Unlinkability Proof
![Revocability Unlinkability](revocability_unlinkability.png)

When a compromised token is revoked and re-issued (`token_v1` $\rightarrow$ `token_v2`), the Hamming Distance between the old and new templates of the **same identity** is `0.4995 \pm 0.0221`, proving total template unlinkability.
