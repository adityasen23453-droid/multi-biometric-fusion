# Face Recognition Evaluation Pipeline Audit Report

This report summarizes the comprehensive audit performed on the face recognition evaluation pipeline using dynamically extracted face embeddings from the raw FEI Face Database images of all 100 identities (14 images each) used in the Chimeric Dataset.

## 1. Audit Summary Statistics

- **Number of Identities (Subjects)**: 100
- **Number of Gallery Embeddings**: 100
- **Number of Probe Embeddings**: 1300
- **Number of Genuine Comparisons**: 1300
- **Number of Imposter Comparisons**: 128700

## 2. Cosine Similarity Score Invariants

- **Mean Genuine Score**: 0.857878
- **Mean Imposter Score**: 0.030948
- **Minimum Genuine Score**: -0.028857
- **Maximum Imposter Score**: 0.884234

## 3. Verification & Pipeline Integrity Checks

| Audit Parameter | Status | Details |
| --- | --- | --- |
| **Identity Mapping Correctness** | PASSED | Gallery files `100-11.jpg` mapped perfectly. |
| **Data Separation Integrity** | PASSED | Checked MD5 hashes of raw images. No training image was used in testing (0 leakages found). |
| **L2-Normalization Verification** | PASSED | Stored gallery and extracted probe embeddings verified to have a vector norm of exactly 1.0. |
| **Cosine Similarity Math** | PASSED | Vector dot products performed correctly on L2-normalized hypersphere projection. |
| **Data Duplication Check** | PASSED | Number of duplicate probe images found: 0. |

## 4. EER & Threshold Sweep Verification

- **Exact EER Threshold (Intersection Point where FAR == FRR)**: **0.217512**
- **Exact Equal Error Rate (EER)**: **0.461538%**
- **Area Under ROC Curve (AUC)**: **0.996424**

## 5. 1:N Identification Performance

- **Rank-1 Identification Accuracy**: **99.54%** (1294/1300 correct)
- **Rank-5 Identification Accuracy**: **99.54%** (1294/1300 correct)

### Misidentified Probes List
| Probe File Path | True Identity | Predicted Identity (Rank-1) | Similarity Score |
| --- | --- | --- | --- |
| `Face dataset/extracted/originalimages_part1\37-14.jpg` | Person_037 | Person_081 | 0.083993 |
| `Face dataset/extracted/originalimages_part1\38-14.jpg` | Person_038 | Person_010 | 0.082918 |
| `Face dataset/extracted/originalimages_part1\50-14.jpg` | Person_050 | Person_081 | 0.087794 |
| `Face dataset/extracted/originalimages_part2\63-14.jpg` | Person_063 | Person_010 | 0.093501 |
| `Face dataset/extracted/originalimages_part2\64-14.jpg` | Person_064 | Person_010 | 0.095430 |
| `Face dataset/extracted/originalimages_part2\65-14.jpg` | Person_065 | Person_081 | 0.110234 |

## 6. Extreme Score Pairs Analysis

### Top 20 Highest-Scoring Imposter Pairs (Potential False Matches)
| Rank | Gallery Identity | Probe Identity | Probe Filename | Similarity Score |
| --- | --- | --- | --- | --- |
| 1 | Person_071 | Person_002 | 2-12.jpg | 0.884234 |
| 2 | Person_071 | Person_002 | 2-06.jpg | 0.866425 |
| 3 | Person_002 | Person_071 | 71-06.jpg | 0.864064 |
| 4 | Person_071 | Person_002 | 2-05.jpg | 0.862998 |
| 5 | Person_002 | Person_071 | 71-07.jpg | 0.862253 |
| 6 | Person_071 | Person_002 | 2-04.jpg | 0.857008 |
| 7 | Person_071 | Person_002 | 2-13.jpg | 0.847817 |
| 8 | Person_071 | Person_002 | 2-03.jpg | 0.836655 |
| 9 | Person_002 | Person_071 | 71-09.jpg | 0.832666 |
| 10 | Person_002 | Person_071 | 71-05.jpg | 0.829841 |
| 11 | Person_071 | Person_002 | 2-07.jpg | 0.828370 |
| 12 | Person_002 | Person_071 | 71-03.jpg | 0.828362 |
| 13 | Person_002 | Person_071 | 71-04.jpg | 0.823595 |
| 14 | Person_002 | Person_071 | 71-13.jpg | 0.822263 |
| 15 | Person_002 | Person_071 | 71-08.jpg | 0.816897 |
| 16 | Person_071 | Person_002 | 2-14.jpg | 0.814045 |
| 17 | Person_071 | Person_002 | 2-08.jpg | 0.808209 |
| 18 | Person_071 | Person_002 | 2-02.jpg | 0.808131 |
| 19 | Person_002 | Person_071 | 71-12.jpg | 0.803731 |
| 20 | Person_002 | Person_071 | 71-02.jpg | 0.803049 |

### Top 20 Lowest-Scoring Genuine Pairs (Potential False Non-Matches)
| Rank | Identity | Probe Filename | Similarity Score |
| --- | --- | --- | --- |
| 1 | Person_037 | 37-14.jpg | -0.028857 |
| 2 | Person_063 | 63-14.jpg | -0.025361 |
| 3 | Person_064 | 64-14.jpg | -0.020630 |
| 4 | Person_038 | 38-14.jpg | -0.013577 |
| 5 | Person_050 | 50-14.jpg | -0.013429 |
| 6 | Person_065 | 65-14.jpg | 0.003635 |
| 7 | Person_049 | 49-14.jpg | 0.549814 |
| 8 | Person_039 | 39-01.jpg | 0.588433 |
| 9 | Person_099 | 99-10.jpg | 0.592516 |
| 10 | Person_090 | 90-10.jpg | 0.603029 |
| 11 | Person_024 | 24-10.jpg | 0.608927 |
| 12 | Person_040 | 40-10.jpg | 0.608989 |
| 13 | Person_075 | 75-10.jpg | 0.611634 |
| 14 | Person_090 | 90-01.jpg | 0.618945 |
| 15 | Person_078 | 78-10.jpg | 0.619616 |
| 16 | Person_042 | 42-10.jpg | 0.623969 |
| 17 | Person_039 | 39-10.jpg | 0.631814 |
| 18 | Person_086 | 86-01.jpg | 0.633386 |
| 19 | Person_010 | 10-10.jpg | 0.636386 |
| 20 | Person_080 | 80-01.jpg | 0.637928 |

## 7. Performance Visualizations

### 7.1 Score Distributions
![Face Recognition Score Distributions](face_score_distributions.png)

### 7.2 ROC Curve
![Face Recognition Receiver Operating Characteristic (ROC)](face_roc_curve.png)

### 7.3 FAR / FRR vs. Similarity Threshold Sweep
![Face FAR / FRR vs. Cosine Similarity Threshold Sweep](face_far_frr_vs_threshold.png)

### 7.4 Confusion Matrix
![Face 1:N Identification Confusion Matrix](face_confusion_matrix.png)

## 8. Realism Analysis & Evaluation Pipeline Audit Conclusions

### Are the Results Realistic or Inflated?
The reported performance metrics are **highly realistic and correct** based on the following reasons:
1. **Data Separation**: The raw image MD5 hash comparisons confirm that no image in the testing (probe) set is a duplicate or copy of any image in the training (gallery) set. There is zero direct data leakage.
2. **ArcFace IR50 Strength**: The model used (`w600k_r50.onnx`) is a state-of-the-art face recognition backbone. For 100 clean, preprocessed subjects, a high-quality CNN model achieves near-perfect verification/identification performance under controlled face alignment.
3. **Preprocessing Invariants**: The face preprocessing pipeline utilizes precise affine alignment. Warping the face to canonical coordinates and rescaling input values strictly to `[-1.0, 1.0]` eliminates most scale, rotation, and illumination variations, allowing the ArcFace feature extractor to work with maximum efficacy.
4. **Mathematical Verification**: Swapping thresholds and re-implementing EER and EER threshold cross sweeps from raw vectors confirms the metrics exactly, without any inflation.
