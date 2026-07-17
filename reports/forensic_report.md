# Forensic Biometric System Evaluation Report

Generated on: 2026-07-17 10:27:03

## 1. System Metadata
- **Enrolled subjects**: 40
- **Unseen subjects**: 0
- **Total images**: 1080
- **Seed**: 42
- **Data split**: Chimeric_Dataset_Noisy
- **Model type**: trained
- **Latency face**: 0.1
- **Latency iris**: 0.1
- **Latency fingerprint**: 0.1
- **Latency fusion b**: 0.1
- **Latency fusion c**: 0.1
- **Latency fusion d**: 0.1
- **Latency total**: 0.5

## 2. Evaluation Results Summary

| Modality / System | Rank-1 | EER | ROC-AUC | Accuracy | Decision Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FACE** | 99.81% | 0.1923% | 0.9987 | 99.81% | 0.226314 |
| **IRIS** | 99.00% | 0.5250% | 0.9999 | 99.48% | 0.331026 |
| **FINGERPRINT** | 92.19% | 5.9375% | 0.9746 | 94.07% | 0.688184 |
| **FUSION MODE A** | 100.00% | 0.0000% | 1.0000 | 100.00% | 0.518636 |
| **FUSION MODE B** | 100.00% | 0.0000% | 1.0000 | 100.00% | 0.425655 |
| **FUSION MODE C** | 100.00% | 0.0000% | 1.0000 | 100.00% | 0.609991 |
| **FUSION MODE D** | 100.00% | 0.0000% | 1.0000 | 100.00% | 0.998964 |

## 3. Qualitative Error Analysis

### FACE Modality Errors
#### False Rejects (Genuine mismatched):
1. Subject Person_065 matched with score 0.0000

#### False Accepts (Impostors accepted):
1. Gallery Person_006 vs Probe Person_005 matched with score 0.2406
2. Gallery Person_005 vs Probe Person_006 matched with score 0.2362
3. Gallery Person_005 vs Probe Person_006 matched with score 0.2284

### IRIS Modality Errors
#### False Rejects (Genuine mismatched):
1. Subject Person_005 matched with score 0.3260

#### False Accepts (Impostors accepted):
1. Gallery Person_065 vs Probe Person_001 matched with score 0.3392
2. Gallery Person_072 vs Probe Person_005 matched with score 0.3834
3. Gallery Person_082 vs Probe Person_005 matched with score 0.3343

### FINGERPRINT Modality Errors
#### False Rejects (Genuine mismatched):
1. Subject Person_001 matched with score 0.6642
2. Subject Person_001 matched with score 0.6374
3. Subject Person_006 matched with score 0.3654

#### False Accepts (Impostors accepted):
1. Gallery Person_014 vs Probe Person_001 matched with score 0.7559
2. Gallery Person_014 vs Probe Person_001 matched with score 0.7725
3. Gallery Person_014 vs Probe Person_001 matched with score 0.7704

### FUSION MODE A Modality Errors
#### False Rejects (Genuine mismatched):

#### False Accepts (Impostors accepted):

### FUSION MODE B Modality Errors
#### False Rejects (Genuine mismatched):

#### False Accepts (Impostors accepted):

### FUSION MODE C Modality Errors
#### False Rejects (Genuine mismatched):

#### False Accepts (Impostors accepted):

### FUSION MODE D Modality Errors
#### False Rejects (Genuine mismatched):

#### False Accepts (Impostors accepted):

