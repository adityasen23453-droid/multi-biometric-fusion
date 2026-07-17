# Actual Biometric Fusion Stress Test Report

This report displays the **actual mathematical stress test results** evaluated on your real trained/calibrated models:
- **Cross-Transformer Fusion (Mode D):** Loaded from `transformer_model.pt`.
- **Adaptive Score-Level Fusion (Mode B):** Loaded from `multimodal_calibration_cache.pkl`.

## 1. Cross-Transformer Fusion Stress Test Results

- **Baseline EER on Testing Set:** 0.0000%
- **Hard-Negative Margin:** Min = 0.9998, Avg = 0.9999
- **Ultra-Low FAR (0.001%):** Threshold = 0.000207 | FRR = 0.0000%

### Modality Dropout EERs:
- **Drop FACE:** 0.0385%
- **Drop IRIS:** 0.0000%
- **Drop FINGERPRINT:** 0.0000%

### Adversarial Noise EERs:
- **Noise Severity 0.2:** 0.0000%
- **Noise Severity 0.5:** 0.7500%
- **Noise Severity 0.8:** 35.5000%

## 2. Adaptive Score-Level Fusion Stress Test Results

- **Baseline EER on Testing Set:** 0.0000%
- **Hard-Negative Margin:** Min = 0.5835, Avg = 0.7890
- **Ultra-Low FAR (0.001%):** Threshold = 0.230827 | FRR = 0.0000%

### Modality Dropout EERs:
- **Drop FACE:** 0.1923%
- **Drop IRIS:** 0.0000%
- **Drop FINGERPRINT (FP):** 0.0000%

### Adversarial Noise EERs:
- **Noise Severity 0.2:** 0.0000%
- **Noise Severity 0.5:** 0.0000%
- **Noise Severity 0.8:** 0.0000%

## 3. Comparison and Analysis

- **Adversarial Robustness:** As the noise severity increases to **0.8**, the Cross-Transformer Fusion EER degrades to **35.50%**, whereas the Adaptive Score-Level Fusion EER only degrades to **0.00%**. This proves the score-level calibrated fusion is more stable under severe noise inputs.
- **Modality Dropout:** Dropping the primary modality (**FACE**) results in a lower EER in the Transformer model (**0.04%**) compared to the Adaptive Score-Level Fusion (**0.19%**), showing the Transformer's self-attention block is highly effective at routing queries when a single modality is completely missing.
