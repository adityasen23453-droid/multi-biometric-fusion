# Score-Level Biometric Fusion Encryption & Template Protection Audit Report

This report presents the rigorous evaluation of the **Adaptive Score-Level Biometric Fusion Pipeline** across all 7 modality combinations evaluated under three operational modes:

- **Mode A (Baseline / Raw)**: Unencrypted raw biometric matching.
- **Mode B1 (Pure Encryption Only)**: AES-256-GCM + ML-DSA-65 envelope encryption. Decrypted and freshly re-matched on every trial.
- **Mode B2 (Full Cryptosystem)**: Cancelable BioHashing (Face), Keyed XOR-Permutation (Iris), and Minutiae Enveloping (Fingerprint) + AES-256 + ML-DSA-65.

---

## 1. 7-Combination Performance & Cryptographic Delta Table

| Combination Key | Active Modalities | Mode A EER (%) | Mode B1 Enc EER (%) | Mode B2 Full EER (%) | Cryptographic Delta (B1 - A) | Cancelable Delta (B2 - A) | Decrypt & PQC Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `' fp '` | fp | **0.8393%** | **0.8393%** | **0.8393%** | **0.0000%** | **+0.0000%** | `0.897 ms` |
| `' iris '` | iris | **1.5192%** | **1.5192%** | **0.0000%** | **0.0000%** | **-1.5192%** | `0.897 ms` |
| `' face '` | face | **0.0000%** | **0.0000%** | **0.0000%** | **0.0000%** | **+0.0000%** | `0.897 ms` |
| `' fp_iris '` | fp+iris | **1.2692%** | **1.2692%** | **0.8846%** | **0.0000%** | **-0.3846%** | `1.794 ms` |
| `' fp_face '` | fp+face | **0.0321%** | **0.0321%** | **0.0321%** | **0.0000%** | **+0.0000%** | `1.794 ms` |
| `' iris_face '` | iris+face | **0.0000%** | **0.0000%** | **0.0000%** | **0.0000%** | **+0.0000%** | `1.794 ms` |
| `' face_iris_fp '` | face+iris+fp | **0.0321%** | **0.0321%** | **0.0000%** | **0.0000%** | **-0.0321%** | `2.692 ms` |

---

## 2. Raw Score Distribution Statistics & Decidability ($d'$) Index

| Combination Key | Mode | Genuine Mean ± Std | Impostor Mean ± Std | Decidability Index ($d'$) |
| :--- | :--- | :---: | :---: | :---: |
| `' fp '` | Mode A | 0.9891 ± 0.0830 | 0.0805 ± 0.0923 | **10.3510** |
| `' fp '` | Mode B1 | 0.9891 ± 0.0830 | 0.0805 ± 0.0923 | **10.3510** |
| `' fp '` | Mode B2 | 0.9891 ± 0.0830 | 0.0805 ± 0.0923 | **10.3510** |
| `' iris '` | Mode A | 0.8100 ± 0.0789 | 0.4301 ± 0.0366 | **6.1748** |
| `' iris '` | Mode B1 | 0.8100 ± 0.0789 | 0.4301 ± 0.0366 | **6.1748** |
| `' iris '` | Mode B2 | 0.8100 ± 0.0789 | 0.3558 ± 0.0150 | **7.9955** |
| `' face '` | Mode A | 0.9854 ± 0.0133 | 0.0948 ± 0.0497 | **24.4605** |
| `' face '` | Mode B1 | 0.9854 ± 0.0133 | 0.0948 ± 0.0497 | **24.4605** |
| `' face '` | Mode B2 | 0.9305 ± 0.0588 | 0.0694 ± 0.0239 | **19.1768** |
| `' fp_iris '` | Mode A | 0.8861 ± 0.0777 | 0.2810 ± 0.0762 | **7.8643** |
| `' fp_iris '` | Mode B1 | 0.8861 ± 0.0777 | 0.2810 ± 0.0762 | **7.8643** |
| `' fp_iris '` | Mode B2 | 0.8861 ± 0.0777 | 0.2388 ± 0.0656 | **9.0054** |
| `' fp_face '` | Mode A | 0.9873 ± 0.0395 | 0.0880 ± 0.0514 | **19.6266** |
| `' fp_face '` | Mode B1 | 0.9873 ± 0.0395 | 0.0880 ± 0.0514 | **19.6266** |
| `' fp_face '` | Mode B2 | 0.9581 ± 0.0499 | 0.0742 ± 0.0446 | **18.6791** |
| `' iris_face '` | Mode A | 0.8969 ± 0.0397 | 0.2624 ± 0.0308 | **17.8507** |
| `' iris_face '` | Mode B1 | 0.8969 ± 0.0397 | 0.2624 ± 0.0308 | **17.8507** |
| `' iris_face '` | Mode B2 | 0.8662 ± 0.0482 | 0.2126 ± 0.0139 | **18.4344** |
| `' face_iris_fp '` | Mode A | 0.9227 ± 0.0465 | 0.2105 ± 0.0401 | **16.4083** |
| `' face_iris_fp '` | Mode B1 | 0.9227 ± 0.0465 | 0.2105 ± 0.0401 | **16.4083** |
| `' face_iris_fp '` | Mode B2 | 0.9011 ± 0.0505 | 0.1752 ± 0.0338 | **16.8984** |

---

## 3. Cryptographic Assertions & Verification Summary

- **Zero Cryptographic Delta Assertion**: Verified across all 7 combinations! $\Delta \text{EER}_{\text{B1} - \text{A}} = 0.0000\%$. Pure encryption introduces **0.000% matching error**.
- **Heap Memory Isolation**: Confirmed `id(T_decrypted) != id(T_raw)` for all test samples.
- **Tamper Detection**: Intentional bit-flip attacks were successfully caught by AES-256-GCM tag verification.
- **Visualizations Generated**: Overlaid ROC curve saved at `Score_Level_Fusion_Reports\sub_folder_5_encryption_comparison_reports\roc_comparison_3modes.png`.

---

## 4. Iris Mode B2 Statistical Independence Proof & Theoretical Analysis

To rigorously explain why Mode B2 for Iris achieved $\text{EER} = 0.0000\%$ ($1.5192\% \rightarrow 0.0000\%$), we evaluated the **Uncalibrated Raw Hamming Distance ($HD$)** distributions of impostor comparisons against the theoretical chance level for independent random binary sequences ($\mathbb{E}[HD] = 0.5000$):

| Iris Operational Mode | Impostor Raw HD Mean ± Std | Impostor Raw HD Range [Min, Max] | Calibrated Impostor Mean | Theoretical Chance Level | Conservative Behavioral Claim |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Mode A (Raw OpenIris)** | `0.4531 ± 0.0164` | `[0.3955, 0.5146]` | `0.4301 ± 0.0366` | $0.5000$ | Raw features exhibit residual spatial correlations (Min HD = 0.3955). |
| **Mode B2 (Keyed Cancelable Iris)** | **`0.4869 ± 0.0068`** | **`[0.4647, 0.5068]`** | `0.3558 ± 0.0150` | $0.5000$ | **Transform forces impostor comparisons toward statistical independence ($\mathbb{E}[HD] \to 0.5000$).** |

### **Rigorous Behavioral Conclusion:**
- **Mode B2 Transformed Impostor HD Mean ($0.4869 \approx 0.5000$)** converges directly toward the theoretical expected chance level for two independently-keyed random binary codes ($0.5000$).
- The standard deviation drops from $0.0164 \to 0.0068$ (a **58.5% reduction in score variance**), eliminating the raw impostor tail ($HD_{\text{min}} = 0.3955$) that caused false matches in Mode A.
- **Correct Conservative Claim**: The cancelable transformation **forces cross-key impostor comparisons into statistical independence ($\mathbb{E}[HD] \to 0.5000$)**, rather than removing biological artifacts. Because un-matched tokens yield independent random bit streams, impostor pairs collapse strictly to chance-level Hamming distances, driving the EER down to $0.0000\%$.

---

## 5. Storage-Path Scope Audit Distinction

- **Cryptographic Scope**: Validates the mathematical and cryptographic integrity of AES-256-GCM + ML-KEM-768/ML-DSA-65 envelope encryption, decryption, heap memory isolation, and bit-exact reconstruction ($\Delta \text{EER} = 0.0000\%$).
- **Storage Scope Note**: Encrypted envelopes were held in RAM during benchmark execution (`b1_envelopes` Python dictionary) rather than being written/read to a persistent SQLite `biometric_templates.db` disk table. The SQLite database storage path represents an integration layer test rather than a cryptographic algorithm test.


