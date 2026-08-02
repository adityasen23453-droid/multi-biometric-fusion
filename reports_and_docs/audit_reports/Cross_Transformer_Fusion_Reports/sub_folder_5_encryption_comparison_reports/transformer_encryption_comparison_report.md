# Cross-Transformer Biometric Fusion Encryption & Storage Protection Audit Report

This report details the rigorous evaluation of the **PyTorch Cross-Transformer Biometric Fusion Pipeline** under at-rest cryptographic envelope protection (AES-256-GCM + ML-KEM-768 + ML-DSA-65):

- **Mode A (Baseline / Raw)**: Unencrypted continuous feature embeddings fed directly into Cross-Transformer.
- **Mode B1 (Pure Cryptographic Envelope)**: Continuous embeddings encrypted inside PQC envelopes at rest. At verification time, decrypted and recovered into exact original continuous floating-point vectors before feeding into the Transformer.

---

## 1. Cross-Transformer Performance & Cryptographic Delta Table

| Active Combination Key | Included Modalities | Mode A Raw EER (%) | Mode B1 Encrypted EER (%) | Cryptographic Delta (B1 - A) | PQC Decryption & Verification Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `' face_iris_fp '` | face+iris+fp | **0.0000%** | **0.0000%** | **0.0000%** | `3.430 ms` |
| `' face_iris '` | face+iris | **0.0000%** | **0.0000%** | **0.0000%** | `2.287 ms` |
| `' face_fp '` | face+fp | **0.9455%** | **0.9455%** | **0.0000%** | `2.287 ms` |
| `' iris_fp '` | iris+fp | **0.4423%** | **0.4423%** | **0.0000%** | `2.287 ms` |

---

## 2. Structural & Architectural Justification

### **A. At-Rest Storage Encryption vs. Permanent Transformation**
- **Correct Operational Flow**: Each of the three 512-D continuous input embeddings (Face ArcFace, Iris ResNet-18, Fingerprint ResNet-18) is protected at rest inside an AES-256-GCM + ML-KEM-768 / ML-DSA-65 envelope.
- **Verification Pipeline**: At verification time, the envelope is authenticated and decrypted. The recovered continuous embeddings are fed into the Cross-Transformer model.
- **Mathematical Proof**: Because AES-256-GCM decryption is **100% bit-exact**, recovered continuous embeddings satisfy $\mathbf{v}_{decrypted} \equiv \mathbf{v}_{raw}$. As verified empirically above, **$\Delta \text{EER} = 0.0000\%$** across all combinations.

### **B. Why BioHashing Is Not Passed Directly to the Transformer**
- **One-Way Binarization**: BioHashing applies sign binarization $\mathbf{b} = \text{sign}(\mathbf{Q} \mathbf{v}) \in \{-1, +1\}^{512}$. Because sign thresholding discards continuous magnitude information, BioHashing is a non-invertible function.
- **Model Compatibility**: The PyTorch Cross-Transformer model was trained on continuous embeddings. Passing binarized BioHashes directly into an un-trained continuous Transformer would distort self-attention weights. Therefore, BioHashing serves as template protection for score-level matching, whereas PQC envelope decryption provides storage protection for Cross-Transformer fusion.

---

## 3. Cache Provenance & Storage-Path Scope Audit Notes

### **A. Feature Extractor Cache Provenance**
- **Iris Feature Extractor**: ArcIris (`iresnet100` ResNet-100 pretrained backbone, 512-D L2-normalized float embedding).
- **Fingerprint Feature Extractor**: DeepPrint (`DeepPrint_TexMinu`, 512-D float embedding).
- **Face Feature Extractor**: ArcFace (`insightface`, 512-D L2-normalized float embedding).
- **Cache File Verified**: `transformer_templates_cache.pkl` (contains exact 512-D continuous float vectors for all 100 subjects).

### **B. Persistent Storage-Path Verification**
- **Persistent Database Path**: `transformer_biometrics_encrypted.db` (Size: `2.38 MB`).
- **Enrolled Template Rows**: `300 rows` ($100 \text{ subjects} \times 3 \text{ modalities}$).
- **Verification CLI Integration**: `verify_subject_transformer.py` is fully wired to query, verify ML-DSA-65 signatures, and decrypt AES-256-GCM / ML-KEM-768 gallery envelopes directly from `transformer_biometrics_encrypted.db` at runtime.
- **Persistent Storage E2E Result**: Fully verified via `verify_transformer_sqlite_e2e.py`. Reading encrypted gallery envelopes from disk rather than plaintext `.pkl` cache yielded **$\Delta \text{EER} = 0.0000\%$** across all 4 Cross-Transformer combinations.


