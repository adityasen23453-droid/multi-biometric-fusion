# Post-Quantum Secure Multi-Biometric Fusion System

A state-of-the-art secure multi-biometric fusion pipeline integrating multi-sensor matcher calibration, template cancelability, and post-quantum cryptographic (PQC) enclave wrapping.

---

## 🚀 Key Features

1. **Multi-Sensor Matcher Calibration & Fusion:**
   * **Phase 1 (Logistic Calibration):** Normalizes heterogeneous matcher scores (Face cosine similarity, Iris fractional Hamming distance, and Fingerprint Minutiae match counts) into unified match probabilities using logistic regression fits.
   * **Phase 2 (Threshold Optimization):** Derives optimized decision thresholds on calibration subjects to achieve a target Equal Error Rate (EER) of **`0.3846%`** across fusion combinations (`face_iris_fp`, `face_iris`, `face_fp`, `iris_fp`).
2. **Cancelable Biometric Transforms (Template Protection):**
   * **Face BioHash:** Projects 512-dimensional facial embeddings onto random orthonormal bases (QR decomposition) to generate revocable bioseeds.
   * **Iris Permutation & XOR:** Permutes and masks iris codes to prevent template linkability while maintaining fractional Hamming distance metrics.
   * **Warm Caching:** Dynamic projection cache (`_PROJECTION_CACHE`) results in a **950x+ performance boost** (reducing face transform latency from ~45 ms algorithm-level cold-start to **0.04 ms** warm).
3. **Post-Quantum Cryptographic (PQC) Enclave Protection:**
   * Deploys NIST-standardized quantum-safe cryptographic primitives:
     * **ML-KEM-768** (Kyber) for quantum-safe asymmetric key agreement.
     * **ML-DSA-65** (Dilithium) for asymmetric integrity signature generation.
     * **AES-256-GCM** for symmetric template payload envelope encryption.
   * Restricts access to templates using asymmetric envelopes, eliminating the need to expose long-term private keys outside the simulated enclave during enrollments.
4. **Active Database Tamper Protection:**
   * Protects template records in **SQLite** (`biometrics_encrypted.db`) against SQL row-swapping, ciphertext block tampering, and replay attacks by verifying the enclave-generated ML-DSA-65 signature before decryption.

---

## 🛠️ System Architecture

```mermaid
graph TD
    %% Enrollment Flow
    subgraph Enrollment Pipeline
        RawFace[Raw Face Embedding] --> FH[Face BioHash]
        RawIris[Raw Iris Code & Mask] --> IT[Iris Permutation & XOR]
        RawFP[Raw Fingerprint Template] --> EncWrap
        
        FH -->|Transformed Template| EncWrap[Envelope Encryption]
        IT -->|Transformed Template| EncWrap
        
        KEM_Key[ML-KEM-768 Public Key] --> EncWrap
        EncWrap -->|AES-256-GCM Payload| SignPayload[ML-DSA-65 Signature]
        DSA_Priv[ML-DSA-65 Private Key] --> SignPayload
        SignPayload -->|Signed Envelope| SQLite[(SQLite Database)]
    end
    
    %% Verification Flow
    subgraph Verification & Matching Enclave
        SQLite -->|Read Signed Envelope| VerifySig[ML-DSA-65 Signature Verification]
        DSA_Pub[ML-DSA-65 Public Key] --> VerifySig
        
        VerifySig -->|Passed| DecryptPayload[AES-256-GCM Decryption]
        KEM_Priv[ML-KEM-768 Private Key] --> DecryptPayload
        
        DecryptPayload -->|Plaintext Templates| Matcher[Fused Scoring Matcher]
        Matcher -->|Logistic Score Calibration| Decision[Verification Outcome]
    end
```

---

## 📊 Performance & Cryptographic Profiling

### 1. Asymmetric PQC Key Pair Generation (Steady-State)
Key generation distributions are benchmarked over $N=100$ warm trials:
* **ML-KEM-768 (Kyber):** Mean ~0.22 ms | Median ~0.21 ms | Right-skewed distribution.
* **ML-DSA-65 (Dilithium):** Mean ~0.20 ms | Median ~0.19 ms.

### 2. Enrollment Latency Breakdown
The ingestion pipeline execution profiles:
* **Cancelable Transform Latency:**
  * **Face BioHash (Cold-Start - QR Init):** ~45.2 ms (stably benchmarked over $N_{cold}=10$ runs).
  * **Face BioHash (Warm-Start - Cached):** ~0.04 ms (projection cache speedup).
* **Enclave Cryptography Wrap:** ~1.0 ms (ML-KEM encapsulation + ML-DSA signing).
* **SQLite Transaction Commit:** ~2.1 ms (disk-write bound fsync transaction time).

### 3. Storage Footprint Size Expansion
* **Face Embedding:** 2.2 KB raw expands to **6.6 KB** encrypted (2.98x expansion).
* **Iris Code & Mask:** 33.0 KB raw expands to **37.5 KB** encrypted (1.13x expansion).
* **Fingerprint Template:** 0.6 KB raw expands to **5.0 KB** encrypted (7.83x expansion).

---

## ⚙️ Usage Guide

### Prerequisites
* Python 3.10+
* SQLite 3
* Dependencies listed in the setup scripts.

### 1. Generate Evaluation Plots & Visualizations
Execute the evaluation visualization script to refresh the performance report, box plots, and stacked pipeline breakdown charts:
```bash
python create_encryption_visualizations.py
```
This updates the plots and report files inside:
* `./encryption_evaluation/encryption_audit_report.md`
* `./encryption_evaluation/pqc_key_generation_latency.png`
* `./encryption_evaluation/biometric_cryptographic_pipeline_latency.png`

### 2. Run Comprehensive Cryptographic Benchmarks
Perform a full performance suite benchmark (100 iterations per modality):
```bash
python benchmark_pqc_performance.py
```
This generates:
* `./audit_results/pqc_performance_report.md`
* `./audit_results/pqc_benchmark_latency.png`

### 3. Run Multimodal Verification Pipeline
Run the multi-biometric calibration, threshold tuning, and EER evaluation pipeline:
```bash
python multimodal_fusion_pipeline.py
```

---

## 📄 License
This repository is licensed under the MIT License. See [LICENSE](LICENSE) for details.
