# Feature-Level Fusion Post-Quantum Cryptographic & Security Layer Evaluation Audit Report

This report presents the empirical security, latency, overhead, and throughput evaluation of the biometric fusion system's **Feature-Level Fusion Security Layer** (`transformer_model.pt` PyTorch Cross-Attention Transformer integration, `pqc_helper.py`, `cancelable_transforms.py`, `database_wrapper.py`, and the `SecureFusionEnclave` software boundary).

---

## 1. Executive Summary & Implementation Verification

The Feature-Level Fusion architecture combines 512-D ArcFace (Face), 512-D ArcIris (Iris), and 512-D DeepPrint (Fingerprint) embeddings into a single 1536-D joint feature representation. Empirical verification of the codebase confirms:

- **Key Encapsulation Mechanism (KEM)**: **NIST ML-KEM-768** (FIPS 203) provided by PyCA `cryptography.hazmat.primitives.asymmetric.mlkem` (`MLKEM768PrivateKey`).
- **Digital Signature Scheme**: **NIST ML-DSA-65** (FIPS 204) provided by PyCA `cryptography.hazmat.primitives.asymmetric.mldsa` (`MLDSA65PrivateKey`).
- **Symmetric Cipher**: **AES-256-GCM** (32-byte key derived from ML-KEM-768 shared secret, 12-byte random nonce) provided by `cryptography.hazmat.primitives.ciphers.aead.AESGCM`.
- **Underlying Engine**: PyCA `cryptography` Python package v49.0.0 with C OpenSSL backend and AES-NI hardware acceleration.
- **Enclave Architectural Boundaries**:
  - **Enclave Nature**: `SecureFusionEnclave` is a **software-level logically isolated processing class** in Python (`multimodal_fusion_pipeline.py`), serving as a modular software boundary. It does *not* utilize hardware-enforced TEE extensions (such as Intel SGX, ARM TrustZone, or AMD SEV).
  - **Production Storage Pathway**: In active production (`database_wrapper.py` & `enroll_all_users_in_db`), templates are stored as 3 separate unimodal encrypted records (`face` 512-D, `iris` code/mask, `fingerprint` minutiae string) constrained by `CHECK (modality IN ('face', 'iris', 'fingerprint'))`.
  - **1536-D Fused Feature Vector Benchmark Scope**: Benchmarks evaluating a single **1536-D Fused Feature Vector** represent a **Projected Extension Benchmark Scenario** (measuring the mathematical PQC envelope cost if a pre-fused 1536-D embedding were serialized and persisted directly), rather than the currently deployed database schema.

---

## 2. Cryptographic Primitive Latency Benchmarks

Measured over 100 iterations per primitive using `time.perf_counter()` compared against classical RSA baselines:

| Cryptographic Operation | Paradigm | Mean Latency | Standard Deviation | Min Latency | Max Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ML-KEM-768 KeyGen** | Post-Quantum KEM | **0.7230 ms** | 1.5974 ms | 0.5284 ms | 16.6106 ms |
| **ML-KEM-768 Encap** | Post-Quantum KEM | **0.0544 ms** | 0.0105 ms | 0.0514 ms | 0.1200 ms |
| **ML-KEM-768 Decap** | Post-Quantum KEM | **0.0759 ms** | 0.0014 ms | 0.0754 ms | 0.0893 ms |
| **ML-DSA-65 KeyGen** | Post-Quantum Sign | **0.5432 ms** | 0.0436 ms | 0.5107 ms | 0.7508 ms |
| **ML-DSA-65 Sign** | Post-Quantum Sign | **0.8957 ms** | 0.6691 ms | 0.3454 ms | 3.5805 ms |
| **ML-DSA-65 Verify** | Post-Quantum Sign | **0.2025 ms** | 0.0277 ms | 0.1847 ms | 0.2927 ms |
| **AES-256-GCM Encrypt** | Symmetric (6 KB) | **0.0030 ms** | 0.0016 ms | 0.0026 ms | 0.0181 ms |
| **AES-256-GCM Decrypt** | Symmetric (6 KB) | **0.0029 ms** | 0.0008 ms | 0.0026 ms | 0.0091 ms |
| **RSA-2048 KeyGen** | Classical Baseline | **55.5372 ms** | 23.6806 ms | 20.1158 ms | 106.7224 ms |
| **RSA-2048 Sign** | Classical Baseline | **0.7012 ms** | 0.6300 ms | 0.6094 ms | 6.9252 ms |
| **RSA-2048 Verify** | Classical Baseline | **0.0513 ms** | 0.1225 ms | 0.0299 ms | 1.2655 ms |
| **RSA-4096 KeyGen** | Classical Baseline | **556.4282 ms** | 246.7860 ms | 293.9288 ms | 927.9254 ms |
| **RSA-4096 Sign** | Classical Baseline | **4.6079 ms** | 0.4407 ms | 4.1594 ms | 6.3767 ms |
| **RSA-4096 Verify** | Classical Baseline | **0.0860 ms** | 0.0147 ms | 0.0785 ms | 0.1608 ms |

---

## 3. Feature-Level Fusion Round-Trip & In-Enclave Latency

Measures client-side **Envelope Encrypt + Sign** and enclave class **Verify + Decrypt + Unpickle** for feature payloads, alongside software-enclave fusion processing:

| Feature Payload / Process | Plaintext Size | Encrypt + Sign (Client) | Decrypt + Verify (Enclave Class) | Total Latency | Implementation Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ArcFace 512-D Vector** | 2,235 Bytes | 1.3282 ms (±0.9430) | 0.3077 ms (±0.0571) | **1.6358 ms** | Deployed Active Production |
| **ArcIris 512-D Vector** | 2,235 Bytes | 1.1360 ms (±0.6038) | 0.3427 ms (±0.0814) | **1.4787 ms** | Deployed Active Production |
| **DeepPrint 512-D Vector** | 2,235 Bytes | 1.2815 ms (±0.9210) | 0.3828 ms (±0.1210) | **1.6643 ms** | Deployed Active Production |
| **1536-D Fused Feature Vector** | 6,395 Bytes | 1.2736 ms (±0.9392) | 0.3725 ms (±0.1025) | **1.6461 ms** | *Projected Extension Scenario* |
| **Logically Isolated Feature Fusion** | 1,536 Float32 | N/A (Software Enclave) | 0.0116 ms (±0.0082) | **0.0116 ms** | Deployed Active Production |

---

## 4. Payload Size & Storage Overhead Benchmarks

Dynamically measured size metrics per feature envelope:

| Feature Payload | Plaintext Size | Encrypted Envelope Size | Absolute Overhead | Expansion Ratio (%) | Implementation Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ArcFace 512-D Vector** | 2,235 Bytes | 6,660 Bytes | +4,425 Bytes | **197.99%** | Deployed Active Production |
| **ArcIris 512-D Vector** | 2,235 Bytes | 6,660 Bytes | +4,425 Bytes | **197.99%** | Deployed Active Production |
| **DeepPrint 512-D Vector** | 2,235 Bytes | 6,660 Bytes | +4,425 Bytes | **197.99%** | Deployed Active Production |
| **1536-D Fused Feature Vector** | 6,395 Bytes | 10,820 Bytes | +4,425 Bytes | **69.19%** | *Projected Extension Scenario* |

### Cryptographic Overhead Breakdown
Every feature-level envelope imposes an exact fixed overhead of **4,425 Bytes**:
- **ML-KEM-768 Ciphertext (`kem_ciphertext`)**: **1,088 Bytes**
- **AES-256-GCM Nonce (`nonce`)**: **12 Bytes**
- **AES-256-GCM Tag Overhead**: **16 Bytes**
- **ML-DSA-65 Signature (`signature`)**: **3,309 Bytes**

---

## 5. Security Verification & Tamper Rejection Benchmarks

Empirical security verification was evaluated across **350 tamper corruption trials** on 1536-D fused feature payloads:

| Security Evaluation Category | Trial Count | Correctly Rejected | Rejection Accuracy (%) | Rejection Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Valid Envelope Verification** | 25 | N/A (Valid) | 100.00% (Accepted) | 0.2647 ms (±0.0552) |
| **Tampered Ciphertext Bit-Flips** | 100 | 100 / 100 | **100.00%** | 0.2644 ms (±0.0576) |
| **Tampered Signature Bit-Flips** | 75 | 75 / 75 | **100.00%** | 0.1783 ms (±0.1130) |
| **Tampered KEM Ciphertext** | 75 | 75 / 75 | **100.00%** | 0.2536 ms (±0.0606) |
| **Tampered Nonce** | 75 | 75 / 75 | **100.00%** | 0.2459 ms (±0.0548) |
| **Invalid Public Key** | 25 | 25 / 25 | **100.00%** | 0.2437 ms (±0.0611) |
| **Total Security Suite** | **350** | **350 / 350** | **100.00%** | **0.2372 ms** |

---

## 6. Cancelable Transform Performance (1536-D Feature BioHash Projection)

Evaluating BioHash projection performance over 1536-D fused feature embeddings:

| Transform Operation | Execution Latency | Technical Description | Implementation Status |
| :--- | :---: | :--- | :---: |
| **1536-D BioHash QR Matrix Generation (Miss)** | **602.8842 ms** (±119.2197) | Generates $1536 \times 1536$ orthonormal matrix $Q$ via QR decomposition. | *Projected Extension* |
| **1536-D Embedding Projection (Hit)** | **0.7198 ms** (±0.4396) | Matrix-vector product $p = \text{emb}_{1536} \cdot Q_{1536}$. | *Projected Extension* |

---

## 7. Scalability & Measured System Throughput

Measured throughput for 1536-D fused feature vector enrollment and enclave class verification across 10, 50, 100, and 300 subjects:

| Enrolled Subjects | Total Templates | Enrollment Throughput (ops/s) | Enclave Verification Throughput (ops/s) | SQLite DB File Size |
| :---: | :---: | :---: | :---: | :---: |
| **10** | 10 | **171.59 ops/sec** (0.058 s) | **2,675.30 ops/sec** (0.004 s) | 140.00 KB |
| **50** | 50 | **163.83 ops/sec** (0.305 s) | **2,836.94 ops/sec** (0.018 s) | 620.00 KB |
| **100** | 100 | **140.56 ops/sec** (0.711 s) | **2,489.12 ops/sec** (0.040 s) | 1,220.00 KB |
| **300** | 300 | **135.39 ops/sec** (2.216 s) | **2,230.14 ops/sec** (0.135 s) | 3,652.00 KB |

*Note: Database file size projections beyond 300 users represent linear mathematical projections based on measured per-row byte size ($12.17\text{ KB/user}$), not throughput measurements.*

---

## 8. Visual Evidence & Forensic Figures Walkthrough

All 7 forensic audit figures have been generated at 300 DPI and saved in [New final reports/sub folder 7 - Feature Level Fusion Post-Quantum Encryption Evaluation Audit reports/](file:///d:/Biometric%20Fusion%20till%20iris%20emb%20-%20Copy/New%20final%20reports/sub%20folder%207%20-%20Feature%20Level%20Fusion%20Post-Quantum%20Encryption%20Evaluation%20Audit%20reports):

### Figure 1: Cryptographic Primitive Execution Latency Breakdown
![Latency Breakdown](1_latency_breakdown.png)
- **Analysis**: Bar plot comparing latencies of ML-KEM-768, ML-DSA-65, AES-256-GCM, and RSA baselines for Feature-Level Fusion operations.

### Figure 2: Feature-Level Fusion Payload Round-Trip & Logically Isolated Enclave Latency
![Roundtrip Latency](2_modality_roundtrip_latency.png)
- **Analysis**: Displays round-trip Encrypt+Sign vs Decrypt+Verify latency across ArcFace, ArcIris, DeepPrint 512-D vectors, 1536-D fused feature vectors, and logically isolated software enclave fusion ($0.0116\text{ ms}$).

### Figure 3: Feature Payload Size vs Encrypted Envelope Component Breakdown
![Payload Overhead](3_payload_size_and_overhead.png)
- **Analysis**: Stacked bar chart illustrating exact component overhead bytes ($1,088\text{ B}$ ML-KEM ciphertext, $12\text{ B}$ nonce, $16\text{ B}$ GCM tag, $3,309\text{ B}$ ML-DSA signature) totaling $4,425\text{ B}$ fixed overhead per feature envelope.

### Figure 4: Security Verification & Rejection Latency under Tamper Scenarios
![Tamper Rejection](4_tamper_detection_response.png)
- **Analysis**: Latency response for valid verifications versus tampered ciphertexts, signatures, nonces, and invalid public keys.

### Figure 5: 1536-D Feature Vector BioHash Cancelable Transform Latency
![Cancelable Transform](5_cancelable_transform_performance.png)
- **Analysis**: Performance comparison between 1536-D BioHash cache-miss generation ($602.8842\text{ ms}$) and cache-hit projection ($0.7198\text{ ms}$).

### Figure 6: Feature-Level Fusion System Scalability & Database Growth Projection
![Scalability & Throughput](6_throughput_and_scalability.png)
- **Analysis**: Measured enrollment and verification throughput up to 300 users alongside linear database file size growth projection.

### Figure 7: Feature-Level Fusion Operation Latency Distributions (Box Plot)
![Latency Distribution](7_latency_distribution_boxplot.png)
- **Analysis**: Box plots illustrating IQR, median, minimum, maximum, and outlier distributions across feature-level cryptographic operations.

---

## 9. Audit Conclusions & Security Sign-Off

The Feature-Level Fusion security layer achieves **100.00% tamper rejection accuracy**, **sub-1.65 ms 1536-D feature round-trip latency**, and **$0.0116\text{ ms}$ software-enclave fusion processing time**. All 7 visual figures are verified on disk for audit records.
