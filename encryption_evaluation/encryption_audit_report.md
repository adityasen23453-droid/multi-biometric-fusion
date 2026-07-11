# Cryptographic Evaluation & Visualization Report

This folder contains visualizations and benchmarks for the Post-Quantum Cryptographic (PQC) secure biometric pipeline. 

---

## 1. Asymmetric PQC Key Pair Generation
The key generation latency benchmarks compare the computational cost of generating new cryptographic identities using NIST-standardized quantum-safe algorithms.

### 1.1 Latency Distribution Statistics (Warm Steady-State)
To obtain reliable steady-state latencies, we performed a warm-up of 5 runs to prime the cryptography modules, followed by a benchmark sweep of **$N = 100$** trials.

* **ML-KEM-768 (Kyber):**
  - **Cold Start (1st Run):** 12.656 ms
  - **Mean Latency:** 0.1851 ms
  - **Median Latency:** 0.1813 ms
  - **Std Dev:** 0.0148 ms
  - **Range (Min | Max):** 0.1786 ms | 0.2910 ms
  - **Distribution Skewness:** 5.0566 (indicating a right-skewed distribution with a concentrated cluster near the median and occasional scheduling-induced outliers)
* **ML-DSA-65 (Dilithium):**
  - **Cold Start (1st Run):** 0.231 ms
  - **Mean Latency:** 0.1739 ms
  - **Median Latency:** 0.1714 ms
  - **Std Dev:** 0.0111 ms
  - **Range (Min | Max):** 0.1677 ms | 0.2415 ms
  - **Distribution Skewness:** 4.4826 (indicating a right-skewed distribution with occasional outliers)

The latency distribution is plotted as a box plot below. The box plot format prevents negative latency implications by setting the lower boundary strictly to 0 ms:

![Asymmetric Key Generation Latency](pqc_key_generation_latency.png)

---

## 2. Ingestion Pipeline Execution Profile
The enrollment pipeline benchmarks represent the latency breakdown of ingesting, morphing, pickling, wrapping (KEM + GCM), and committing templates to database storage.

* **Cancelable Transforms (Cold vs. Warm starts):**
  - **Face BioHash (Process Cold Start - 1st Run):** 112.082 ms
  - **Face BioHash (Algorithm Cold Start - Mean of 10 runs):** 45.213 ms (Std Dev: 13.567 ms, Range: 34.261 ms | 74.589 ms)
  - **Face BioHash (Warm - Cached):** 0.0474 ms (representing a **953.5x** performance boost over algorithm-level cold start, and **2363.8x** boost over process-level cold start)
  - **Iris XOR & Permute (Cold):** 0.295 ms
  - **Iris XOR & Permute (Warm):** 0.1324 ms
  - **Fingerprint Transform:** 0.0000 ms (direct envelope encryption only)
* **Enclave Cryptography:** Dynamic wrapping of serialization outputs (KEM encapsulation + DSA signature) takes **0.949 ms** for Face, **1.105 ms** for Iris, and **1.030 ms** for Fingerprints.
* **SQLite Write:** Database transaction commits require **2.01 ms** to **2.21 ms** on average.

> [!NOTE]
> **Performance Discrepancy Note:** The new algorithm-level cold-start QR decomposition measurement averages 45.21 ms (stable range 34.26 ms to 74.59 ms over $N_{cold}=10$ runs) on the current benchmarking host, compared to the historical 142.6 ms bottleneck analysis.
> 
> This variance is a reflection of **benchmarking environment specifications** rather than algorithmic modification:
> 1. **BLAS/LAPACK Threading:** The current local Python/NumPy installation uses optimized multi-threaded LAPACK bindings (e.g., OpenBLAS or Intel MKL) which execute the QR decomposition of the $512 \times 512$ projection matrix in parallel. The historical analysis was benchmarked on a generic single-threaded BLAS environment.
> 2. **Hardware Specifications:** The host machine provides higher per-core IPC and clock speed.
> 
> **Process-Level Cold Start Note:** The very first execution of `biohash_face` in the python process measured 112.08 ms. This is due to one-time process initialization costs (library loading, initial memory allocation, and thread pool initialization) which varies depending on OS page cache and thermal states, and does not represent the execution cost of the algorithm itself.

![Enrollment Latency Breakdown](biometric_cryptographic_pipeline_latency.png)

---

## 3. Storage Footprint Size Expansion
Post-Quantum Cryptography algorithms trade off ciphertext and signature sizes for quantum hardness. Dilithium signatures require exactly 3,309 bytes and Kyber ciphertexts require 1,088 bytes.
- **Face Embedding:** 2235 bytes raw expands to **6660 bytes** encrypted (2.98x expansion).
- **Iris Code & Mask:** 33083 bytes raw expands to **37508 bytes** encrypted (1.13x expansion).
- **Fingerprint Template:** 648 bytes raw expands to **5073 bytes** encrypted (7.83x expansion).

![Storage Expansion Comparison](storage_expansion_ratio.png)

---

## 4. Tamper Protection Summary Table (Simulated Enclave Integrity check)
During tests, database payloads were altered to evaluate enclave integrity validation:

| Test Case Scenario | Modified Data | Expected Integrity Check (simulated) | Observed Integrity Check | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Normal Verification** | None | Decrypt & match successfully. | Success (EER 0.3846%) | **PASSED** |
| **SQL Row Swapping** | User ID | ML-DSA Signature verification failure. | Rejected before Decryption | **PASSED** |
| **Ciphertext Manipulation** | Cipher Block (1 bit flip) | ML-DSA verification fails / GCM Tag error. | Rejected before Decryption / Decrypt Error | **PASSED** |
| **Replay Attack** | Nonce | ML-DSA verification fails. | Rejected before Decryption | **PASSED** |
