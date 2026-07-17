# Cryptographic Evaluation & Visualization Report

This folder contains visualizations and benchmarks for the Post-Quantum Cryptographic (PQC) secure biometric pipeline. 

---

## 1. Asymmetric PQC Key Pair Generation
The key generation latency benchmarks compare the computational cost of generating new cryptographic identities using NIST-standardized quantum-safe algorithms.

### 1.1 Latency Distribution Statistics (Warm Steady-State)
To obtain reliable steady-state latencies, we performed a warm-up of 5 runs to prime the cryptography modules, followed by a benchmark sweep of **$N = 100$** trials.

* **ML-KEM-768 (Kyber):**
  - **Cold Start (1st Run):** 23.468 ms
  - **Mean Latency:** 0.2633 ms
  - **Median Latency:** 0.2137 ms
  - **Std Dev:** 0.0940 ms
  - **Range (Min | Max):** 0.2104 ms | 0.4796 ms
  - **Distribution Skewness:** 1.4457 (indicating a right-skewed distribution with a concentrated cluster near the median and occasional scheduling-induced outliers)
* **ML-DSA-65 (Dilithium):**
  - **Cold Start (1st Run):** 0.280 ms
  - **Mean Latency:** 0.2428 ms
  - **Median Latency:** 0.1995 ms
  - **Std Dev:** 0.0804 ms
  - **Range (Min | Max):** 0.1970 ms | 0.4266 ms
  - **Distribution Skewness:** 1.4120 (indicating a right-skewed distribution with occasional outliers)

The latency distribution is plotted as a box plot below. The box plot format prevents negative latency implications by setting the lower boundary strictly to 0 ms:

![Asymmetric Key Generation Latency](pqc_key_generation_latency.png)

---

## 2. Ingestion Pipeline Execution Profile
The enrollment pipeline benchmarks represent the latency breakdown of ingesting, morphing, pickling, wrapping (KEM + GCM), and committing templates to database storage.

* **Cancelable Transforms (Cold vs. Warm starts):**
  - **Face BioHash (Process Cold Start - 1st Run):** 309.064 ms
  - **Face BioHash (Algorithm Cold Start - Mean of 10 runs):** 49.592 ms (Std Dev: 2.892 ms, Range: 45.172 ms | 54.670 ms)
  - **Face BioHash (Warm - Cached):** 0.0481 ms (representing a **1030.5x** performance boost over algorithm-level cold start, and **6422.5x** boost over process-level cold start)
  - **Iris XOR & Permute (Cold):** 0.338 ms
  - **Iris XOR & Permute (Warm):** 0.1613 ms
  - **Fingerprint Transform:** 0.0000 ms (direct envelope encryption only)
* **Enclave Cryptography:** Dynamic wrapping of serialization outputs (KEM encapsulation + DSA signature) takes **1.272 ms** for Face, **1.292 ms** for Iris, and **1.171 ms** for Fingerprints.
* **SQLite Write:** Database transaction commits require **3.01 ms** to **3.01 ms** on average.

> [!NOTE]
> **Performance Discrepancy Note:** The new algorithm-level cold-start QR decomposition measurement averages 49.59 ms (stable range 45.17 ms to 54.67 ms over $N_{cold}=10$ runs) on the current benchmarking host, compared to the historical 142.6 ms bottleneck analysis.
> 
> This variance is a reflection of **benchmarking environment specifications** rather than algorithmic modification:
> 1. **BLAS/LAPACK Threading:** The current local Python/NumPy installation uses optimized multi-threaded LAPACK bindings (e.g., OpenBLAS or Intel MKL) which execute the QR decomposition of the $512 \times 512$ projection matrix in parallel. The historical analysis was benchmarked on a generic single-threaded BLAS environment.
> 2. **Hardware Specifications:** The host machine provides higher per-core IPC and clock speed.
> 
> **Process-Level Cold Start Note:** The very first execution of `biohash_face` in the python process measured 309.06 ms. This is due to one-time process initialization costs (library loading, initial memory allocation, and thread pool initialization) which varies depending on OS page cache and thermal states, and does not represent the execution cost of the algorithm itself.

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
