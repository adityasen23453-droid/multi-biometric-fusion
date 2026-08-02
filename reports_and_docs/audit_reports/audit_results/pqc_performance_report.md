# Cryptographic Performance & Security Evaluation Report

This report presents a thorough performance evaluation of the Post-Quantum Cryptography (PQC) secure biometric enclave built into the multimodal fusion pipeline. The system deploys **ML-KEM-768** for hybrid key encapsulation, **ML-DSA-65** for digital signatures, **AES-256-GCM** for template encryption, and **SQLite** for template persistence.

---

## 1. Asymmetric Keypair Generation Latency

We evaluated the performance of asymmetric PQC key pair generation over 100 iterations.

| Cryptographic Operation | Algorithm Standard | Mean Latency (ms) | Median Latency (ms) | Std Dev (ms) | Throughput (pairs/sec) |
| --- | --- | --- | --- | --- | --- |
| **Key Encapsulation (KEM)** | ML-KEM-768 (Kyber) | 0.5165 | 0.4741 | 0.0977 | 1936.19 |
| **Digital Signature (DSA)** | ML-DSA-65 (Dilithium) | 0.4955 | 0.4620 | 0.0858 | 2018.07 |

---

## 2. Modality Ingestion & Verification Latency Breakdown

The latency (in milliseconds) of enrollment and verification workflows is analyzed per modality. The enrollment pipeline comprises:
1. **Transform**: Cancelable biometric transform (BioHash / XOR & Permute).
2. **Serialize**: Python object pickling.
3. **Encrypt**: AES-GCM envelope encryption key derivation and ciphertext wrapping.
4. **Sign**: ML-DSA-65 payload signature generation.
5. **DB Write**: SQLite database insertion.

The verification pipeline comprises:
1. **DB Read**: Querying matching record.
2. **ML-DSA Verify**: Validating signature to block tampering.
3. **Decrypt**: Recovering plaintext symmetric key via ML-KEM and decrypting.
4. **Deserialize**: Unpickling template object.

### 2.1 Latency Performance Metrics (in milliseconds)

| Modality & Operation | Transform (ms) | Serialize (ms) | ML-KEM Encrypt (ms) | ML-DSA Sign (ms) | DB Write (ms) | **Total Enrollment (ms)** |
| --- | --- | --- | --- | --- | --- | --- |
| **Face** | 0.1894 | 0.0450 | 0.0921 | 0.9664 | 4.5912 | **5.8867** |
| **Iris** | 0.2789 | 0.1091 | 0.0961 | 0.9391 | 4.4520 | **5.8777** |
| **Fingerprint** | 0.0003 | 0.0109 | 0.0739 | 0.8513 | 4.5451 | **5.4837** |

<br>

| Modality & Operation | DB Read (ms) | ML-DSA Verify (ms) | ML-KEM Decrypt (ms) | Deserialize (ms) | **Total Verification (ms)** |
| --- | --- | --- | --- | --- | --- |
| **Face** | 0.1027 | 0.2380 | 0.1111 | 0.0399 | **0.4933** |
| **Iris** | 0.1614 | 0.2905 | 0.1156 | 0.0525 | **0.6215** |
| **Fingerprint** | 0.1569 | 0.2127 | 0.1037 | 0.0087 | **0.4837** |

---

## 3. Storage & Payload Size Overhead Analysis

Post-Quantum Cryptography algorithms trade off execution efficiency for larger keys and ciphertexts. Dilithium signatures and Kyber encapsulation ciphertexts have a larger footprint compared to classical algorithms like ECDSA or RSA. This section details the storage overhead of secure templates.

| Modality | Raw Pickled Size (Bytes) | KEM Ciphertext (Bytes) | Nonce (Bytes) | GCM Ciphertext (Bytes) | DSA Signature (Bytes) | **Total Stored Size (Bytes)** | **Storage Overhead Factor** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Face** | 2235 | 1088 | 12 | 2251 | 3309 | **6660** | 2.98x |
| **Iris** | 33083 | 1088 | 12 | 33099 | 3309 | **37508** | 1.13x |
| **Fingerprint** | 648 | 1088 | 12 | 664 | 3309 | **5073** | 7.83x |

### Observations on Size Overhead
- **Signature Overhead**: ML-DSA-65 signatures are exactly `3,309` bytes, which constitutes the majority of the overhead for smaller templates (like Face embeddings, which are `2,090` bytes raw).
- **KEM Ciphertext Overhead**: ML-KEM-768 encapsulation ciphertexts are exactly `1,088` bytes.
- **Overall Impact**: The storage overhead is most pronounced on small templates (Face: 2.98x expansion) and decreases significantly for larger template types like Iris (1.13x expansion) or complex fingerprints.

---

## 4. Visualizations

The execution latency comparison and breakdown chart are saved below:

![PQC Latency Breakdown](pqc_benchmark_latency.png)

---

## 5. Cryptographic Security Assessment

1. **Post-Quantum Security**: The database records are protected by NIST-standardized PQC primitives. Even if an adversary logs database records now and tries to decrypt them when quantum computing matures, ML-KEM-768 offers Category 3 security (equivalent to AES-192 security level against quantum attacks).
2. **Active Tamper Mitigation**: In traditional databases, encrypting columns protects confidentiality, but an attacker with write access could shuffle nonces, duplicate rows, or inject garbage data to corrupt verification or exploit decryption oracle side channels. The enrollment pipeline signs the combined message bytes `kem_ciphertext + nonce + ciphertext` using **ML-DSA-65**. Row modifications are immediately detected during verification inside the secure enclave, causing matching to abort before decryption occurs.
3. **Decryption Efficiency**: The envelope encryption architecture avoids asymmetric decryption of the entire database. Instead, decryption uses fast symmetric AES-GCM while retaining asymmetric access control using quantum-safe ML-KEM wrapping.

---
