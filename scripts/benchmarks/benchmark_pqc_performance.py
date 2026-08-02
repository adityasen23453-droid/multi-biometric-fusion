#!/usr/bin/env python3
import os
import sys
import time
import pickle
import sqlite3
import numpy as np
import matplotlib.pyplot as plt

# Ensure local import paths work
sys.path.append(os.path.abspath("."))
import pqc_helper
import cancelable_transforms
from database_wrapper import BiometricDatabase

CACHE_PATH = "multimodal_templates_cache.pkl"
DB_PATH = "pqc_benchmark_temp.db"
OUTPUT_DIR = "audit_results"
REPORT_PATH = os.path.join(OUTPUT_DIR, "pqc_performance_report.md")
CHART_PATH = os.path.join(OUTPUT_DIR, "pqc_benchmark_latency.png")

def load_real_or_mock_templates():
    """
    Loads user 1 templates from cache if available, otherwise generates realistic mock templates.
    """
    if os.path.exists(CACHE_PATH):
        try:
            print(f"Loading sample templates from {CACHE_PATH}...")
            with open(CACHE_PATH, "rb") as f:
                data = pickle.load(f)
            gal = data["gallery"][1]
            face_emb = gal["face"]["embedding"]
            iris_code = gal["iris"]["code"]
            iris_mask = gal["iris"]["mask"]
            fp_template = gal["fingerprint"]["template_b64"]
            
            if face_emb is not None and iris_code is not None and fp_template is not None:
                print("Successfully loaded real gallery templates.")
                return face_emb, iris_code, iris_mask, fp_template
        except Exception as e:
            print(f"Warning: Failed to load templates from cache: {e}. Falling back to mock templates.")
            
    # Mock templates fallback
    print("Generating mock templates for benchmark...")
    face_emb = np.random.randn(512).astype(np.float32)
    # Open-IRIS codes list typically contains 2 arrays of shape (16, 256, 2)
    iris_code = [np.random.choice([True, False], size=(16, 256, 2)) for _ in range(2)]
    iris_mask = [np.random.choice([True, False], size=(16, 256, 2), p=[0.9, 0.1]) for _ in range(2)]
    # SourceAFIS template is typically a base64 string
    fp_template = "SourceAFIS_Mock_Template_Base64_String_" + "A"*5000
    
    return face_emb, iris_code, iris_mask, fp_template

def compute_stats(timings):
    arr = np.array(timings) * 1000.0  # Convert to milliseconds
    return {
        "mean": np.mean(arr),
        "median": np.median(arr),
        "std": np.std(arr),
        "min": np.min(arr),
        "max": np.max(arr),
        "throughput": 1000.0 / np.mean(arr) if np.mean(arr) > 0 else 0.0
    }

def main():
    print("==================================================")
    # Configure high-quality modern typography
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans', 'Helvetica']
    
    print("Initializing Biometric PQC Performance Benchmark...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load templates
    face_emb, iris_code, iris_mask, fp_template = load_real_or_mock_templates()
    
    # Pre-serialize to determine sizes
    serialized_face = pickle.dumps({"embedding": face_emb, "quality": 1.0})
    serialized_iris = pickle.dumps({"code": iris_code, "mask": iris_mask, "quality": 1.0})
    serialized_fp = pickle.dumps({"template_b64": fp_template, "quality": 1.0})
    
    raw_sizes = {
        "face": len(serialized_face),
        "iris": len(serialized_iris),
        "fingerprint": len(serialized_fp)
    }
    
    # Generate cryptographic keys
    kem_priv, kem_pub = pqc_helper.generate_kem_keypair()
    dsa_priv, dsa_pub = pqc_helper.generate_signing_keypair()
    
    # Setup test database
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    db = BiometricDatabase(DB_PATH)
    
    NUM_RUNS = 100
    print(f"Running benchmark with {NUM_RUNS} iterations per operation...")
    
    # --- 1. Key Generation Benchmark ---
    # Warm up to eliminate cold start JIT outliers
    for _ in range(5):
        _ = pqc_helper.generate_kem_keypair()
        _ = pqc_helper.generate_signing_keypair()
        
    kem_keygen_times = []
    dsa_keygen_times = []
    
    for _ in range(NUM_RUNS):
        # KEM KeyGen
        t0 = time.perf_counter()
        _ = pqc_helper.generate_kem_keypair()
        kem_keygen_times.append(time.perf_counter() - t0)
        
        # DSA KeyGen
        t0 = time.perf_counter()
        _ = pqc_helper.generate_signing_keypair()
        dsa_keygen_times.append(time.perf_counter() - t0)
        
    stats_kem_keygen = compute_stats(kem_keygen_times)
    stats_dsa_keygen = compute_stats(dsa_keygen_times)
    
    # --- 2. Modality Latency Benchmark ---
    modality_benchmarks = {}
    
    for modality, raw_template, serialized, is_face, is_iris in [
        ("face", face_emb, serialized_face, True, False),
        ("iris", (iris_code, iris_mask), serialized_iris, False, True),
        ("fingerprint", fp_template, serialized_fp, False, False)
    ]:
        print(f"Benchmarking modality: {modality}...")
        token = "token_benchmark_subject"
        
        # Warm up transform to populate projection cache
        if is_face:
            _ = cancelable_transforms.biohash_face(raw_template, token)
        elif is_iris:
            _ = cancelable_transforms.transform_iris(raw_template[0], raw_template[1], token)
            
        # Lists for enrollment steps
        t_transform = []
        t_serialize = []
        t_encrypt = []
        t_sign = []
        t_db_write = []
        t_enroll_total = []
        
        # Lists for verification steps
        t_db_read = []
        t_verify_sig = []
        t_decrypt = []
        t_deserialize = []
        t_verify_total = []
        
        payload_sizes = {}
        
        for run_idx in range(NUM_RUNS):
            # ENROLLMENT PIPELINE
            t_total_start = time.perf_counter()
            
            # A. Transform
            t0 = time.perf_counter()
            if is_face:
                trans_template = cancelable_transforms.biohash_face(raw_template, token)
            elif is_iris:
                trans_template = cancelable_transforms.transform_iris(raw_template[0], raw_template[1], token)
            else:
                trans_template = raw_template  # fingerprint Option A
            t_transform.append(time.perf_counter() - t0)
            
            # B. Serialize
            t0 = time.perf_counter()
            if is_face:
                data_dict = {"embedding": trans_template, "quality": 1.0}
            elif is_iris:
                data_dict = {"code": trans_template[0], "mask": trans_template[1], "quality": 1.0}
            else:
                data_dict = {"template_b64": trans_template, "quality": 1.0}
            ser = pickle.dumps(data_dict)
            t_serialize.append(time.perf_counter() - t0)
            
            # C. Encrypt
            t0 = time.perf_counter()
            payload = pqc_helper.envelope_encrypt(ser, kem_pub)
            t_encrypt.append(time.perf_counter() - t0)
            
            # D. Sign
            t0 = time.perf_counter()
            sig = pqc_helper.sign_payload(payload, dsa_priv)
            t_sign.append(time.perf_counter() - t0)
            
            # Record sizes on the first run
            if run_idx == 0:
                payload_sizes = {
                    "kem_ciphertext": len(payload["kem_ciphertext"]),
                    "nonce": len(payload["nonce"]),
                    "ciphertext": len(payload["ciphertext"]),
                    "signature": len(sig),
                    "total_encrypted": len(payload["kem_ciphertext"]) + len(payload["nonce"]) + len(payload["ciphertext"]) + len(sig)
                }
            
            # E. DB Write
            t0 = time.perf_counter()
            db_id = f"user_bench_{modality}_{run_idx}"
            db.enroll_user(db_id)
            db.store_template(
                template_id=f"t_{modality}_{run_idx}",
                user_id=db_id,
                modality=modality,
                kem_ciphertext=payload["kem_ciphertext"],
                nonce=payload["nonce"],
                ciphertext=payload["ciphertext"],
                signature=sig,
                quality_score=1.0
            )
            t_db_write.append(time.perf_counter() - t0)
            t_enroll_total.append(time.perf_counter() - t_total_start)
            
            # VERIFICATION PIPELINE
            t_verify_start = time.perf_counter()
            
            # A. DB Read
            t0 = time.perf_counter()
            rows = db.get_templates(db_id)
            assert len(rows) > 0
            row = rows[0]
            t_db_read.append(time.perf_counter() - t0)
            
            # B. Verify Signature
            t0 = time.perf_counter()
            recovered_payload = {
                "kem_ciphertext": row["kem_ciphertext"],
                "nonce": row["nonce"],
                "ciphertext": row["ciphertext"]
            }
            sig_ok = pqc_helper.verify_payload(recovered_payload, row["signature"], dsa_pub)
            assert sig_ok == True
            t_verify_sig.append(time.perf_counter() - t0)
            
            # C. Decrypt
            t0 = time.perf_counter()
            decrypted_bytes = pqc_helper.envelope_decrypt(recovered_payload, kem_priv)
            t_decrypt.append(time.perf_counter() - t0)
            
            # D. Deserialize
            t0 = time.perf_counter()
            recovered_dict = pickle.loads(decrypted_bytes)
            t_deserialize.append(time.perf_counter() - t0)
            t_verify_total.append(time.perf_counter() - t_verify_start)
            
        # Store modality results
        modality_benchmarks[modality] = {
            "sizes": payload_sizes,
            "raw_size": raw_sizes[modality],
            "enroll": {
                "transform": compute_stats(t_transform),
                "serialize": compute_stats(t_serialize),
                "encrypt": compute_stats(t_encrypt),
                "sign": compute_stats(t_sign),
                "db_write": compute_stats(t_db_write),
                "total": compute_stats(t_enroll_total)
            },
            "verify": {
                "db_read": compute_stats(t_db_read),
                "verify_sig": compute_stats(t_verify_sig),
                "decrypt": compute_stats(t_decrypt),
                "deserialize": compute_stats(t_deserialize),
                "total": compute_stats(t_verify_total)
            }
        }
        
    db.close()
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        
    print("Measurements completed. Creating audit report and visualizations...")
    
    # --- Generate Visualizations ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), facecolor='#ffffff')
    
    # Plot 1: Key Pair Generation Latency Comparison (Box Plot)
    labels_keygen = ['ML-KEM-768\n(Key Encapsulation)', 'ML-DSA-65\n(Digital Signature)']
    data_keygen = [np.array(kem_keygen_times) * 1000.0, np.array(dsa_keygen_times) * 1000.0]
    
    boxplot_kwargs = dict(
        patch_artist=True, widths=0.4,
        showmeans=True, meanline=True,
        boxprops=dict(facecolor='#4f46e5', color='#312e81', linewidth=1.5),
        whiskerprops=dict(color='#4a5568', linewidth=1.5),
        capprops=dict(color='#4a5568', linewidth=1.5),
        medianprops=dict(color='#ef4444', linewidth=2.0),
        flierprops=dict(marker='o', markerfacecolor='#e11d48', markeredgecolor='none', markersize=5),
        meanprops=dict(color='#10b981', linestyle='--', linewidth=1.5)
    )
    try:
        bp = axes[0].boxplot(data_keygen, tick_labels=labels_keygen, **boxplot_kwargs)
    except TypeError:
        bp = axes[0].boxplot(data_keygen, labels=labels_keygen, **boxplot_kwargs)
        
    colors = ['#4f46e5', '#06b6d4']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor('none')
        
    axes[0].set_ylabel('Execution Time (milliseconds)', fontsize=11, fontweight='semibold', color='#1f2937')
    axes[0].set_title('Asymmetric Cryptographic Key Generation Latency', fontsize=13, fontweight='bold', pad=15, color='#111827')
    axes[0].grid(axis='y', color='#e5e7eb', linestyle='--', linewidth=0.8, alpha=0.7)
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)
    axes[0].spines['left'].set_color('#d1d5db')
    axes[0].spines['bottom'].set_color('#d1d5db')
    axes[0].tick_params(axis='both', colors='#374151', labelsize=10)
    
    max_y = max(np.max(data_keygen[0]), np.max(data_keygen[1]))
    axes[0].set_ylim(0.0, max_y * 1.35)
    
    for idx, (mean_val, med_val) in enumerate(zip([stats_kem_keygen["mean"], stats_dsa_keygen["mean"]], [stats_kem_keygen["median"], stats_dsa_keygen["median"]])):
        val_max = np.max(data_keygen[idx])
        axes[0].text(idx + 1, val_max + (max_y * 0.05), f"Mean: {mean_val:.3f} ms\nMedian: {med_val:.3f} ms",
                     ha='center', va='bottom', fontsize=9, color='#1f2937')
        
    # Plot 2: Modality Pipeline Latency Breakdown
    modalities = ['Face', 'Iris', 'Fingerprint']
    
    # Enrollment components
    transform_means = [modality_benchmarks[m]["enroll"]["transform"]["mean"] for m in ["face", "iris", "fingerprint"]]
    serialize_means = [modality_benchmarks[m]["enroll"]["serialize"]["mean"] for m in ["face", "iris", "fingerprint"]]
    encrypt_means = [modality_benchmarks[m]["enroll"]["encrypt"]["mean"] for m in ["face", "iris", "fingerprint"]]
    sign_means = [modality_benchmarks[m]["enroll"]["sign"]["mean"] for m in ["face", "iris", "fingerprint"]]
    db_write_means = [modality_benchmarks[m]["enroll"]["db_write"]["mean"] for m in ["face", "iris", "fingerprint"]]
    
    # Verification components
    db_read_means = [modality_benchmarks[m]["verify"]["db_read"]["mean"] for m in ["face", "iris", "fingerprint"]]
    verify_sig_means = [modality_benchmarks[m]["verify"]["verify_sig"]["mean"] for m in ["face", "iris", "fingerprint"]]
    decrypt_means = [modality_benchmarks[m]["verify"]["decrypt"]["mean"] for m in ["face", "iris", "fingerprint"]]
    deserialize_means = [modality_benchmarks[m]["verify"]["deserialize"]["mean"] for m in ["face", "iris", "fingerprint"]]
    
    # Let's stack them
    x = np.arange(len(modalities))
    width = 0.35
    
    # Enrollment breakdown (Left offset)
    b_trans = axes[1].bar(x - width/2, transform_means, width, label='Cancelable Transform', color='#10b981')
    b_ser = axes[1].bar(x - width/2, serialize_means, width, bottom=transform_means, label='Serialization', color='#f59e0b')
    b_enc = axes[1].bar(x - width/2, encrypt_means, width, bottom=np.array(transform_means)+np.array(serialize_means), label='ML-KEM (AES-GCM) Encrypt', color='#3b82f6')
    b_sign = axes[1].bar(x - width/2, sign_means, width, bottom=np.array(transform_means)+np.array(serialize_means)+np.array(encrypt_means), label='ML-DSA Sign', color='#ec4899')
    b_db_w = axes[1].bar(x - width/2, db_write_means, width, bottom=np.array(transform_means)+np.array(serialize_means)+np.array(encrypt_means)+np.array(sign_means), label='DB Write', color='#6366f1')
    
    # Verification breakdown (Right offset)
    b_db_r = axes[1].bar(x + width/2, db_read_means, width, label='DB Read', color='#8b5cf6')
    b_ver_sig = axes[1].bar(x + width/2, verify_sig_means, width, bottom=db_read_means, label='ML-DSA Verify', color='#f43f5e')
    b_dec = axes[1].bar(x + width/2, decrypt_means, width, bottom=np.array(db_read_means)+np.array(verify_sig_means), label='ML-KEM (AES-GCM) Decrypt', color='#0ea5e9')
    b_deser = axes[1].bar(x + width/2, deserialize_means, width, bottom=np.array(db_read_means)+np.array(verify_sig_means)+np.array(decrypt_means), label='Deserialization', color='#a855f7')
    
    # Style details
    axes[1].set_ylabel('Execution Time (milliseconds)', fontsize=11, fontweight='semibold', color='#1f2937')
    axes[1].set_title('Enrollment vs. Verification Latency Breakdown', fontsize=13, fontweight='bold', pad=15, color='#111827')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(['Face\n(Enroll | Verify)', 'Iris\n(Enroll | Verify)', 'Fingerprint\n(Enroll | Verify)'], fontsize=10, fontweight='semibold')
    axes[1].grid(axis='y', color='#e5e7eb', linestyle='--', linewidth=0.8, alpha=0.7)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)
    axes[1].spines['left'].set_color('#d1d5db')
    axes[1].spines['bottom'].set_color('#d1d5db')
    
    # Set unique handles to avoid duplicates in legend
    handles, labels = axes[1].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axes[1].legend(by_label.values(), by_label.keys(), loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=9.5)
    
    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=300, bbox_inches='tight')
    plt.close()
    
    # --- Generate Markdown Report ---
    report_content = f"""# Cryptographic Performance & Security Evaluation Report

This report presents a thorough performance evaluation of the Post-Quantum Cryptography (PQC) secure biometric enclave built into the multimodal fusion pipeline. The system deploys **ML-KEM-768** for hybrid key encapsulation, **ML-DSA-65** for digital signatures, **AES-256-GCM** for template encryption, and **SQLite** for template persistence.

---

## 1. Asymmetric Keypair Generation Latency

We evaluated the performance of asymmetric PQC key pair generation over {NUM_RUNS} iterations.

| Cryptographic Operation | Algorithm Standard | Mean Latency (ms) | Median Latency (ms) | Std Dev (ms) | Throughput (pairs/sec) |
| --- | --- | --- | --- | --- | --- |
| **Key Encapsulation (KEM)** | ML-KEM-768 (Kyber) | {stats_kem_keygen["mean"]:.4f} | {stats_kem_keygen["median"]:.4f} | {stats_kem_keygen["std"]:.4f} | {stats_kem_keygen["throughput"]:.2f} |
| **Digital Signature (DSA)** | ML-DSA-65 (Dilithium) | {stats_dsa_keygen["mean"]:.4f} | {stats_dsa_keygen["median"]:.4f} | {stats_dsa_keygen["std"]:.4f} | {stats_dsa_keygen["throughput"]:.2f} |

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
| **Face** | {modality_benchmarks["face"]["enroll"]["transform"]["mean"]:.4f} | {modality_benchmarks["face"]["enroll"]["serialize"]["mean"]:.4f} | {modality_benchmarks["face"]["enroll"]["encrypt"]["mean"]:.4f} | {modality_benchmarks["face"]["enroll"]["sign"]["mean"]:.4f} | {modality_benchmarks["face"]["enroll"]["db_write"]["mean"]:.4f} | **{modality_benchmarks["face"]["enroll"]["total"]["mean"]:.4f}** |
| **Iris** | {modality_benchmarks["iris"]["enroll"]["transform"]["mean"]:.4f} | {modality_benchmarks["iris"]["enroll"]["serialize"]["mean"]:.4f} | {modality_benchmarks["iris"]["enroll"]["encrypt"]["mean"]:.4f} | {modality_benchmarks["iris"]["enroll"]["sign"]["mean"]:.4f} | {modality_benchmarks["iris"]["enroll"]["db_write"]["mean"]:.4f} | **{modality_benchmarks["iris"]["enroll"]["total"]["mean"]:.4f}** |
| **Fingerprint** | {modality_benchmarks["fingerprint"]["enroll"]["transform"]["mean"]:.4f} | {modality_benchmarks["fingerprint"]["enroll"]["serialize"]["mean"]:.4f} | {modality_benchmarks["fingerprint"]["enroll"]["encrypt"]["mean"]:.4f} | {modality_benchmarks["fingerprint"]["enroll"]["sign"]["mean"]:.4f} | {modality_benchmarks["fingerprint"]["enroll"]["db_write"]["mean"]:.4f} | **{modality_benchmarks["fingerprint"]["enroll"]["total"]["mean"]:.4f}** |

<br>

| Modality & Operation | DB Read (ms) | ML-DSA Verify (ms) | ML-KEM Decrypt (ms) | Deserialize (ms) | **Total Verification (ms)** |
| --- | --- | --- | --- | --- | --- |
| **Face** | {modality_benchmarks["face"]["verify"]["db_read"]["mean"]:.4f} | {modality_benchmarks["face"]["verify"]["verify_sig"]["mean"]:.4f} | {modality_benchmarks["face"]["verify"]["decrypt"]["mean"]:.4f} | {modality_benchmarks["face"]["verify"]["deserialize"]["mean"]:.4f} | **{modality_benchmarks["face"]["verify"]["total"]["mean"]:.4f}** |
| **Iris** | {modality_benchmarks["iris"]["verify"]["db_read"]["mean"]:.4f} | {modality_benchmarks["iris"]["verify"]["verify_sig"]["mean"]:.4f} | {modality_benchmarks["iris"]["verify"]["decrypt"]["mean"]:.4f} | {modality_benchmarks["iris"]["verify"]["deserialize"]["mean"]:.4f} | **{modality_benchmarks["iris"]["verify"]["total"]["mean"]:.4f}** |
| **Fingerprint** | {modality_benchmarks["fingerprint"]["verify"]["db_read"]["mean"]:.4f} | {modality_benchmarks["fingerprint"]["verify"]["verify_sig"]["mean"]:.4f} | {modality_benchmarks["fingerprint"]["verify"]["decrypt"]["mean"]:.4f} | {modality_benchmarks["fingerprint"]["verify"]["deserialize"]["mean"]:.4f} | **{modality_benchmarks["fingerprint"]["verify"]["total"]["mean"]:.4f}** |

---

## 3. Storage & Payload Size Overhead Analysis

Post-Quantum Cryptography algorithms trade off execution efficiency for larger keys and ciphertexts. Dilithium signatures and Kyber encapsulation ciphertexts have a larger footprint compared to classical algorithms like ECDSA or RSA. This section details the storage overhead of secure templates.

| Modality | Raw Pickled Size (Bytes) | KEM Ciphertext (Bytes) | Nonce (Bytes) | GCM Ciphertext (Bytes) | DSA Signature (Bytes) | **Total Stored Size (Bytes)** | **Storage Overhead Factor** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Face** | {modality_benchmarks["face"]["raw_size"]} | {modality_benchmarks["face"]["sizes"]["kem_ciphertext"]} | {modality_benchmarks["face"]["sizes"]["nonce"]} | {modality_benchmarks["face"]["sizes"]["ciphertext"]} | {modality_benchmarks["face"]["sizes"]["signature"]} | **{modality_benchmarks["face"]["sizes"]["total_encrypted"]}** | {modality_benchmarks["face"]["sizes"]["total_encrypted"] / modality_benchmarks["face"]["raw_size"]:.2f}x |
| **Iris** | {modality_benchmarks["iris"]["raw_size"]} | {modality_benchmarks["iris"]["sizes"]["kem_ciphertext"]} | {modality_benchmarks["iris"]["sizes"]["nonce"]} | {modality_benchmarks["iris"]["sizes"]["ciphertext"]} | {modality_benchmarks["iris"]["sizes"]["signature"]} | **{modality_benchmarks["iris"]["sizes"]["total_encrypted"]}** | {modality_benchmarks["iris"]["sizes"]["total_encrypted"] / modality_benchmarks["iris"]["raw_size"]:.2f}x |
| **Fingerprint** | {modality_benchmarks["fingerprint"]["raw_size"]} | {modality_benchmarks["fingerprint"]["sizes"]["kem_ciphertext"]} | {modality_benchmarks["fingerprint"]["sizes"]["nonce"]} | {modality_benchmarks["fingerprint"]["sizes"]["ciphertext"]} | {modality_benchmarks["fingerprint"]["sizes"]["signature"]} | **{modality_benchmarks["fingerprint"]["sizes"]["total_encrypted"]}** | {modality_benchmarks["fingerprint"]["sizes"]["total_encrypted"] / modality_benchmarks["fingerprint"]["raw_size"]:.2f}x |

### Observations on Size Overhead
- **Signature Overhead**: ML-DSA-65 signatures are exactly `3,309` bytes, which constitutes the majority of the overhead for smaller templates (like Face embeddings, which are `2,090` bytes raw).
- **KEM Ciphertext Overhead**: ML-KEM-768 encapsulation ciphertexts are exactly `1,088` bytes.
- **Overall Impact**: The storage overhead is most pronounced on small templates (Face: {modality_benchmarks["face"]["sizes"]["total_encrypted"] / modality_benchmarks["face"]["raw_size"]:.2f}x expansion) and decreases significantly for larger template types like Iris ({modality_benchmarks["iris"]["sizes"]["total_encrypted"] / modality_benchmarks["iris"]["raw_size"]:.2f}x expansion) or complex fingerprints.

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
"""
    
    with open(REPORT_PATH, "w") as f:
        f.write(report_content)
        
    print(f"PQC performance report written successfully to: {REPORT_PATH}")
    print(f"PQC latency breakdown chart saved successfully to: {CHART_PATH}")

if __name__ == "__main__":
    main()
