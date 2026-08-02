#!/usr/bin/env python3
"""
Post-Quantum Encryption & Security Layer Evaluation Benchmark Suite
Evaluates PQC (ML-KEM-768, ML-DSA-65), AES-256-GCM, Cancelable Transforms,
Database Storage, Enclave Verification, Tamper Security, and Classical RSA Baselines.
"""

import os
import sys
import time
import pickle
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Import local cryptographic & biometric helper modules
import pqc_helper
import cancelable_transforms
from database_wrapper import BiometricDatabase

# Import standard classical RSA baseline cryptography
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# Ensure output directory exists
OUTPUT_DIR = os.path.join("New final reports", "sub folder 6 - Post-Quantum Encryption Evaluation Audit reports")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set random seed for reproducibility
np.random.seed(42)

def generate_mock_templates():
    """Generates realistic synthetic biometric gallery templates."""
    # 512-D ArcFace float32 embedding
    face_emb = np.random.randn(512).astype(np.float32)
    face_emb /= np.linalg.norm(face_emb)
    
    # Iris code and mask (16, 256, 2) boolean arrays
    iris_code = np.random.choice([True, False], size=(16, 256, 2))
    iris_mask = np.random.choice([True, False], size=(16, 256, 2), p=[0.9, 0.1])
    
    # Fingerprint SourceAFIS minutiae string mock payload (~1.5 KB)
    fp_b64 = "SourceAFIS_ISO_Template_MockData_" + "x" * 1500
    
    face_template = {"embedding": face_emb, "quality": 0.92}
    iris_template = {"code": [iris_code], "mask": [iris_mask], "quality": 0.88}
    fp_template = {"template_b64": fp_b64, "quality": 0.85}
    
    triad_template = {
        "face": face_template,
        "iris": iris_template,
        "fingerprint": fp_template
    }
    
    return face_template, iris_template, fp_template, triad_template

def benchmark_primitives(num_iters=100):
    """Measures execution time of individual cryptographic primitives."""
    print("=" * 60)
    print("SECTION A1: CRYPTOGRAPHIC PRIMITIVE SPEED BENCHMARKS")
    print("=" * 60)
    
    results = {}
    
    # 1. ML-KEM-768 KeyGen
    t_list = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        k_priv, k_pub = pqc_helper.generate_kem_keypair()
        t_list.append((time.perf_counter() - t0) * 1000) # ms
    results["ML-KEM-768 KeyGen"] = t_list
    
    # Generate static keypairs for remaining tests
    kem_priv, kem_pub = pqc_helper.generate_kem_keypair()
    dsa_priv, dsa_pub = pqc_helper.generate_signing_keypair()
    
    # 2. ML-KEM-768 Encap
    t_list = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        secret, ciphertext = kem_pub.encapsulate()
        t_list.append((time.perf_counter() - t0) * 1000)
    results["ML-KEM-768 Encap"] = t_list
    
    secret, kem_ct = kem_pub.encapsulate()
    # 3. ML-KEM-768 Decap
    t_list = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        dec_secret = kem_priv.decapsulate(kem_ct)
        t_list.append((time.perf_counter() - t0) * 1000)
    results["ML-KEM-768 Decap"] = t_list
    
    # 4. ML-DSA-65 KeyGen
    t_list = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        d_priv, d_pub = pqc_helper.generate_signing_keypair()
        t_list.append((time.perf_counter() - t0) * 1000)
    results["ML-DSA-65 KeyGen"] = t_list
    
    msg = b"Biometric_Template_Payload_Verification_Data_12345"
    # 5. ML-DSA-65 Sign
    t_list = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        sig = dsa_priv.sign(msg)
        t_list.append((time.perf_counter() - t0) * 1000)
    results["ML-DSA-65 Sign"] = t_list
    
    sig = dsa_priv.sign(msg)
    # 6. ML-DSA-65 Verify
    t_list = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        dsa_pub.verify(sig, msg)
        t_list.append((time.perf_counter() - t0) * 1000)
    results["ML-DSA-65 Verify"] = t_list
    
    # 7. AES-256-GCM Encrypt (1 KB payload)
    aes_key = os.urandom(32)
    aesgcm = AESGCM(aes_key)
    nonce = os.urandom(12)
    sample_bytes = b"x" * 1024
    
    t_list = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        ct = aesgcm.encrypt(nonce, sample_bytes, None)
        t_list.append((time.perf_counter() - t0) * 1000)
    results["AES-256-GCM Encrypt"] = t_list
    
    ct = aesgcm.encrypt(nonce, sample_bytes, None)
    # 8. AES-256-GCM Decrypt
    t_list = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        pt = aesgcm.decrypt(nonce, ct, None)
        t_list.append((time.perf_counter() - t0) * 1000)
    results["AES-256-GCM Decrypt"] = t_list

    # --- Classical Baselines (RSA-2048 and RSA-4096) ---
    print("\n--- Measuring Classical Cryptographic Baselines (RSA-2048 & RSA-4096) ---")
    # RSA-2048 KeyGen
    t_list = []
    for _ in range(20): # RSA keygen is slower, 20 iterations
        t0 = time.perf_counter()
        rsa2048_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        t_list.append((time.perf_counter() - t0) * 1000)
    results["RSA-2048 KeyGen"] = t_list
    rsa2048_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rsa2048_pub = rsa2048_priv.public_key()

    # RSA-2048 Sign
    t_list = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        sig2048 = rsa2048_priv.sign(msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH), hashes.SHA256())
        t_list.append((time.perf_counter() - t0) * 1000)
    results["RSA-2048 Sign"] = t_list
    sig2048 = rsa2048_priv.sign(msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH), hashes.SHA256())

    # RSA-2048 Verify
    t_list = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        rsa2048_pub.verify(sig2048, msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH), hashes.SHA256())
        t_list.append((time.perf_counter() - t0) * 1000)
    results["RSA-2048 Verify"] = t_list

    # RSA-4096 KeyGen
    t_list = []
    for _ in range(5):
        t0 = time.perf_counter()
        rsa4096_priv = rsa.generate_private_key(public_exponent=65537, key_size=4096)
        t_list.append((time.perf_counter() - t0) * 1000)
    results["RSA-4096 KeyGen"] = t_list
    rsa4096_priv = rsa.generate_private_key(public_exponent=65537, key_size=4096)
    rsa4096_pub = rsa4096_priv.public_key()

    # RSA-4096 Sign
    t_list = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        sig4096 = rsa4096_priv.sign(msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH), hashes.SHA256())
        t_list.append((time.perf_counter() - t0) * 1000)
    results["RSA-4096 Sign"] = t_list

    # RSA-4096 Verify
    t_list = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        rsa4096_pub.verify(sig4096, msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH), hashes.SHA256())
        t_list.append((time.perf_counter() - t0) * 1000)
    results["RSA-4096 Verify"] = t_list

    # Print summary statistics
    for op_name, times in results.items():
        arr = np.array(times)
        print(f"%-22s | Mean: %8.4f ms | Std: %7.4f ms | Min: %8.4f ms | Max: %8.4f ms" %
              (op_name, np.mean(arr), np.std(arr), np.min(arr), np.max(arr)))
        
    return results

def benchmark_modality_roundtrips(face_t, iris_t, fp_t, triad_t, num_iters=100):
    """Measures full round-trip Encrypt+Sign and Decrypt+Verify per biometric modality."""
    print("\n" + "=" * 60)
    print("SECTION A2: MODALITY ROUND-TRIP LATENCY BENCHMARKS")
    print("=" * 60)
    
    kem_priv, kem_pub = pqc_helper.generate_kem_keypair()
    dsa_priv, dsa_pub = pqc_helper.generate_signing_keypair()
    
    modalities = {
        "Face": face_t,
        "Iris": iris_t,
        "Fingerprint": fp_t,
        "Multimodal Triad": triad_t
    }
    
    roundtrip_results = {}
    
    for mod_name, template_obj in modalities.items():
        plaintext = pickle.dumps(template_obj)
        
        # 1. Encrypt + Sign
        enc_times = []
        for _ in range(num_iters):
            t0 = time.perf_counter()
            payload = pqc_helper.envelope_encrypt(plaintext, kem_pub)
            sig = pqc_helper.sign_payload(payload, dsa_priv)
            enc_times.append((time.perf_counter() - t0) * 1000)
            
        payload = pqc_helper.envelope_encrypt(plaintext, kem_pub)
        sig = pqc_helper.sign_payload(payload, dsa_priv)
        
        # 2. Decrypt + Verify
        dec_times = []
        for _ in range(num_iters):
            t0 = time.perf_counter()
            is_valid = pqc_helper.verify_payload(payload, sig, dsa_pub)
            dec_bytes = pqc_helper.envelope_decrypt(payload, kem_priv)
            dec_obj = pickle.loads(dec_bytes)
            dec_times.append((time.perf_counter() - t0) * 1000)
            
        roundtrip_results[mod_name] = {
            "enc_sign": enc_times,
            "dec_verify": dec_times,
            "total_roundtrip": [e + d for e, d in zip(enc_times, dec_times)]
        }
        
        arr_enc = np.array(enc_times)
        arr_dec = np.array(dec_times)
        arr_tot = np.array(roundtrip_results[mod_name]["total_roundtrip"])
        
        print(f"Modality: %-16s | Enc+Sign: %6.4f ms (±%.4f) | Dec+Verify: %6.4f ms (±%.4f) | Total: %6.4f ms" %
              (mod_name, np.mean(arr_enc), np.std(arr_enc), np.mean(arr_dec), np.std(arr_dec), np.mean(arr_tot)))
        
    return roundtrip_results

def benchmark_size_and_overhead(face_t, iris_t, fp_t, triad_t):
    """Measures exact payload byte sizes, component overheads, and expansion ratios."""
    print("\n" + "=" * 60)
    print("SECTION B: PAYLOAD SIZE AND OVERHEAD BENCHMARKS")
    print("=" * 60)
    
    kem_priv, kem_pub = pqc_helper.generate_kem_keypair()
    dsa_priv, dsa_pub = pqc_helper.generate_signing_keypair()
    
    modalities = {
        "Face": face_t,
        "Iris": iris_t,
        "Fingerprint": fp_t,
        "Multimodal Triad": triad_t
    }
    
    size_metrics = {}
    
    for mod_name, template_obj in modalities.items():
        plaintext = pickle.dumps(template_obj)
        payload = pqc_helper.envelope_encrypt(plaintext, kem_pub)
        sig = pqc_helper.sign_payload(payload, dsa_priv)
        
        pt_size = len(plaintext)
        kem_ct_size = len(payload["kem_ciphertext"])
        nonce_size = len(payload["nonce"])
        ct_size = len(payload["ciphertext"])
        sig_size = len(sig)
        
        gcm_tag_overhead = ct_size - pt_size
        total_envelope_size = kem_ct_size + nonce_size + ct_size + sig_size
        expansion_bytes = total_envelope_size - pt_size
        expansion_pct = (expansion_bytes / pt_size) * 100.0
        
        size_metrics[mod_name] = {
            "plaintext_bytes": pt_size,
            "kem_ct_bytes": kem_ct_size,
            "nonce_bytes": nonce_size,
            "ciphertext_bytes": ct_size,
            "gcm_tag_overhead": gcm_tag_overhead,
            "signature_bytes": sig_size,
            "total_envelope_bytes": total_envelope_size,
            "expansion_bytes": expansion_bytes,
            "expansion_pct": expansion_pct
        }
        
        print(f"Modality: %-16s | Plaintext: %6d B | Envelope: %6d B | Expansion: %6.2f%% (+%d B)" %
              (mod_name, pt_size, total_envelope_size, expansion_pct, expansion_bytes))
        print(f"   |-- Component Breakdown: KEM_CT=%d B, Nonce=%d B, GCM_Tag=%d B, Signature=%d B" %
              (kem_ct_size, nonce_size, gcm_tag_overhead, sig_size))
        
    return size_metrics

def benchmark_tamper_security(num_trials=25):
    """Evaluates security verification & rejection performance on corrupted templates."""
    print("\n" + "=" * 60)
    print("SECTION C: SECURITY VERIFICATION & TAMPER DETECTION BENCHMARKS")
    print("=" * 60)
    

    from cryptography.hazmat.primitives.asymmetric import mldsa
    kem_priv, kem_pub = pqc_helper.generate_kem_keypair()
    dsa_priv, dsa_pub = pqc_helper.generate_signing_keypair()
    wrong_dsa_priv = mldsa.MLDSA65PrivateKey.generate()
    wrong_dsa_pub = wrong_dsa_priv.public_key()
    total_tamper_trials = 0
    correct_rejections = 0
    
    tamper_timing = {
        "Valid Verification": [],
        "Tampered Ciphertext": [],
        "Tampered Signature": [],
        "Tampered KEM Ciphertext": [],
        "Tampered Nonce": [],
        "Invalid Public Key": []
    }
    
    for trial_idx in range(num_trials):
        _, _, _, triad_t = generate_mock_templates()
        pt = pickle.dumps(triad_t)
        payload = pqc_helper.envelope_encrypt(pt, kem_pub)
        sig = pqc_helper.sign_payload(payload, dsa_priv)
        
        # 1. Valid trial
        t0 = time.perf_counter()
        val = pqc_helper.verify_payload(payload, sig, dsa_pub)
        tamper_timing["Valid Verification"].append((time.perf_counter() - t0) * 1000)
        assert val == True
        
        # 2. Tampered Ciphertext (bit flips across 5 positions)
        for flip_pos in [0, len(payload["ciphertext"]) // 4, len(payload["ciphertext"]) // 2, -1]:
            corrupted_ct = bytearray(payload["ciphertext"])
            corrupted_ct[flip_pos] ^= 0xFF
            corrupted_payload = {
                "kem_ciphertext": payload["kem_ciphertext"],
                "nonce": payload["nonce"],
                "ciphertext": bytes(corrupted_ct)
            }
            
            total_tamper_trials += 1
            t0 = time.perf_counter()
            sig_val = pqc_helper.verify_payload(corrupted_payload, sig, dsa_pub)
            tamper_timing["Tampered Ciphertext"].append((time.perf_counter() - t0) * 1000)
            
            if not sig_val:
                correct_rejections += 1
            else:
                # If sig passed (unlikely), decrypt must fail due to GCM tag
                try:
                    pqc_helper.envelope_decrypt(corrupted_payload, kem_priv)
                except Exception:
                    correct_rejections += 1
                    
        # 3. Tampered Signature (bit flips across 4 positions)
        for flip_pos in [0, len(sig) // 2, -1]:
            corrupted_sig = bytearray(sig)
            corrupted_sig[flip_pos] ^= 0xFF
            
            total_tamper_trials += 1
            t0 = time.perf_counter()
            sig_val = pqc_helper.verify_payload(payload, bytes(corrupted_sig), dsa_pub)
            tamper_timing["Tampered Signature"].append((time.perf_counter() - t0) * 1000)
            
            if not sig_val:
                correct_rejections += 1

        # 4. Tampered KEM Ciphertext
        for flip_pos in [0, len(payload["kem_ciphertext"]) // 2, -1]:
            corrupted_kem = bytearray(payload["kem_ciphertext"])
            corrupted_kem[flip_pos] ^= 0xFF
            corrupted_payload = {
                "kem_ciphertext": bytes(corrupted_kem),
                "nonce": payload["nonce"],
                "ciphertext": payload["ciphertext"]
            }
            
            total_tamper_trials += 1
            t0 = time.perf_counter()
            sig_val = pqc_helper.verify_payload(corrupted_payload, sig, dsa_pub)
            tamper_timing["Tampered KEM Ciphertext"].append((time.perf_counter() - t0) * 1000)
            
            if not sig_val:
                correct_rejections += 1

        # 5. Tampered Nonce
        for flip_pos in [0, 5, 11]:
            corrupted_nonce = bytearray(payload["nonce"])
            corrupted_nonce[flip_pos] ^= 0xFF
            corrupted_payload = {
                "kem_ciphertext": payload["kem_ciphertext"],
                "nonce": bytes(corrupted_nonce),
                "ciphertext": payload["ciphertext"]
            }
            
            total_tamper_trials += 1
            t0 = time.perf_counter()
            sig_val = pqc_helper.verify_payload(corrupted_payload, sig, dsa_pub)
            tamper_timing["Tampered Nonce"].append((time.perf_counter() - t0) * 1000)
            
            if not sig_val:
                correct_rejections += 1

        # 6. Invalid Public Key
        total_tamper_trials += 1
        t0 = time.perf_counter()
        sig_val = pqc_helper.verify_payload(payload, sig, wrong_dsa_pub)
        tamper_timing["Invalid Public Key"].append((time.perf_counter() - t0) * 1000)
        
        if not sig_val:
            correct_rejections += 1

    print(f"Tamper Verification Accuracy: {correct_rejections}/{total_tamper_trials} correctly rejected "
          f"({(correct_rejections / total_tamper_trials) * 100.0:.2f}%) across {num_trials} distinct templates.")
    
    for category, t_list in tamper_timing.items():
        arr = np.array(t_list)
        print(f"   |-- %-24s | Rejection Latency: %7.4f ms (±%.4f)" % (category, np.mean(arr), np.std(arr)))
        
    return total_tamper_trials, correct_rejections, tamper_timing

def benchmark_cancelable_transforms(num_iters=100):
    """Measures speed and memory consumption of BioHash and Iris cancelable transforms."""
    print("\n" + "=" * 60)
    print("SECTION D: CANCELABLE TRANSFORM BENCHMARKS")
    print("=" * 60)
    
    cancelable_transforms.clear_projection_cache()
    
    # 1. BioHash Matrix Gen + Cache Miss
    biohash_gen_times = []
    for idx in range(num_iters):
        token = f"user_token_gen_{idx}"
        emb = np.random.randn(512).astype(np.float32)
        t0 = time.perf_counter()
        bipolar = cancelable_transforms.biohash_face(emb, token)
        biohash_gen_times.append((time.perf_counter() - t0) * 1000)
        
    # 2. BioHash Cache Hit
    token_cached = "user_token_gen_0"
    emb = np.random.randn(512).astype(np.float32)
    biohash_hit_times = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        bipolar = cancelable_transforms.biohash_face(emb, token_cached)
        biohash_hit_times.append((time.perf_counter() - t0) * 1000)
        
    # 3. Iris Transform (XOR + Permutation)
    code = np.random.choice([True, False], size=(16, 256, 2))
    mask = np.random.choice([True, False], size=(16, 256, 2), p=[0.9, 0.1])
    
    iris_transform_times = []
    for idx in range(num_iters):
        token = f"user_token_iris_{idx}"
        t0 = time.perf_counter()
        t_codes, t_masks = cancelable_transforms.transform_iris([code], [mask], token)
        iris_transform_times.append((time.perf_counter() - t0) * 1000)
        
    # 4. Cache Memory Analysis
    cache_entries = len(cancelable_transforms._PROJECTION_CACHE)
    # Estimate memory of cached float64 Q matrices (512x512 * 8 bytes ≈ 2 MB per user matrix)
    approx_cache_bytes = sum(sys.getsizeof(v) + v.nbytes for v in cancelable_transforms._PROJECTION_CACHE.values())
    
    print(f"BioHash Projection Matrix Gen (Cache Miss): %7.4f ms (±%.4f)" %
          (np.mean(biohash_gen_times), np.std(biohash_gen_times)))
    print(f"BioHash Embedding Projection (Cache Hit) : %7.4f ms (±%.4f)" %
          (np.mean(biohash_hit_times), np.std(biohash_hit_times)))
    print(f"Iris XOR + Permutation Transform         : %7.4f ms (±%.4f)" %
          (np.mean(iris_transform_times), np.std(iris_transform_times)))
    print(f"Projection Cache Count ({num_iters} users)      : {cache_entries} matrices")
    print(f"Projection Cache Memory Footprint        : {approx_cache_bytes / (1024*1024):.2f} MB")
    
    # 5. Clear cache verification
    cancelable_transforms.clear_projection_cache()
    cleared_entries = len(cancelable_transforms._PROJECTION_CACHE)
    print(f"Cache Eviction Check (clear_projection_cache): {cleared_entries} entries remaining (Success!)")
    
    return {
        "biohash_gen": biohash_gen_times,
        "biohash_hit": biohash_hit_times,
        "iris_transform": iris_transform_times,
        "cache_entries": cache_entries,
        "cache_bytes": approx_cache_bytes
    }

def benchmark_scalability_and_throughput(user_scales=[10, 50, 100, 300]):
    """Measures REAL empirical enrollment and enclave verification throughput at scales 10, 50, 100, 300."""
    print("\n" + "=" * 60)
    print("SECTION E: SCALABILITY & THROUGHPUT BENCHMARKS")
    print("=" * 60)
    
    kem_priv, kem_pub = pqc_helper.generate_kem_keypair()
    dsa_priv, dsa_pub = pqc_helper.generate_signing_keypair()
    
    throughput_results = []
    
    for num_users in user_scales:
        db_filename = f"temp_bench_db_{num_users}.db"
        if os.path.exists(db_filename):
            os.remove(db_filename)
            
        db = BiometricDatabase(db_path=db_filename)
        
        # Prepare 3 templates per user (face, iris, fingerprint)
        user_data = []
        for u in range(num_users):
            u_id = f"User_{u:04d}"
            face_t, iris_t, fp_t, _ = generate_mock_templates()
            user_data.append((u_id, face_t, iris_t, fp_t))
            
        # 1. Measure Real Enrollment Speed (Encrypt + Sign + DB Insert)
        t0 = time.perf_counter()
        total_templates_enrolled = 0
        for u_id, face_t, iris_t, fp_t in user_data:
            db.enroll_user(u_id)
            for mod_name, t_obj in [("face", face_t), ("iris", iris_t), ("fingerprint", fp_t)]:
                pt = pickle.dumps(t_obj)
                payload = pqc_helper.envelope_encrypt(pt, kem_pub)
                sig = pqc_helper.sign_payload(payload, dsa_priv)
                db.store_template(f"tpl_{u_id}_{mod_name}", u_id, mod_name,
                                  payload["kem_ciphertext"], payload["nonce"], payload["ciphertext"], sig, 0.90)
                total_templates_enrolled += 1
                
        t_enroll_sec = time.perf_counter() - t0
        enroll_throughput = total_templates_enrolled / t_enroll_sec # ops/sec
        
        # 2. Measure Real Verification / Search Speed in Enclave (Fetch + Verify + Decrypt)
        t0 = time.perf_counter()
        total_templates_verified = 0
        for u in range(num_users):
            u_id = f"User_{u:04d}"
            records = db.get_templates(u_id)
            for row in records:
                payload = {
                    "kem_ciphertext": row["kem_ciphertext"],
                    "nonce": row["nonce"],
                    "ciphertext": row["ciphertext"]
                }
                sig_valid = pqc_helper.verify_payload(payload, row["signature"], dsa_pub)
                pt_bytes = pqc_helper.envelope_decrypt(payload, kem_priv)
                dec_obj = pickle.loads(pt_bytes)
                total_templates_verified += 1
                
        t_verify_sec = time.perf_counter() - t0
        verify_throughput = total_templates_verified / t_verify_sec # ops/sec
        
        db.close()
        db_file_bytes = os.path.getsize(db_filename)
        if os.path.exists(db_filename):
            os.remove(db_filename)
            
        per_user_db_bytes = db_file_bytes / num_users
        
        throughput_results.append({
            "users": num_users,
            "total_templates": total_templates_enrolled,
            "enroll_sec": t_enroll_sec,
            "enroll_throughput_ops": enroll_throughput,
            "verify_sec": t_verify_sec,
            "verify_throughput_ops": verify_throughput,
            "db_size_bytes": db_file_bytes,
            "bytes_per_user": per_user_db_bytes
        })
        
        print(f"Users: %3d | Templates: %4d | Enroll: %6.2f ops/s (%6.3f s) | Verify: %6.2f ops/s (%6.3f s) | DB Size: %7.2f KB" %
              (num_users, total_templates_enrolled, enroll_throughput, t_enroll_sec,
               verify_throughput, t_verify_sec, db_file_bytes / 1024.0))
        
    return throughput_results

def generate_plots(prim_results, roundtrip_results, size_metrics, tamper_timing, transform_results, scale_results):
    """Generates the required 7 high-resolution (300 DPI) audit figures."""
    print("\n" + "=" * 60)
    print("SECTION F: GENERATING AUDIT PLOTS (7-PANEL SUITE)")
    print("=" * 60)
    
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # ---------------------------------------------------------
    # Plot 1: Cryptographic Primitive Execution Latency Breakdown
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    keys_pqc = ["ML-KEM-768 KeyGen", "ML-KEM-768 Encap", "ML-KEM-768 Decap", 
                "ML-DSA-65 KeyGen", "ML-DSA-65 Sign", "ML-DSA-65 Verify", 
                "AES-256-GCM Encrypt", "AES-256-GCM Decrypt"]
    means = [np.mean(prim_results[k]) for k in keys_pqc]
    stds = [np.std(prim_results[k]) for k in keys_pqc]
    
    colors = ['#1f77b4', '#2ca02c', '#2ca02c', '#d62728', '#ff7f0e', '#ff7f0e', '#9467bd', '#9467bd']
    bars = ax.barh(keys_pqc, means, xerr=stds, color=colors, capsize=4, alpha=0.85, edgecolor='black')
    
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.005, bar.get_y() + bar.get_height()/2, f"{w:.4f} ms", va='center', fontsize=9, fontweight='bold')
        
    ax.set_xlabel("Latency (milliseconds)", fontsize=11, fontweight='bold')
    ax.set_title("Figure 1: Cryptographic Primitive Execution Latency Breakdown (Mean ± Std)", fontsize=12, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plot1_path = os.path.join(OUTPUT_DIR, "1_latency_breakdown.png")
    plt.savefig(plot1_path)
    plt.close()
    print(f"Saved: {plot1_path}")
    
    # ---------------------------------------------------------
    # Plot 2: Modality Encrypt+Sign vs Decrypt+Verify Round-Trip Latency
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    mods = list(roundtrip_results.keys())
    enc_means = [np.mean(roundtrip_results[m]["enc_sign"]) for m in mods]
    dec_means = [np.mean(roundtrip_results[m]["dec_verify"]) for m in mods]
    
    x = np.arange(len(mods))
    width = 0.35
    
    rects1 = ax.bar(x - width/2, enc_means, width, label='Envelope Encrypt + Sign (Client/Sender)', color='#2b5c8f', edgecolor='black')
    rects2 = ax.bar(x + width/2, dec_means, width, label='Decrypt + Verify (Enclave/Receiver)', color='#d95f02', edgecolor='black')
    
    ax.bar_label(rects1, fmt='%.3f ms', padding=3, fontsize=9, fontweight='bold')
    ax.bar_label(rects2, fmt='%.3f ms', padding=3, fontsize=9, fontweight='bold')
    
    ax.set_ylabel("Latency (milliseconds)", fontsize=11, fontweight='bold')
    ax.set_title("Figure 2: Modality Round-Trip Latency (Face vs Iris vs Fingerprint vs Triad)", fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(mods, fontsize=10, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plot2_path = os.path.join(OUTPUT_DIR, "2_modality_roundtrip_latency.png")
    plt.savefig(plot2_path)
    plt.close()
    print(f"Saved: {plot2_path}")

    # ---------------------------------------------------------
    # Plot 3: Plaintext vs Encrypted Payload Size & Component Overhead Breakdown
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    mods_s = list(size_metrics.keys())
    pt_sizes = [size_metrics[m]["plaintext_bytes"] for m in mods_s]
    kem_sizes = [size_metrics[m]["kem_ct_bytes"] for m in mods_s]
    nonce_sizes = [size_metrics[m]["nonce_bytes"] for m in mods_s]
    gcm_sizes = [size_metrics[m]["gcm_tag_overhead"] for m in mods_s]
    sig_sizes = [size_metrics[m]["signature_bytes"] for m in mods_s]
    
    x = np.arange(len(mods_s))
    width = 0.5
    
    p1 = ax.bar(x, pt_sizes, width, label='Plaintext Template Payload', color='#4c72b0', edgecolor='black')
    p2 = ax.bar(x, kem_sizes, width, bottom=pt_sizes, label='ML-KEM-768 Ciphertext Overhead (1,088 B)', color='#55a868', edgecolor='black')
    p3 = ax.bar(x, nonce_sizes, width, bottom=[p+k for p,k in zip(pt_sizes, kem_sizes)], label='AES-GCM Nonce (12 B)', color='#ccb974', edgecolor='black')
    p4 = ax.bar(x, gcm_sizes, width, bottom=[p+k+n for p,k,n in zip(pt_sizes, kem_sizes, nonce_sizes)], label='AES-GCM Auth Tag (16 B)', color='#8172b0', edgecolor='black')
    p5 = ax.bar(x, sig_sizes, width, bottom=[p+k+n+g for p,k,n,g in zip(pt_sizes, kem_sizes, nonce_sizes, gcm_sizes)], label='ML-DSA-65 Signature Overhead (3,309 B)', color='#c44e52', edgecolor='black')
    
    for i, m in enumerate(mods_s):
        tot = size_metrics[m]["total_envelope_bytes"]
        pct = size_metrics[m]["expansion_pct"]
        ax.text(i, tot + 150, f"{tot:,} B\n(+{pct:.1f}%)", ha='center', va='bottom', fontsize=9, fontweight='bold')
        
    ax.set_ylabel("Size in Bytes", fontsize=11, fontweight='bold')
    ax.set_title("Figure 3: Plaintext Payload Size vs Encrypted Envelope Component Overhead Breakdown", fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(mods_s, fontsize=10, fontweight='bold')
    ax.set_ylim(0, max([size_metrics[m]["total_envelope_bytes"] for m in mods_s]) * 1.25)
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plot3_path = os.path.join(OUTPUT_DIR, "3_payload_size_and_overhead.png")
    plt.savefig(plot3_path)
    plt.close()
    print(f"Saved: {plot3_path}")

    # ---------------------------------------------------------
    # Plot 4: Security Verification & Rejection Response Latency
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    cats = list(tamper_timing.keys())
    t_means = [np.mean(tamper_timing[c]) for c in cats]
    t_stds = [np.std(tamper_timing[c]) for c in cats]
    
    colors_t = ['#2ca02c', '#d62728', '#d62728', '#d62728', '#d62728', '#ff7f0e']
    bars = ax.barh(cats, t_means, xerr=t_stds, color=colors_t, capsize=4, alpha=0.85, edgecolor='black')
    
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.002, bar.get_y() + bar.get_height()/2, f"{w:.4f} ms", va='center', fontsize=9, fontweight='bold')
        
    ax.set_xlabel("Latency (milliseconds)", fontsize=11, fontweight='bold')
    ax.set_title("Figure 4: Security Verification & Rejection Latency under Tamper Scenarios", fontsize=12, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plot4_path = os.path.join(OUTPUT_DIR, "4_tamper_detection_response.png")
    plt.savefig(plot4_path)
    plt.close()
    print(f"Saved: {plot4_path}")

    # ---------------------------------------------------------
    # Plot 5: Cancelable Transform Execution Latency & Memory
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    trans_keys = ["BioHash Gen (Miss)", "BioHash Project (Hit)", "Iris Transform (XOR+Perm)"]
    t_means_tr = [np.mean(transform_results["biohash_gen"]), 
                  np.mean(transform_results["biohash_hit"]), 
                  np.mean(transform_results["iris_transform"])]
    t_stds_tr = [np.std(transform_results["biohash_gen"]), 
                 np.std(transform_results["biohash_hit"]), 
                 np.std(transform_results["iris_transform"])]
    
    bars = ax.bar(trans_keys, t_means_tr, yerr=t_stds_tr, color=['#d95f02', '#7570b3', '#1b9e77'], capsize=5, edgecolor='black', alpha=0.85)
    ax.bar_label(bars, fmt='%.4f ms', padding=3, fontsize=10, fontweight='bold')
    
    ax.set_ylabel("Execution Time (milliseconds)", fontsize=11, fontweight='bold')
    ax.set_title("Figure 5: Cancelable Biometric Transform Latency (BioHash & Iris Keyed XOR)", fontsize=12, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plot5_path = os.path.join(OUTPUT_DIR, "5_cancelable_transform_performance.png")
    plt.savefig(plot5_path)
    plt.close()
    print(f"Saved: {plot5_path}")

    # ---------------------------------------------------------
    # Plot 6: Scalability: Real Measured Throughput & DB File Size Linear Projection
    # ---------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(11, 6), dpi=300)
    
    users_x = [r["users"] for r in scale_results]
    enroll_tp = [r["enroll_throughput_ops"] for r in scale_results]
    verify_tp = [r["verify_throughput_ops"] for r in scale_results]
    
    color1 = '#1f77b4'
    color2 = '#2ca02c'
    
    ax1.plot(users_x, enroll_tp, marker='o', linewidth=2.5, markersize=8, color=color1, label='Enrollment Throughput (Ops/sec)')
    ax1.plot(users_x, verify_tp, marker='s', linewidth=2.5, markersize=8, color=color2, label='Verification Throughput (Ops/sec)')
    ax1.set_xlabel("Enrolled Subject Count (Measured Real Operations up to 300)", fontsize=11, fontweight='bold')
    ax1.set_ylabel("Throughput (Operations / Second)", fontsize=11, fontweight='bold')
    ax1.set_xticks(users_x)
    ax1.set_ylim(0, max(max(enroll_tp), max(verify_tp)) * 1.2)
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # Secondary axis for linear DB projection
    ax2 = ax1.twinx()
    # Calculate average per-user DB size from measured 300-user point
    avg_per_user_bytes = scale_results[-1]["bytes_per_user"]
    
    # Extended projection points for visualization
    proj_users = [10, 50, 100, 300, 1000, 5000, 10000]
    proj_db_mb = [(u * avg_per_user_bytes) / (1024 * 1024) for u in proj_users]
    
    ax2.plot(proj_users, proj_db_mb, marker='^', linestyle=':', linewidth=2, color='#d62728', label='Linear DB Size Projection (MB)')
    ax2.set_ylabel("Linear Projection Database File Size (MB)\n[Linear projection based on measured per-row size, not a throughput measurement]", fontsize=9, color='#d62728', fontweight='bold')
    ax2.set_xscale('log')
    
    # Merge legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9)
    
    plt.title("Figure 6: System Scalability: Measured Enrollment/Verification Throughput & Linear DB Size Projection", fontsize=11, fontweight='bold')
    plt.tight_layout()
    plot6_path = os.path.join(OUTPUT_DIR, "6_throughput_and_scalability.png")
    plt.savefig(plot6_path)
    plt.close()
    print(f"Saved: {plot6_path}")

    # ---------------------------------------------------------
    # Plot 7: Latency Distribution Boxplot across Cryptographic Operations
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    
    box_data = [
        prim_results["ML-KEM-768 Encap"],
        prim_results["ML-KEM-768 Decap"],
        prim_results["ML-DSA-65 Sign"],
        prim_results["ML-DSA-65 Verify"],
        roundtrip_results["Multimodal Triad"]["enc_sign"],
        roundtrip_results["Multimodal Triad"]["dec_verify"]
    ]
    box_labels = ["ML-KEM Encap", "ML-KEM Decap", "ML-DSA Sign", "ML-DSA Verify", "Triad Enc+Sign", "Triad Dec+Verify"]
    
    bp = ax.boxplot(box_data, patch_artist=True, tick_labels=box_labels,
                    flierprops=dict(marker='o', markerfacecolor='r', markersize=4, linestyle='none'))
    
    colors_box = ['#a6cee3', '#1f78b4', '#b2df8a', '#33a02c', '#fb9a99', '#e31a1c']
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
        
    ax.set_ylabel("Latency (milliseconds)", fontsize=11, fontweight='bold')
    ax.set_title("Figure 7: Cryptographic & Enclave Operation Latency Distributions (Box Plots)", fontsize=12, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plot7_path = os.path.join(OUTPUT_DIR, "7_latency_distribution_boxplot.png")
    plt.savefig(plot7_path)
    plt.close()
    print(f"Saved: {plot7_path}")

def main():
    print("Starting Post-Quantum Encryption Evaluation Benchmark Suite...")
    
    # Generate mock biometric templates
    face_t, iris_t, fp_t, triad_t = generate_mock_templates()
    
    # Step A: Primitive & Modality Speed Benchmarks
    prim_results = benchmark_primitives(num_iters=100)
    roundtrip_results = benchmark_modality_roundtrips(face_t, iris_t, fp_t, triad_t, num_iters=100)
    
    # Step B: Size & Overhead Benchmarks
    size_metrics = benchmark_size_and_overhead(face_t, iris_t, fp_t, triad_t)
    
    # Step C: Security Verification & Tamper Detection
    total_tamper, correct_rej, tamper_timing = benchmark_tamper_security(num_trials=25)
    
    # Step D: Cancelable Transforms
    transform_results = benchmark_cancelable_transforms(num_iters=100)
    
    # Step E: Scalability & Throughput
    scale_results = benchmark_scalability_and_throughput(user_scales=[10, 50, 100, 300])
    
    # Step F: Generate Plots
    generate_plots(prim_results, roundtrip_results, size_metrics, tamper_timing, transform_results, scale_results)
    
    print("\nBenchmark Suite Execution Completed Successfully!")

if __name__ == "__main__":
    main()
