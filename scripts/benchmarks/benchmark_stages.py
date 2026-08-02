#!/usr/bin/env python3
import os
import sys
import time
import pickle
import numpy as np
import cv2
import psycopg2
import onnxruntime as ort

# Ensure local import paths work
sys.path.append(os.path.abspath("."))
import pqc_helper
import cancelable_transforms
from open_iris_pipeline import OpenIrisPipelineManager
from extractors.sourceafis_client import SourceAFISClient
from extract_chimeric_face_onnx_embeddings import align_face, preprocess_tensor, get_arcface_embedding
from insightface.app import FaceAnalysis

# Configuration
NUM_RUNS = 20
DB_URI = "postgresql://adity@localhost:5433/postgres"

# Modality Image Paths
FACE_IMG = "Chimeric_Dataset_Noisy/testing/Person_001/face_01.jpg"
IRIS_IMG = "Chimeric_Dataset_Noisy/testing/Person_001/iris_R_1.jpg"
FP_IMG = "Chimeric_Dataset_Noisy/testing/Person_001/fingerprint_1.tif"

def print_stats(name, timings):
    arr = np.array(timings) * 1000.0  # convert to ms
    print(f"  {name:<25}: {np.mean(arr):.4f} ms ± {np.std(arr):.4f} ms (median: {np.median(arr):.4f} ms)")
    return np.mean(arr), np.std(arr)

def main():
    print("==================================================")
    print("      Starting Modality Latency Benchmark         ")
    print("==================================================")
    
    # 1. Initialize Engines
    print("Initializing Engines...")
    face_app = FaceAnalysis(allowed_modules=['detection'])
    face_app.prepare(ctx_id=-1, det_size=(640, 640))
    
    face_session = ort.InferenceSession(
        os.path.expanduser("~/.insightface/models/buffalo_l/w600k_r50.onnx"),
        providers=['CPUExecutionProvider']
    )
    
    iris_rec = OpenIrisPipelineManager()
    
    afis_client = SourceAFISClient()
    if not afis_client.enabled:
        print("ERROR: SourceAFIS client failed to initialize.")
        sys.exit(1)
        
    # Generate cryptographic keys
    kem_priv, kem_pub = pqc_helper.generate_kem_keypair()
    dsa_priv, dsa_pub = pqc_helper.generate_signing_keypair()
    
    # Connect to PostgreSQL
    print("Connecting to PostgreSQL at 5433...")
    pg_conn = psycopg2.connect(DB_URI)
    pg_conn.autocommit = True
    cursor = pg_conn.cursor()
    
    # Pre-load images
    print("Loading test images...")
    img_face = cv2.imread(FACE_IMG)
    img_iris_path = IRIS_IMG
    img_fp = cv2.imread(FP_IMG, cv2.IMREAD_GRAYSCALE)
    
    if img_face is None or img_fp is None:
        print("ERROR: Test images not found!")
        sys.exit(1)
        
    print("\nWarmup runs...")
    # Run once to ensure all JIT compiling and lazy initialization are finished
    # Face
    faces = face_app.get(img_face)
    best_face = max(faces, key=lambda x: x.det_score * (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    aligned_patch = align_face(img_face, best_face.kps)
    tensor = preprocess_tensor(aligned_patch)
    face_emb = get_arcface_embedding(tensor, face_session)
    # Iris
    iris_code, iris_mask = iris_rec.generate_biometric_template(img_iris_path, eye_side="right")
    # Fingerprint
    fp_template = afis_client.extract_template(img_fp)
    
    token = "token_person_001"
    
    # Store timing results
    results = {}
    
    for modality in ["face", "iris", "fingerprint"]:
        print(f"\nBenchmarking {modality.upper()} Modality...")
        
        # Prepare inputs and data sizes
        if modality == "face":
            raw_data = face_emb
            trans_data = cancelable_transforms.biohash_face(face_emb, token)
            serialized = pickle.dumps({"embedding": trans_data, "quality": 1.0})
        elif modality == "iris":
            raw_data = (iris_code, iris_mask)
            t_code, t_mask = cancelable_transforms.transform_iris(iris_code, iris_mask, token)
            trans_data = (t_code, t_mask)
            serialized = pickle.dumps({"code": t_code, "mask": t_mask, "quality": 1.0})
        else: # fingerprint
            raw_data = fp_template
            trans_data = fp_template # Option A: no transform
            serialized = pickle.dumps({"template_b64": trans_data, "quality": 1.0})
            
        # 1. Feature Extraction
        t_feat = []
        for _ in range(NUM_RUNS):
            t0 = time.perf_counter()
            if modality == "face":
                faces = face_app.get(img_face)
                best_face = max(faces, key=lambda x: x.det_score * (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
                aligned_patch = align_face(img_face, best_face.kps)
                tensor = preprocess_tensor(aligned_patch)
                _ = get_arcface_embedding(tensor, face_session)
            elif modality == "iris":
                _, _ = iris_rec.generate_biometric_template(img_iris_path, eye_side="right")
            else:
                _ = afis_client.extract_template(img_fp)
            t_feat.append(time.perf_counter() - t0)
            
        # 2. Cancelable Transform
        t_trans = []
        for _ in range(NUM_RUNS):
            t0 = time.perf_counter()
            if modality == "face":
                _ = cancelable_transforms.biohash_face(face_emb, token)
            elif modality == "iris":
                _, _ = cancelable_transforms.transform_iris(iris_code, iris_mask, token)
            else:
                pass # fingerprint Option A: 0.0 latency
            t_trans.append(time.perf_counter() - t0 if modality != "fingerprint" else 0.0)
            
        # 3. Envelope Encryption
        t_encrypt = []
        for _ in range(NUM_RUNS):
            t0 = time.perf_counter()
            payload = pqc_helper.envelope_encrypt(serialized, kem_pub)
            t_encrypt.append(time.perf_counter() - t0)
            
        # 4. Signing
        t_sign = []
        # Pre-generate payload to avoid encryption overhead in loop
        payload = pqc_helper.envelope_encrypt(serialized, kem_pub)
        for _ in range(NUM_RUNS):
            t0 = time.perf_counter()
            sig = pqc_helper.sign_payload(payload, dsa_priv)
            t_sign.append(time.perf_counter() - t0)
            
        # 5. DB Write
        t_db_write = []
        import uuid
        for i in range(NUM_RUNS):
            user_uuid = str(uuid.uuid4())
            template_uuid = str(uuid.uuid4())
            t0 = time.perf_counter()
            # Write transaction
            cursor.execute("INSERT INTO users (user_id) VALUES (%s);", (user_uuid,))
            cursor.execute("""
                INSERT INTO biometric_templates 
                (template_id, user_id, modality, kem_ciphertext, nonce, ciphertext, signature, quality_score)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
            """, (template_uuid, user_uuid, modality, payload["kem_ciphertext"], payload["nonce"], payload["ciphertext"], sig, 1.0))
            t_db_write.append(time.perf_counter() - t0)
            
        # 6. DB Read
        t_db_read = []
        # Query by template_uuid
        for i in range(NUM_RUNS):
            t0 = time.perf_counter()
            cursor.execute("""
                SELECT modality, kem_ciphertext, nonce, ciphertext, signature, quality_score
                FROM biometric_templates
                WHERE template_id = %s;
            """, (template_uuid,))
            _ = cursor.fetchone()
            t_db_read.append(time.perf_counter() - t0)
            
        # 7. Envelope Decryption
        t_decrypt = []
        for _ in range(NUM_RUNS):
            t0 = time.perf_counter()
            _ = pqc_helper.envelope_decrypt(payload, kem_priv)
            t_decrypt.append(time.perf_counter() - t0)
            
        # 8. Signature Verification
        t_verify_sig = []
        for _ in range(NUM_RUNS):
            t0 = time.perf_counter()
            _ = pqc_helper.verify_payload(payload, sig, dsa_pub)
            t_verify_sig.append(time.perf_counter() - t0)
            
        # Print Stats
        print(f"Latency Breakdown (over {NUM_RUNS} runs):")
        m_feat, s_feat = print_stats("1. Feature Extraction", t_feat)
        m_trans, s_trans = print_stats("2. Cancelable Transform", t_trans)
        m_enc, s_enc = print_stats("3. Envelope Encryption", t_encrypt)
        m_sign, s_sign = print_stats("4. ML-DSA-65 Signing", t_sign)
        m_db_w, s_db_w = print_stats("5. DB Write (Postgres)", t_db_write)
        m_db_r, s_db_r = print_stats("6. DB Read (Postgres)", t_db_read)
        m_dec, s_dec = print_stats("7. Envelope Decryption", t_decrypt)
        m_ver, s_ver = print_stats("8. Signature Verification", t_verify_sig)
        
        results[modality] = {
            "feat": (m_feat, s_feat),
            "trans": (m_trans, s_trans),
            "enc": (m_enc, s_enc),
            "sign": (m_sign, s_sign),
            "db_w": (m_db_w, s_db_w),
            "db_r": (m_db_r, s_db_r),
            "dec": (m_dec, s_dec),
            "ver": (m_ver, s_ver)
        }

    # Print markdown summary table
    print("\n\nMarkdown Summary Table for Final Report:")
    print("| Modality | Feature Ext. (ms) | Transform (ms) | Encrypt (ms) | Sign (ms) | DB Write (ms) | DB Read (ms) | Decrypt (ms) | Verify Sig (ms) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for mod in ["face", "iris", "fingerprint"]:
        r = results[mod]
        print(f"| **{mod.capitalize()}** "
              f"| {r['feat'][0]:.3f} ± {r['feat'][1]:.3f} "
              f"| {r['trans'][0]:.3f} ± {r['trans'][1]:.3f} "
              f"| {r['enc'][0]:.3f} ± {r['enc'][1]:.3f} "
              f"| {r['sign'][0]:.3f} ± {r['sign'][1]:.3f} "
              f"| {r['db_w'][0]:.3f} ± {r['db_w'][1]:.3f} "
              f"| {r['db_r'][0]:.3f} ± {r['db_r'][1]:.3f} "
              f"| {r['dec'][0]:.3f} ± {r['dec'][1]:.3f} "
              f"| {r['ver'][0]:.3f} ± {r['ver'][1]:.3f} |")
              
    pg_conn.close()

if __name__ == "__main__":
    main()
