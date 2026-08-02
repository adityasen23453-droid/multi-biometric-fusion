import os
import sys
import time
import pickle
import sqlite3
import numpy as np

sys.path.append(os.path.abspath("."))
import pqc_helper

DB_PATH = "transformer_biometrics_encrypted.db"
CACHE_PATH = "transformer_templates_cache.pkl"

def enroll_transformer_templates():
    print("=== STEP 2 & 3: Enrolling Cross-Transformer Templates into SQLite Database ===")
    
    if not os.path.exists(CACHE_PATH):
        raise FileNotFoundError(f"Missing required cache file: {CACHE_PATH}")
        
    # 1. Get/Generate PQC Keys using pqc_helper
    print("Initializing Post-Quantum Cryptographic Keys (ML-KEM-768 & ML-DSA-65)...")
    kem_priv, kem_pub = pqc_helper.generate_kem_keypair()
    dsa_priv, dsa_pub = pqc_helper.generate_signing_keypair()
    print("PQC Keypairs initialized successfully.")

    # 2. Create SQLite Database Schema
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY,
        user_name TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS transformer_biometric_templates (
        template_id TEXT PRIMARY KEY,
        user_id TEXT REFERENCES users(user_id),
        modality TEXT CHECK (modality IN ('face', 'iris', 'fingerprint')),
        kem_ciphertext BLOB NOT NULL,
        nonce BLOB NOT NULL,
        ciphertext BLOB NOT NULL,
        signature BLOB NOT NULL,
        quality_score REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)
    
    conn.commit()
    print(f"Created SQLite schema in {DB_PATH}.")

    # 3. Load Gallery Templates from Cache
    with open(CACHE_PATH, "rb") as f:
        cache_data = pickle.load(f)
        
    gallery = cache_data["gallery"]
    subjects = sorted(list(gallery.keys()))
    
    print(f"Ingesting & encrypting gallery templates for {len(subjects)} subjects...")
    
    total_enrolled = 0
    t0 = time.time()
    
    for subj_num in subjects:
        user_id = f"Person_{subj_num:03d}"
        user_name = f"Subject_{subj_num:03d}"
        
        # Insert user
        cursor.execute("INSERT OR REPLACE INTO users (user_id, user_name) VALUES (?, ?)", (user_id, user_name))
        
        gal = gallery[subj_num]
        
        for modality in ["face", "iris", "fingerprint"]:
            emb = gal[modality].get("embedding")
            quality = float(gal[modality].get("quality", 1.0))
            
            if emb is None:
                continue
                
            template_id = f"{user_id}_{modality}_gal"
            
            # Serialize & Encrypt using AES-256-GCM + ML-KEM-768
            emb_bytes = pickle.dumps(emb)
            payload = pqc_helper.envelope_encrypt(emb_bytes, kem_pub)
            
            # Sign using ML-DSA-65
            sig = pqc_helper.sign_payload(payload, dsa_priv)
            
            cursor.execute("""
            INSERT OR REPLACE INTO transformer_biometric_templates (
                template_id, user_id, modality,
                kem_ciphertext, nonce, ciphertext, signature, quality_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                template_id, user_id, modality,
                payload["kem_ciphertext"],
                payload["nonce"],
                payload["ciphertext"],
                sig,
                quality
            ))
            total_enrolled += 1
            
    conn.commit()
    t1 = time.time()
    
    # 4. Verify Row Count
    cursor.execute("SELECT COUNT(*) FROM transformer_biometric_templates")
    row_count = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM users")
    user_count = cursor.fetchone()[0]
    
    conn.close()
    
    db_size = os.path.getsize(DB_PATH) / (1024 * 1024)
    print("\n=== Enrollment Completed Successfully ===")
    print(f"Database File: {DB_PATH} ({db_size:.2f} MB)")
    print(f"Enrolled Users: {user_count}")
    print(f"Enrolled Templates: {row_count} rows (Expected: {len(subjects)} x 3 = {len(subjects)*3})")
    print(f"Total Enrollment Time: {t1 - t0:.2f} seconds")

if __name__ == "__main__":
    enroll_transformer_templates()
