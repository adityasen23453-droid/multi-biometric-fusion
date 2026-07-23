import os
import sys
import time
import pickle
import sqlite3
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc

sys.path.append(os.path.abspath("."))
from transformer_fusion_pipeline import BiometricTransformerFusion
import pqc_helper

DB_PATH = "transformer_biometrics_encrypted.db"
CACHE_PATH = "transformer_templates_cache.pkl"
MODEL_PATH = "transformer_model.pt"

def calculate_eer(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2.0
    return float(eer * 100.0), float(thresholds[eer_idx])

def run_sqlite_e2e_benchmark():
    print("=== STEP 5: End-to-End Cross-Transformer Verification via Persistent SQLite DB ===")
    
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"Missing SQLite database: {DB_PATH}")
    if not os.path.exists(CACHE_PATH):
        raise FileNotFoundError(f"Missing cache: {CACHE_PATH}")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Missing PyTorch model: {MODEL_PATH}")

    # 1. Load PyTorch Model
    model = BiometricTransformerFusion(d_model=128)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    model.eval()

    # 2. Load Probes & Evaluation Split from Cache
    with open(CACHE_PATH, "rb") as f:
        cache_data = pickle.load(f)
    raw_gallery = cache_data["gallery"]
    probes_dict = cache_data["probes"]
    
    eval_subjects = sorted(list(raw_gallery.keys()))[60:] # 40 evaluation subjects
    print(f"Evaluation subjects count: {len(eval_subjects)}")

    # 3. Read & Decrypt Gallery Envelopes directly from persistent SQLite DB
    print(f"\nReading & decrypting gallery envelopes from persistent disk file: {DB_PATH}...")
    t0 = time.time()
    
    kem_priv, _ = pqc_helper.generate_kem_keypair()
    _, dsa_pub = pqc_helper.generate_signing_keypair()
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT user_id, modality, kem_ciphertext, nonce, ciphertext, signature, quality_score FROM transformer_biometric_templates")
    rows = cursor.fetchall()
    conn.close()
    
    sqlite_gallery = {}
    tamper_failures = 0
    
    for user_id, modality, kem_ct, nonce, ct, sig, quality in rows:
        subj_num = int(user_id.split("_")[1])
        if subj_num not in sqlite_gallery:
            sqlite_gallery[subj_num] = {"face": {}, "iris": {}, "fingerprint": {}}
            
        payload = {
            "kem_ciphertext": kem_ct,
            "nonce": nonce,
            "ciphertext": ct
        }
        
        # ML-DSA-65 Signature Check
        if not pqc_helper.verify_payload(payload, sig, dsa_pub):
            tamper_failures += 1
            continue
            
        # AES-256-GCM / ML-KEM-768 Decryption
        emb_bytes = pqc_helper.envelope_decrypt(payload, kem_priv)
        emb = pickle.loads(emb_bytes)
        
        sqlite_gallery[subj_num][modality] = {
            "embedding": emb,
            "quality": quality
        }
        
    t1 = time.time()
    print(f"Successfully read & decrypted {len(rows)} rows from SQLite DB in {t1 - t0:.3f} seconds.")
    assert tamper_failures == 0, "Security failure: Tamper check failed during DB read!"

    # 4. Evaluate 4 Combinations: Mode A (Raw .pkl) vs Mode B1 (Real SQLite DB)
    combinations = {
        'face_iris_fp': ['face', 'iris', 'fp'],
        'face_iris': ['face', 'iris'],
        'face_fp': ['face', 'fp'],
        'iris_fp': ['iris', 'fp']
    }

    results = {}

    for combo_key, active_mods in combinations.items():
        print(f"\n--- Evaluating Combination: {combo_key} ({'+'.join(active_mods)}) ---")
        
        modes_data = {
            'Mode A (Raw Cache)': {'gen': [], 'imp': []},
            'Mode B1 (Persistent SQLite DB)': {'gen': [], 'imp': []}
        }
        
        for s in eval_subjects:
            gal_raw = raw_gallery[s]
            gal_sql = sqlite_gallery[s]
            probes = probes_dict[s]
            
            n_probes = min(
                len(probes['face']) if 'face' in active_mods else 99,
                len(probes['iris']) if 'iris' in active_mods else 99,
                len(probes['fingerprint']) if 'fp' in active_mods else 99
            )
            
            # Genuine Trials
            for p_idx in range(n_probes):
                f_p = probes['face'][p_idx].get('embedding') if ('face' in active_mods and p_idx < len(probes['face'])) else None
                i_p = probes['iris'][p_idx].get('embedding') if ('iris' in active_mods and p_idx < len(probes['iris'])) else None
                fp_p = probes['fingerprint'][p_idx].get('embedding') if ('fp' in active_mods and p_idx < len(probes['fingerprint'])) else None
                
                q_f = gal_raw['face'].get('quality') if 'face' in active_mods else None
                q_i = probes['iris'][p_idx].get('quality') if ('iris' in active_mods and p_idx < len(probes['iris'])) else None
                q_fp = probes['fingerprint'][p_idx].get('quality') if ('fp' in active_mods and p_idx < len(probes['fingerprint'])) else None

                # Mode A: Raw Embeddings from .pkl
                f_g_raw = gal_raw['face'].get('embedding') if 'face' in active_mods else None
                i_g_raw = gal_raw['iris'].get('embedding') if 'iris' in active_mods else None
                fp_g_raw = gal_raw['fingerprint'].get('embedding') if 'fp' in active_mods else None
                
                with torch.no_grad():
                    prob_a = model(
                        face_gal=f_g_raw, face_prb=f_p,
                        iris_gal=i_g_raw, iris_prb=i_p,
                        fp_gal=fp_g_raw, fp_prb=fp_p,
                        q_face=q_f, q_iris=q_i, q_fp=q_fp
                    ).item()
                modes_data['Mode A (Raw Cache)']['gen'].append(prob_a)

                # Mode B1: Decrypted Embeddings from Persistent SQLite DB
                f_g_sql = gal_sql['face'].get('embedding') if 'face' in active_mods else None
                i_g_sql = gal_sql['iris'].get('embedding') if 'iris' in active_mods else None
                fp_g_sql = gal_sql['fingerprint'].get('embedding') if 'fp' in active_mods else None

                with torch.no_grad():
                    prob_b1 = model(
                        face_gal=f_g_sql, face_prb=f_p,
                        iris_gal=i_g_sql, iris_prb=i_p,
                        fp_gal=fp_g_sql, fp_prb=fp_p,
                        q_face=q_f, q_iris=q_i, q_fp=q_fp
                    ).item()
                modes_data['Mode B1 (Persistent SQLite DB)']['gen'].append(prob_b1)

            # Impostor Trials
            for other_s in eval_subjects:
                if other_s == s:
                    continue
                other_gal_raw = raw_gallery[other_s]
                other_gal_sql = sqlite_gallery[other_s]
                
                f_p = probes['face'][0].get('embedding') if ('face' in active_mods and len(probes['face']) > 0) else None
                i_p = probes['iris'][0].get('embedding') if ('iris' in active_mods and len(probes['iris']) > 0) else None
                fp_p = probes['fingerprint'][0].get('embedding') if ('fp' in active_mods and len(probes['fingerprint']) > 0) else None
                
                q_f = other_gal_raw['face'].get('quality') if 'face' in active_mods else None
                q_i = probes['iris'][0].get('quality') if ('iris' in active_mods and len(probes['iris']) > 0) else None
                q_fp = probes['fingerprint'][0].get('quality') if ('fp' in active_mods and len(probes['fingerprint']) > 0) else None

                # Mode A Impostor
                o_f_raw = other_gal_raw['face'].get('embedding') if 'face' in active_mods else None
                o_i_raw = other_gal_raw['iris'].get('embedding') if 'iris' in active_mods else None
                o_fp_raw = other_gal_raw['fingerprint'].get('embedding') if 'fp' in active_mods else None

                with torch.no_grad():
                    prob_a_imp = model(
                        face_gal=o_f_raw, face_prb=f_p,
                        iris_gal=o_i_raw, iris_prb=i_p,
                        fp_gal=o_fp_raw, fp_prb=fp_p,
                        q_face=q_f, q_iris=q_i, q_fp=q_fp
                    ).item()
                modes_data['Mode A (Raw Cache)']['imp'].append(prob_a_imp)

                # Mode B1 Impostor from Persistent SQLite DB
                o_f_sql = other_gal_sql['face'].get('embedding') if 'face' in active_mods else None
                o_i_sql = other_gal_sql['iris'].get('embedding') if 'iris' in active_mods else None
                o_fp_sql = other_gal_sql['fingerprint'].get('embedding') if 'fp' in active_mods else None

                with torch.no_grad():
                    prob_b1_imp = model(
                        face_gal=o_f_sql, face_prb=f_p,
                        iris_gal=o_i_sql, iris_prb=i_p,
                        fp_gal=o_fp_sql, fp_prb=fp_p,
                        q_face=q_f, q_iris=q_i, q_fp=q_fp
                    ).item()
                modes_data['Mode B1 (Persistent SQLite DB)']['imp'].append(prob_b1_imp)

        # Compute Metrics
        combo_metrics = {}
        for m_name in ['Mode A (Raw Cache)', 'Mode B1 (Persistent SQLite DB)']:
            g = np.array(modes_data[m_name]['gen'])
            imp = np.array(modes_data[m_name]['imp'])
            
            y_true = np.array([1]*len(g) + [0]*len(imp))
            y_scores = np.concatenate([g, imp])
            
            eer_val, eer_thresh = calculate_eer(y_true, y_scores)
            combo_metrics[m_name] = {'eer': eer_val}
            
        b1_delta_eer = abs(combo_metrics['Mode B1 (Persistent SQLite DB)']['eer'] - combo_metrics['Mode A (Raw Cache)']['eer'])
        print(f"  Mode A (Raw Cache) EER: {combo_metrics['Mode A (Raw Cache)']['eer']:.4f}%")
        print(f"  Mode B1 (Persistent SQLite DB) EER: {combo_metrics['Mode B1 (Persistent SQLite DB)']['eer']:.4f}%")
        print(f"  Persistent SQLite Cryptographic Delta: {b1_delta_eer:.4f}%")
        assert b1_delta_eer < 1e-4, f"Assertion Error: Persistent SQLite DB round-trip caused non-zero delta EER ({b1_delta_eer:.4f}%)!"
        
        results[combo_key] = combo_metrics

    print("\n=== All persistent SQLite DB E2E tests PASSED! Delta EER = 0.0000% across all combinations ===")

if __name__ == '__main__':
    run_sqlite_e2e_benchmark()
