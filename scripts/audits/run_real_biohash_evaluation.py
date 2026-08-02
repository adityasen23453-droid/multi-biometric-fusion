#!/usr/bin/env python3
"""
Empirical Pre-BioHash vs Post-BioHash Evaluation Script.
Executes real empirical evaluation across Face, Iris, and Fingerprint modalities on real cached embeddings.
"""

import os
import sys
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Import local codebase components confirmed in Step 0
sys.path.append(os.path.abspath("."))
import cancelable_transforms
from open_iris_pipeline import OpenIrisPipelineManager, BiometricQualityFailure
from transformer_fusion_pipeline import compute_eer
from multimodal_fusion_pipeline import get_adaptive_weights
import pqc_helper
from database_wrapper import BiometricDatabase

def cos_sim(a, b):
    if a is None or b is None:
        return np.nan
    a_flat = a.flatten()
    b_flat = b.flatten()
    norm_a = np.linalg.norm(a_flat)
    norm_b = np.linalg.norm(b_flat)
    if norm_a < 1e-9 or norm_b < 1e-9:
        return np.nan
    return float(np.dot(a_flat, b_flat) / (norm_a * norm_b))

def main():
    print("=" * 70)
    print("      EMPIRICAL PRE-BIOHASH VS POST-BIOHASH EVALUATION RUNNER      ")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # STEP 1 — DEFINE THE REAL EVALUATION POPULATION
    # -------------------------------------------------------------------------
    print("\n--- STEP 1: Defining Evaluation Population ---")
    
    # Load multimodal_templates_cache.pkl for OpenIris binary codes/masks and face/fp embeddings
    multi_cache_path = "multimodal_templates_cache.pkl"
    trans_cache_path = "transformer_templates_cache.pkl"

    with open(multi_cache_path, "rb") as f:
        multi_data = pickle.load(f)
    with open(trans_cache_path, "rb") as f:
        trans_data = pickle.load(f)

    gallery_multi = multi_data["gallery"]
    probes_multi = multi_data["probes"]
    
    gallery_trans = trans_data["gallery"]
    probes_trans = trans_data["probes"]

    # Select Subjects 1 to 25 (25 real subjects)
    subject_ids = list(range(1, 26))
    print(f"Selected {len(subject_ids)} real subjects for evaluation: Person_001 to Person_025.")

    genuine_pairs = []
    impostor_pairs = []

    for subj in subject_ids:
        # Genuine: probe from subject vs gallery of subject
        prb_m = probes_multi[subj]
        prb_t = probes_trans[subj]
        min_probes = min(len(prb_m["face"]), len(prb_m["iris"]), len(prb_m["fingerprint"]))
        
        for idx in range(min_probes):
            genuine_pairs.append({
                "gal_subj": subj,
                "prb_subj": subj,
                "face_gal": gallery_multi[subj]["face"],
                "face_prb": prb_m["face"][idx],
                "iris_gal": gallery_multi[subj]["iris"],
                "iris_prb": prb_m["iris"][idx],
                "fp_gal": gallery_trans[subj]["fingerprint"], # DeepPrint 512-D vector
                "fp_prb": prb_t["fingerprint"][idx]
            })

    # Impostor: probe from subject i vs gallery of subject j (i != j)
    for i in subject_ids:
        prb_m = probes_multi[i]
        prb_t = probes_trans[i]
        min_probes = min(len(prb_m["face"]), len(prb_m["iris"]), len(prb_m["fingerprint"]))
        for j in subject_ids:
            if i == j:
                continue
            for idx in range(min_probes):
                impostor_pairs.append({
                    "gal_subj": j,
                    "prb_subj": i,
                    "face_gal": gallery_multi[j]["face"],
                    "face_prb": prb_m["face"][idx],
                    "iris_gal": gallery_multi[j]["iris"],
                    "iris_prb": prb_m["iris"][idx],
                    "fp_gal": gallery_trans[j]["fingerprint"],
                    "fp_prb": prb_t["fingerprint"][idx]
                })

    print(f"Trial Counts:")
    print(f"  Genuine Comparisons:  {len(genuine_pairs)}")
    print(f"  Impostor Comparisons: {len(impostor_pairs)}")
    print(f"  Total Comparisons:   {len(genuine_pairs) + len(impostor_pairs)}")

    # -------------------------------------------------------------------------
    # STEP 2 — COMPUTE PRE-BIOHASH SIMILARITY
    # -------------------------------------------------------------------------
    print("\n--- STEP 2: Computing Pre-BioHash Similarity Scores ---")
    iris_mgr = OpenIrisPipelineManager()

    def compute_pair_scores_pre(pair):
        # Face Cosine Similarity (raw ArcFace 512-D)
        f_gal = pair["face_gal"].get("embedding")
        f_prb = pair["face_prb"].get("embedding")
        s_face = cos_sim(f_gal, f_prb)

        # Iris Similarity (1.0 - Masked Hamming Distance)
        i_gal_code = pair["iris_gal"].get("code")
        i_gal_mask = pair["iris_gal"].get("mask")
        i_prb_code = pair["iris_prb"].get("code")
        i_prb_mask = pair["iris_prb"].get("mask")

        s_iris = np.nan
        if (i_gal_code is not None and i_gal_mask is not None and i_prb_code is not None and i_prb_mask is not None):
            try:
                hd = iris_mgr.compute_masked_distance(i_gal_code, i_gal_mask, i_prb_code, i_prb_mask)
                s_iris = float(1.0 - hd)
            except BiometricQualityFailure:
                s_iris = np.nan

        # Fingerprint Cosine Similarity (raw DeepPrint 512-D)
        fp_gal = pair["fp_gal"].get("embedding")
        fp_prb = pair["fp_prb"].get("embedding")
        s_fp = cos_sim(fp_gal, fp_prb)

        return s_face, s_iris, s_fp

    gen_scores_pre = [compute_pair_scores_pre(p) for p in genuine_pairs]
    imp_scores_pre = [compute_pair_scores_pre(p) for p in impostor_pairs]

    print("\nSanity Check — Pre-BioHash Raw Scores Sample (First 5 Genuine & 5 Impostor):")
    print(f"{'Type':<10} | {'Face Cosine':<12} | {'Iris (1-HD)':<12} | {'Fingerprint Cosine':<18}")
    print("-" * 60)
    for k in range(5):
        sf, si, sfp = gen_scores_pre[k]
        print(f"{'Genuine':<10} | {sf:<12.4f} | {si:<12.4f} | {sfp:<18.4f}")
    for k in range(5):
        sf, si, sfp = imp_scores_pre[k]
        print(f"{'Impostor':<10} | {sf:<12.4f} | {si:<12.4f} | {sfp:<18.4f}")

    # -------------------------------------------------------------------------
    # STEP 3 & 4 — APPLY REAL BIOHASH TRANSFORM & COMPUTE POST-BIOHASH SIMILARITY
    # -------------------------------------------------------------------------
    print("\n--- STEP 3 & 4: Applying Cancelable Transforms & Computing Post-BioHash Scores ---")

    def compute_pair_scores_post(pair):
        gal_token = f"token_person_{pair['gal_subj']:03d}"
        prb_token = f"token_person_{pair['prb_subj']:03d}"

        # Face BioHash
        f_gal = pair["face_gal"].get("embedding")
        f_prb = pair["face_prb"].get("embedding")
        if f_gal is not None and f_prb is not None:
            f_gal_trans = cancelable_transforms.biohash_face(f_gal, gal_token)
            f_prb_trans = cancelable_transforms.biohash_face(f_prb, prb_token)
            s_face = cos_sim(f_gal_trans, f_prb_trans)
        else:
            s_face = np.nan

        # Iris Cancelable Transform (Keyed XOR + Permutations)
        i_gal_code = pair["iris_gal"].get("code")
        i_gal_mask = pair["iris_gal"].get("mask")
        i_prb_code = pair["iris_prb"].get("code")
        i_prb_mask = pair["iris_prb"].get("mask")

        s_iris = np.nan
        if (i_gal_code is not None and i_gal_mask is not None and i_prb_code is not None and i_prb_mask is not None):
            try:
                t_gal_code, t_gal_mask = cancelable_transforms.transform_iris(i_gal_code, i_gal_mask, gal_token)
                t_prb_code, t_prb_mask = cancelable_transforms.transform_iris(i_prb_code, i_prb_mask, prb_token)
                hd = iris_mgr.compute_masked_distance(t_gal_code, t_gal_mask, t_prb_code, t_prb_mask)
                s_iris = float(1.0 - hd)
            except BiometricQualityFailure:
                s_iris = np.nan

        # Fingerprint BioHash (applying 512-D orthonormal projection BioHash to DeepPrint 512-D vectors)
        fp_gal = pair["fp_gal"].get("embedding")
        fp_prb = pair["fp_prb"].get("embedding")
        if fp_gal is not None and fp_prb is not None:
            fp_gal_trans = cancelable_transforms.biohash_face(fp_gal, gal_token)
            fp_prb_trans = cancelable_transforms.biohash_face(fp_prb, prb_token)
            s_fp = cos_sim(fp_gal_trans, fp_prb_trans)
        else:
            s_fp = np.nan

        return s_face, s_iris, s_fp

    gen_scores_post = [compute_pair_scores_post(p) for p in genuine_pairs]
    imp_scores_post = [compute_pair_scores_post(p) for p in impostor_pairs]

    print("\nSanity Check — Post-BioHash Scores Sample (First 5 Genuine & 5 Impostor):")
    print(f"{'Type':<10} | {'Face BioHash':<12} | {'Iris Transformed':<16} | {'Fingerprint BioHash':<18}")
    print("-" * 65)
    for k in range(5):
        sf, si, sfp = gen_scores_post[k]
        print(f"{'Genuine':<10} | {sf:<12.4f} | {si:<16.4f} | {sfp:<18.4f}")
    for k in range(5):
        sf, si, sfp = imp_scores_post[k]
        print(f"{'Impostor':<10} | {sf:<12.4f} | {si:<16.4f} | {sfp:<18.4f}")

    # -------------------------------------------------------------------------
    # STEP 5 — COMPUTE EER SEPARATELY: PRE vs POST, PER MODALITY
    # -------------------------------------------------------------------------
    print("\n--- STEP 5: Equal Error Rate (EER) Per Modality (Pre vs Post) ---")

    def extract_modality_arrays(scores_list, mod_idx):
        return np.array([s[mod_idx] for s in scores_list if not np.isnan(s[mod_idx])])

    modalities = [("Face (ArcFace)", 0), ("Iris (OpenIris)", 1), ("Fingerprint (DeepPrint)", 2)]
    eer_summary = []

    for name, idx in modalities:
        gen_pre = extract_modality_arrays(gen_scores_pre, idx)
        imp_pre = extract_modality_arrays(imp_scores_pre, idx)
        eer_pre, thresh_pre, _, _, _ = compute_eer(gen_pre, imp_pre)

        gen_post = extract_modality_arrays(gen_scores_post, idx)
        imp_post = extract_modality_arrays(imp_scores_post, idx)
        eer_post, thresh_post, _, _, _ = compute_eer(gen_post, imp_post)

        delta = (eer_post - eer_pre) * 100.0
        eer_summary.append({
            "Modality": name,
            "Pre-BioHash EER (%)": f"{eer_pre * 100:.4f}%",
            "Post-BioHash EER (%)": f"{eer_post * 100:.4f}%",
            "Delta EER (% points)": f"{delta:+.4f}%"
        })

    df_eer = pd.DataFrame(eer_summary)
    print("\nPER-MODALITY EER COMPARISON TABLE:")
    print(df_eer.to_string(index=False))

    # -------------------------------------------------------------------------
    # STEP 6 — FUSE AND COMPUTE FUSED EER: PRE vs POST
    # -------------------------------------------------------------------------
    print("\n--- STEP 6: Score-Level Fusion Calibration & Fused EER ---")
    print("Fitting TWO SEPARATE LogisticRegression instances per modality on this run's own data...")

    # Build training matrices for Pre-BioHash
    gen_f_pre = extract_modality_arrays(gen_scores_pre, 0)
    imp_f_pre = extract_modality_arrays(imp_scores_pre, 0)
    X_f_pre = np.concatenate([gen_f_pre, imp_f_pre]).reshape(-1, 1)
    y_f_pre = np.concatenate([np.ones(len(gen_f_pre)), np.zeros(len(imp_f_pre))])

    gen_i_pre = extract_modality_arrays(gen_scores_pre, 1)
    imp_i_pre = extract_modality_arrays(imp_scores_pre, 1)
    X_i_pre = np.concatenate([gen_i_pre, imp_i_pre]).reshape(-1, 1)
    y_i_pre = np.concatenate([np.ones(len(gen_i_pre)), np.zeros(len(imp_i_pre))])

    gen_fp_pre = extract_modality_arrays(gen_scores_pre, 2)
    imp_fp_pre = extract_modality_arrays(imp_scores_pre, 2)
    X_fp_pre = np.concatenate([gen_fp_pre, imp_fp_pre]).reshape(-1, 1)
    y_fp_pre = np.concatenate([np.ones(len(gen_fp_pre)), np.zeros(len(imp_fp_pre))])

    # Fit PRE-BioHash Classifiers
    clf_face_pre = LogisticRegression(solver='liblinear', class_weight='balanced')
    clf_face_pre.fit(X_f_pre, y_f_pre)

    clf_iris_pre = LogisticRegression(solver='liblinear', class_weight='balanced')
    clf_iris_pre.fit(X_i_pre, y_i_pre)

    clf_fp_pre = LogisticRegression(solver='liblinear', class_weight='balanced')
    clf_fp_pre.fit(X_fp_pre, y_fp_pre)

    print(f"Pre-BioHash Calibrators Fitted:")
    print(f"  Face: Coef={clf_face_pre.coef_[0][0]:.4f}, Intercept={clf_face_pre.intercept_[0]:.4f}")
    print(f"  Iris: Coef={clf_iris_pre.coef_[0][0]:.4f}, Intercept={clf_iris_pre.intercept_[0]:.4f}")
    print(f"  FP:   Coef={clf_fp_pre.coef_[0][0]:.4f}, Intercept={clf_fp_pre.intercept_[0]:.4f}")

    # Build training matrices for Post-BioHash
    gen_f_post = extract_modality_arrays(gen_scores_post, 0)
    imp_f_post = extract_modality_arrays(imp_scores_post, 0)
    X_f_post = np.concatenate([gen_f_post, imp_f_post]).reshape(-1, 1)
    y_f_post = np.concatenate([np.ones(len(gen_f_post)), np.zeros(len(imp_f_post))])

    gen_i_post = extract_modality_arrays(gen_scores_post, 1)
    imp_i_post = extract_modality_arrays(imp_scores_post, 1)
    X_i_post = np.concatenate([gen_i_post, imp_i_post]).reshape(-1, 1)
    y_i_post = np.concatenate([np.ones(len(gen_i_post)), np.zeros(len(imp_i_post))])

    gen_fp_post = extract_modality_arrays(gen_scores_post, 2)
    imp_fp_post = extract_modality_arrays(imp_scores_post, 2)
    X_fp_post = np.concatenate([gen_fp_post, imp_fp_post]).reshape(-1, 1)
    y_fp_post = np.concatenate([np.ones(len(gen_fp_post)), np.zeros(len(imp_fp_post))])

    # Fit POST-BioHash Classifiers
    clf_face_post = LogisticRegression(solver='liblinear', class_weight='balanced')
    clf_face_post.fit(X_f_post, y_f_post)

    clf_iris_post = LogisticRegression(solver='liblinear', class_weight='balanced')
    clf_iris_post.fit(X_i_post, y_i_post)

    clf_fp_post = LogisticRegression(solver='liblinear', class_weight='balanced')
    clf_fp_post.fit(X_fp_post, y_fp_post)

    print(f"\nPost-BioHash Calibrators Fitted:")
    print(f"  Face: Coef={clf_face_post.coef_[0][0]:.4f}, Intercept={clf_face_post.intercept_[0]:.4f}")
    print(f"  Iris: Coef={clf_iris_post.coef_[0][0]:.4f}, Intercept={clf_iris_post.intercept_[0]:.4f}")
    print(f"  FP:   Coef={clf_fp_post.coef_[0][0]:.4f}, Intercept={clf_fp_post.intercept_[0]:.4f}")

    # Helper function for quality-weighted fusion with Option (b): Enforcing p >= 0.15 floor filter
    def fuse_scores(s_face, s_iris, s_fp, clf_face, clf_iris, clf_fp, q_face=1.0, q_iris=1.0, q_fp=1.0):
        active = []
        p_dict = {}

        if s_face is not None and not np.isnan(s_face):
            p_f = float(clf_face.predict_proba([[s_face]])[0, 1])
            if p_f >= 0.15: # Floor constraint
                active.append("face")
                p_dict["face"] = p_f

        if s_iris is not None and not np.isnan(s_iris):
            p_i = float(clf_iris.predict_proba([[s_iris]])[0, 1])
            if p_i >= 0.15: # Floor constraint
                active.append("iris")
                p_dict["iris"] = p_i

        if s_fp is not None and not np.isnan(s_fp):
            p_fp = float(clf_fp.predict_proba([[s_fp]])[0, 1])
            if p_fp >= 0.15: # Floor constraint
                active.append("fp")
                p_dict["fp"] = p_fp

        if len(active) < 2:
            return 0.0

        weights = get_adaptive_weights(q_face, q_iris, q_fp, active)
        fused = sum(weights[m] * p_dict[m] for m in active)
        return fused

    # Fuse Pre-BioHash Scores
    fused_gen_pre = np.array([fuse_scores(sf, si, sfp, clf_face_pre, clf_iris_pre, clf_fp_pre) for sf, si, sfp in gen_scores_pre])
    fused_imp_pre = np.array([fuse_scores(sf, si, sfp, clf_face_pre, clf_iris_pre, clf_fp_pre) for sf, si, sfp in imp_scores_pre])
    fused_eer_pre, _, _, _, _ = compute_eer(fused_gen_pre, fused_imp_pre)

    # Fuse Post-BioHash Scores
    fused_gen_post = np.array([fuse_scores(sf, si, sfp, clf_face_post, clf_iris_post, clf_fp_post) for sf, si, sfp in gen_scores_post])
    fused_imp_post = np.array([fuse_scores(sf, si, sfp, clf_face_post, clf_iris_post, clf_fp_post) for sf, si, sfp in imp_scores_post])
    fused_eer_post, _, _, _, _ = compute_eer(fused_gen_post, fused_imp_post)

    print("\nFUSED SCORE-LEVEL EER RESULTS:")
    print(f"  Pre-BioHash Fused EER:  {fused_eer_pre * 100:.4f}%")
    print(f"  Post-BioHash Fused EER: {fused_eer_post * 100:.4f}%")
    print(f"  Delta Fused EER:        {(fused_eer_post - fused_eer_pre) * 100:+.4f}% points")

    # -------------------------------------------------------------------------
    # STEP 7 — SPEED AND SIZE BENCHMARKS
    # -------------------------------------------------------------------------
    print("\n--- STEP 7: Speed and Size Benchmarks ---")
    
    # 1. Timing Benchmarks (100+ iterations)
    N_ITERS = 200
    token = "test_benchmark_token_100"
    emb_512 = np.random.default_rng(42).normal(0, 1, 512).astype(np.float32)
    emb_512 = emb_512 / np.linalg.norm(emb_512)

    # Cache miss (projection matrix generation)
    times_miss = []
    for it in range(N_ITERS):
        cancelable_transforms.clear_projection_cache()
        t0 = time.perf_counter()
        _ = cancelable_transforms.biohash_face(emb_512, f"token_miss_{it}")
        t1 = time.perf_counter()
        times_miss.append((t1 - t0) * 1000.0) # in ms

    # Cache hit (projection matrix reused)
    cancelable_transforms.clear_projection_cache()
    _ = cancelable_transforms.biohash_face(emb_512, token) # Warmup cache
    times_hit = []
    for _ in range(N_ITERS):
        t0 = time.perf_counter()
        _ = cancelable_transforms.biohash_face(emb_512, token)
        t1 = time.perf_counter()
        times_hit.append((t1 - t0) * 1000.0) # in ms

    print(f"BioHash 512-D Projection Performance ({N_ITERS} iterations):")
    print(f"  Cache Miss (Generation + Projection):")
    print(f"    Mean: {np.mean(times_miss):.4f} ms | Std: {np.std(times_miss):.4f} ms | Min: {np.min(times_miss):.4f} ms | Max: {np.max(times_miss):.4f} ms")
    print(f"  Cache Hit  (Cached Matrix Application):")
    print(f"    Mean: {np.mean(times_hit):.4f} ms | Std: {np.std(times_hit):.4f} ms | Min: {np.min(times_hit):.4f} ms | Max: {np.max(times_hit):.4f} ms")

    # 2. Serialized Byte Size Benchmarks
    raw_face_bytes = len(pickle.dumps(emb_512))
    trans_face_bytes = len(pickle.dumps(cancelable_transforms.biohash_face(emb_512, token)))

    raw_iris_code = np.random.choice([True, False], size=(16, 256, 2))
    raw_iris_mask = np.random.choice([True, False], size=(16, 256, 2))
    raw_iris_bytes = len(pickle.dumps({"code": [raw_iris_code], "mask": [raw_iris_mask]}))
    t_code, t_mask = cancelable_transforms.transform_iris([raw_iris_code], [raw_iris_mask], token)
    trans_iris_bytes = len(pickle.dumps({"code": t_code, "mask": t_mask}))

    print(f"\nSerialized Byte Sizes (pickle.dumps):")
    print(f"  Face 512-D Vector:       Raw = {raw_face_bytes} bytes | Transformed = {trans_face_bytes} bytes")
    print(f"  Iris Code/Mask Pair:    Raw = {raw_iris_bytes} bytes | Transformed = {trans_iris_bytes} bytes")

    # -------------------------------------------------------------------------
    # STEP 8 — STORE RESULTS IN ENCRYPTED DATABASE
    # -------------------------------------------------------------------------
    print("\n--- STEP 8: Storing Results into Encrypted SQLite Database ---")
    db_file = "biometrics_encrypted_eval_test.db"
    if os.path.exists(db_file):
        os.remove(db_file)

    db = BiometricDatabase(db_path=db_file)
    db.clear_database()

    kem_priv, kem_pub = pqc_helper.generate_kem_keypair()
    dsa_priv, dsa_pub = pqc_helper.generate_signing_keypair()

    import uuid
    stored_count = 0

    for s_id in range(1, 6):
        subj_name = f"Person_{s_id:03d}"
        db.enroll_user(subj_name)
        user_tok = f"token_person_{s_id:03d}"

        # Face
        raw_f = gallery_trans[s_id]["face"].get("embedding")
        if raw_f is not None:
            t_f = cancelable_transforms.biohash_face(raw_f, user_tok)
            payload = pqc_helper.envelope_encrypt(pickle.dumps({"embedding": t_f}), kem_pub)
            sig = pqc_helper.sign_payload(payload, dsa_priv)
            db.store_template(str(uuid.uuid4()), subj_name, "face", payload["kem_ciphertext"], payload["nonce"], payload["ciphertext"], sig, 0.85)
            stored_count += 1

        # Iris
        raw_i_c = gallery_multi[s_id]["iris"].get("code")
        raw_i_m = gallery_multi[s_id]["iris"].get("mask")
        if raw_i_c is not None and raw_i_m is not None:
            t_c, t_m = cancelable_transforms.transform_iris(raw_i_c, raw_i_m, user_tok)
            payload = pqc_helper.envelope_encrypt(pickle.dumps({"code": t_c, "mask": t_m}), kem_pub)
            sig = pqc_helper.sign_payload(payload, dsa_priv)
            db.store_template(str(uuid.uuid4()), subj_name, "iris", payload["kem_ciphertext"], payload["nonce"], payload["ciphertext"], sig, 0.80)
            stored_count += 1

    db.close()
    print(f"Successfully stored {stored_count} encrypted templates for 5 test subjects in {db_file}.")
    print("\n" + "=" * 70)
    print("      ALL EVALUATION STEPS COMPLETED CLEANLY WITH REAL EMPIRICAL RESULTS      ")
    print("=" * 70)

if __name__ == "__main__":
    main()
