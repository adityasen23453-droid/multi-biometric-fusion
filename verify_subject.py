#!/usr/bin/env python3
"""
Multi-Biometric Fusion Terminal Testing CLI.
Allows users to test the verification system manually by providing one or more biometric images.
Performs 1:1 verification or 1:N identification.
"""

import os
import sys
import random
import argparse
import pickle
import numpy as np
import cv2
import onnxruntime as ort

# Add project directory to Python path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from open_iris_pipeline import OpenIrisPipelineManager, BiometricQualityFailure
from extractors.sourceafis_client import SourceAFISClient
from matchers.sourceafis_matcher import SourceAFISMatcher
from extract_chimeric_face_onnx_embeddings import align_face, preprocess_tensor, get_arcface_embedding
from database_wrapper import BiometricDatabase
import pqc_helper
import cancelable_transforms
from multimodal_fusion_pipeline import (
    MultimodalFusionPipeline,
    compute_face_quality,
    compute_iris_quality,
    compute_fingerprint_quality,
    get_adaptive_weights,
    FLOORS
)
from sklearn.linear_model import LogisticRegression

def fit_calibration_without_enrollment(pipeline):
    """
    Fits the logistic regression classifiers and sets the optimal thresholds
    by reading precomputed templates from the cache file.
    Uses cached calibration parameters if available to avoid repeating the expensive matching search.
    Does not modify/clear the SQLite database.
    """
    cal_cache_path = "multimodal_calibration_cache.pkl"
    db_path = "biometrics_encrypted.db"
    
    # Check if we can load from cache
    use_cache = False
    if os.path.exists(cal_cache_path) and os.path.exists(db_path):
        db_mtime = os.path.getmtime(db_path)
        cache_mtime = os.path.getmtime(cal_cache_path)
        if cache_mtime > db_mtime:
            use_cache = True
            
    if use_cache:
        print(f"Loading cached calibration parameters from {cal_cache_path}...")
        with open(cal_cache_path, "rb") as f:
            cal_data = pickle.load(f)
        pipeline.clf_face = cal_data["clf_face"]
        pipeline.clf_iris = cal_data["clf_iris"]
        pipeline.clf_fp = cal_data["clf_fp"]
        pipeline.thresholds = cal_data["thresholds"]
        pipeline.enclave.update_enclave_parameters(
            pipeline.clf_face, pipeline.clf_iris, pipeline.clf_fp, pipeline.thresholds
        )
        print("Calibration setup complete (loaded from cache).")
        return

    cache_path = "multimodal_templates_cache.pkl"
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Templates cache not found at {cache_path}. Run multimodal_fusion_pipeline.py first.")
        
    print(f"Loading precomputed templates from: {cache_path}")
    with open(cache_path, "rb") as f:
        data = pickle.load(f)
    pipeline.gallery_templates = data["gallery"]
    pipeline.probe_templates = data["probes"]
    
    # Establish calibration split (60 subjects)
    all_subjects = list(range(1, 101))
    random.seed(42)
    random.shuffle(all_subjects)
    calibration_subjects = sorted(all_subjects[:60])
    
    print("Fitting score calibration classifiers on Calibration split...")
    
    print("Pre-decrypting all calibration galleries once...")
    decrypted_galleries = {}
    for i in calibration_subjects:
        gal_name = f"Person_{i:03d}"
        encrypted_gal = pipeline.db.get_templates(gal_name)
        if encrypted_gal:
            decrypted_galleries[i] = pipeline.enclave.decrypt_gallery_templates(encrypted_gal)
            
    # Setup matchers
    afis_client = SourceAFISClient()
    matcher = SourceAFISMatcher(afis_client)
    iris_rec = OpenIrisPipelineManager()
    
    # Parallel arrays to hold genuine and impostor scores
    raw_face_genuine, raw_face_impostor = [], []
    raw_iris_genuine, raw_iris_impostor = [], []
    raw_fp_genuine, raw_fp_impostor = [], []
    
    print("Computing comparison scores on Calibration Set (optimized in-memory)...")
    for i in calibration_subjects:
        decrypted_gal = decrypted_galleries.get(i)
        if not decrypted_gal:
            continue
            
        pr_t = pipeline.probe_templates[i]
        token = f"token_person_{i:03d}"
        
        # Genuine matches
        if "face" in decrypted_gal:
            for p in pr_t["face"]:
                if p["embedding"] is not None:
                    p_transformed = cancelable_transforms.biohash_face(p["embedding"], token)
                    score = float(np.dot(decrypted_gal["face"]["embedding"], p_transformed))
                    raw_face_genuine.append(score)
        if "iris" in decrypted_gal:
            for p in pr_t["iris"]:
                if p["code"] is not None:
                    try:
                        t_code, t_mask = cancelable_transforms.transform_iris(p["code"], p["mask"], token)
                        hd = float(iris_rec.compute_masked_distance(
                            decrypted_gal["iris"]["code"], decrypted_gal["iris"]["mask"],
                            t_code, t_mask
                        ))
                        raw_iris_genuine.append(1.0 - hd)
                    except BiometricQualityFailure:
                        pass
        if "fingerprint" in decrypted_gal:
            for p in pr_t["fingerprint"]:
                if p["template_b64"] is not None:
                    score = float(matcher.match(decrypted_gal["fingerprint"]["template_b64"], p["template_b64"]))
                    raw_fp_genuine.append(score)
                    
        # Impostor matches
        for j in calibration_subjects:
            if j == i:
                continue
            decrypted_gal_other = decrypted_galleries.get(j)
            if not decrypted_gal_other:
                continue
            token_other = f"token_person_{j:03d}"
            
            if "face" in decrypted_gal_other:
                for p in pr_t["face"]:
                    if p["embedding"] is not None:
                        p_transformed = cancelable_transforms.biohash_face(p["embedding"], token_other)
                        score = float(np.dot(decrypted_gal_other["face"]["embedding"], p_transformed))
                        raw_face_impostor.append(score)
            if "iris" in decrypted_gal_other:
                for p in pr_t["iris"]:
                    if p["code"] is not None:
                        try:
                            t_code, t_mask = cancelable_transforms.transform_iris(p["code"], p["mask"], token_other)
                            hd = float(iris_rec.compute_masked_distance(
                                decrypted_gal_other["iris"]["code"], decrypted_gal_other["iris"]["mask"],
                                t_code, t_mask
                            ))
                            raw_iris_impostor.append(1.0 - hd)
                        except BiometricQualityFailure:
                            pass
            if "fingerprint" in decrypted_gal_other:
                for p in pr_t["fingerprint"][:1]:
                    if p["template_b64"] is not None:
                        score = float(matcher.match(decrypted_gal_other["fingerprint"]["template_b64"], p["template_b64"]))
                        raw_fp_impostor.append(score)

    # Fit Logistic Regressions
    X_face = np.concatenate([raw_face_genuine, raw_face_impostor]).reshape(-1, 1)
    y_face = np.concatenate([np.ones(len(raw_face_genuine)), np.zeros(len(raw_face_impostor))])
    pipeline.clf_face = LogisticRegression(solver='liblinear', class_weight='balanced')
    pipeline.clf_face.fit(X_face, y_face)
    print(f"Face Calibration Fit: coef = {pipeline.clf_face.coef_[0][0]:.4f}, intercept = {pipeline.clf_face.intercept_[0]:.4f}")
    
    X_iris = np.concatenate([raw_iris_genuine, raw_iris_impostor]).reshape(-1, 1)
    y_iris = np.concatenate([np.ones(len(raw_iris_genuine)), np.zeros(len(raw_iris_impostor))])
    pipeline.clf_iris = LogisticRegression(solver='liblinear', class_weight='balanced')
    pipeline.clf_iris.fit(X_iris, y_iris)
    print(f"Iris Calibration Fit: coef = {pipeline.clf_iris.coef_[0][0]:.4f}, intercept = {pipeline.clf_iris.intercept_[0]:.4f}")
    
    X_fp = np.concatenate([raw_fp_genuine, raw_fp_impostor]).reshape(-1, 1)
    y_fp = np.concatenate([np.ones(len(raw_fp_genuine)), np.zeros(len(raw_fp_impostor))])
    pipeline.clf_fp = LogisticRegression(solver='liblinear', class_weight='balanced')
    pipeline.clf_fp.fit(X_fp, y_fp)
    print(f"Fingerprint Calibration Fit: coef = {pipeline.clf_fp.coef_[0][0]:.4f}, intercept = {pipeline.clf_fp.intercept_[0]:.4f}")

    # Update enclave with newly fitted classifiers
    pipeline.enclave.update_enclave_parameters(pipeline.clf_face, pipeline.clf_iris, pipeline.clf_fp, pipeline.thresholds)

    # Search thresholds in-memory
    fused_scores_genuine = {'face_iris_fp': [], 'face_iris': [], 'face_fp': [], 'iris_fp': []}
    fused_scores_impostor = {'face_iris_fp': [], 'face_iris': [], 'face_fp': [], 'iris_fp': []}
    
    print("Simulating fusion trials on Calibration Set (optimized in-memory)...")
    
    def verify_and_fuse_fast(decrypted_g, p_face, p_iris_c, p_iris_m, p_fp, q_f, q_i, q_fp_val):
        s_f = np.nan
        s_i = np.nan
        s_fp_val = np.nan
        
        if "face" in decrypted_g and decrypted_g["face"]["embedding"] is not None and p_face is not None:
            s_f = float(np.dot(decrypted_g["face"]["embedding"], p_face))
        if "iris" in decrypted_g and decrypted_g["iris"]["code"] is not None and p_iris_c is not None:
            try:
                hd = float(iris_rec.compute_masked_distance(
                    decrypted_g["iris"]["code"], decrypted_g["iris"]["mask"],
                    p_iris_c, p_iris_m
                ))
                s_i = 1.0 - hd
            except BiometricQualityFailure:
                pass
        if "fingerprint" in decrypted_g and decrypted_g["fingerprint"]["template_b64"] is not None and p_fp is not None:
            s_fp_val = float(matcher.match(decrypted_g["fingerprint"]["template_b64"], p_fp))
            
        act = []
        p_f_val, p_i_val, p_fp_val = np.nan, np.nan, np.nan
        
        if s_f is not None and not np.isnan(s_f):
            p_f_val = float(pipeline.clf_face.predict_proba([[s_f]])[0, 1])
            act.append('face')
        if s_i is not None and not np.isnan(s_i):
            p_i_val = float(pipeline.clf_iris.predict_proba([[s_i]])[0, 1])
            act.append('iris')
        if s_fp_val is not None and not np.isnan(s_fp_val):
            p_fp_val = float(pipeline.clf_fp.predict_proba([[s_fp_val]])[0, 1])
            act.append('fp')
                
        if len(act) < 2:
            return "REJECT", 0.0, "REJECT_COMPROMISED"
            
        c_key = '_'.join(act)
        w = get_adaptive_weights(q_f, q_i, q_fp_val, act)
        
        f_score = 0.0
        if 'face' in act:
            f_score += w['face'] * p_f_val
        if 'iris' in act:
            f_score += w['iris'] * p_i_val
        if 'fp' in act:
            f_score += w['fp'] * p_fp_val
            
        return "MATCH", f_score, c_key

    for i in calibration_subjects:
        decrypted_gal = decrypted_galleries.get(i)
        if not decrypted_gal:
            continue
        pr_t = pipeline.probe_templates[i]
        token_genuine = f"token_person_{i:03d}"
        
        min_len = min(len(pr_t["face"]), len(pr_t["iris"]), len(pr_t["fingerprint"]))
        for idx in range(min(1, min_len)):
            f_p = pr_t["face"][idx] if len(pr_t["face"]) > 0 else {"embedding": None, "quality": 0.0}
            i_p = pr_t["iris"][idx] if len(pr_t["iris"]) > 0 else {"code": None, "mask": None, "quality": 0.0}
            fp_p = pr_t["fingerprint"][idx] if len(pr_t["fingerprint"]) > 0 else {"template_b64": None, "quality": 0.0}
            
            f_t = cancelable_transforms.biohash_face(f_p["embedding"], token_genuine) if f_p["embedding"] is not None else None
            i_code_t, i_mask_t = cancelable_transforms.transform_iris(i_p["code"], i_p["mask"], token_genuine) if i_p["code"] is not None else (None, None)
            fp_t = fp_p["template_b64"]
            
            _, fused_s, combo_key = verify_and_fuse_fast(
                decrypted_gal, f_t, i_code_t, i_mask_t, fp_t,
                f_p["quality"], i_p["quality"], fp_p["quality"]
            )
            if combo_key in fused_scores_genuine and fused_s is not None:
                fused_scores_genuine[combo_key].append(fused_s)
                
        # Impostors
        for j in calibration_subjects:
            if j == i:
                continue
            decrypted_gal_other = decrypted_galleries.get(j)
            if not decrypted_gal_other:
                continue
            token_impostor = f"token_person_{j:03d}"
            
            for idx in range(min(1, min_len)):
                f_p = pr_t["face"][idx] if len(pr_t["face"]) > 0 else {"embedding": None, "quality": 0.0}
                i_p = pr_t["iris"][idx] if len(pr_t["iris"]) > 0 else {"code": None, "mask": None, "quality": 0.0}
                fp_p = pr_t["fingerprint"][idx] if len(pr_t["fingerprint"]) > 0 else {"template_b64": None, "quality": 0.0}
                
                f_t = cancelable_transforms.biohash_face(f_p["embedding"], token_impostor) if f_p["embedding"] is not None else None
                i_code_t, i_mask_t = cancelable_transforms.transform_iris(i_p["code"], i_p["mask"], token_impostor) if i_p["code"] is not None else (None, None)
                fp_t = fp_p["template_b64"]
                
                _, fused_s, combo_key = verify_and_fuse_fast(
                    decrypted_gal_other, f_t, i_code_t, i_mask_t, fp_t,
                    f_p["quality"], i_p["quality"], fp_p["quality"]
                )
                if combo_key in fused_scores_impostor and fused_s is not None:
                    fused_scores_impostor[combo_key].append(fused_s)

    # Optimize thresholds
    for key in pipeline.thresholds.keys():
        imps = fused_scores_impostor[key]
        if len(imps) > 0:
            pipeline.thresholds[key] = pipeline.find_threshold_at_far(imps, 0.001)
        else:
            pipeline.thresholds[key] = 0.65
        print(f"Optimized Threshold for Active Combination '{key}': {pipeline.thresholds[key]:.6f}")

    pipeline.enclave.update_enclave_parameters(pipeline.clf_face, pipeline.clf_iris, pipeline.clf_fp, pipeline.thresholds)
    
    # Save to cache
    cal_data = {
        "clf_face": pipeline.clf_face,
        "clf_iris": pipeline.clf_iris,
        "clf_fp": pipeline.clf_fp,
        "thresholds": pipeline.thresholds
    }
    try:
        with open(cal_cache_path, "wb") as f:
            pickle.dump(cal_data, f)
        print(f"Calibration parameters cached to {cal_cache_path}")
    except Exception as e:
        print(f"Warning: Failed to cache calibration parameters: {e}")
        
    print("Calibration setup complete.")

def main():
    parser = argparse.ArgumentParser(description="Multi-Biometric Fusion Testing CLI")
    parser.add_argument("--face", type=str, help="Path to query Face image (JPG/PNG)")
    parser.add_argument("--iris", type=str, help="Path to query Iris image (JPG/PNG)")
    parser.add_argument("--fingerprint", type=str, help="Path to query Fingerprint image (TIF/JPG/PNG)")
    parser.add_argument("--claimed_id", type=str, help="Subject ID for 1:1 verification (e.g. Person_005). If omitted, runs 1:N identification.")
    args = parser.parse_args()
    
    if not (args.face or args.iris or args.fingerprint):
        parser.print_help()
        sys.exit("\nERROR: You must provide at least one biometric query image (--face, --iris, or --fingerprint).")
        
    # 1. Initialize Pipeline and Load Calibration
    pipeline = MultimodalFusionPipeline()
    try:
        # Fit calibration classifiers (uses cached calibration parameters if available)
        fit_calibration_without_enrollment(pipeline)
    except Exception as e:
        sys.exit(f"ERROR initializing calibration: {e}")
        
    # 2. Perform Query Feature & Quality Extraction
    query_templates = {}
    query_qualities = {"face": 0.0, "iris": 0.0, "fingerprint": 0.0}
    
    print("\n==================================================")
    print("         Extracting Query Biometrics              ")
    print("==================================================")
    
    # Face Extraction
    if args.face:
        if not os.path.exists(args.face):
            sys.exit(f"ERROR: Face file not found at {args.face}")
        try:
            print("Loading Face Analysis Engine and extracting embedding...")
            from insightface.app import FaceAnalysis
            face_app = FaceAnalysis(allowed_modules=['detection'])
            face_app.prepare(ctx_id=-1, det_size=(640, 640))
            
            model_path = os.path.expanduser("~/.insightface/models/buffalo_l/w600k_r50.onnx")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"ArcFace ONNX model missing at {model_path}")
            face_session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
            
            img_f = cv2.imread(args.face)
            if img_f is None:
                raise ValueError("Could not read image using OpenCV.")
            faces = face_app.get(img_f)
            if len(faces) == 0:
                raise ValueError("No faces detected in the image.")
            
            best_face = max(faces, key=lambda x: x.det_score * (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            aligned_patch = align_face(img_f, best_face.kps)
            tensor = preprocess_tensor(aligned_patch)
            emb = get_arcface_embedding(tensor, face_session)
            q_face, _, _ = compute_face_quality(aligned_patch, best_face.det_score)
            
            query_templates["face"] = emb
            query_qualities["face"] = q_face
            print(f"  Face Extracted successfully. Quality: {q_face:.4f}")
        except Exception as e:
            sys.exit(f"ERROR extracting face: {e}")
            
    # Iris Extraction
    if args.iris:
        if not os.path.exists(args.iris):
            sys.exit(f"ERROR: Iris file not found at {args.iris}")
        try:
            print("Loading Iris Extraction Engine (OpenIris) and extracting template...")
            iris_rec = OpenIrisPipelineManager()
            code, mask = iris_rec.generate_biometric_template(args.iris, eye_side="right")
            q_iris, _, _, _ = compute_iris_quality(mask, args.iris, is_failed=False)
            
            query_templates["iris"] = (code, mask)
            query_qualities["iris"] = q_iris
            print(f"  Iris Extracted successfully. Quality: {q_iris:.4f}")
        except Exception as e:
            sys.exit(f"ERROR extracting iris: {e}")
            
    # Fingerprint Extraction
    if args.fingerprint:
        if not os.path.exists(args.fingerprint):
            sys.exit(f"ERROR: Fingerprint file not found at {args.fingerprint}")
        try:
            print("Loading Fingerprint Matching Engine (SourceAFIS) and extracting minutiae...")
            afis_client = SourceAFISClient()
            if not afis_client.enabled:
                raise RuntimeError("SourceAFIS client could not be loaded via JPype.")
            matcher = SourceAFISMatcher(afis_client)
            
            img_fp = cv2.imread(args.fingerprint, cv2.IMREAD_GRAYSCALE)
            if img_fp is None:
                raise ValueError("Could not read fingerprint image using OpenCV.")
            fp_template = afis_client.extract_template(img_fp)
            q_fp, _, _, _ = compute_fingerprint_quality(args.fingerprint)
            
            query_templates["fingerprint"] = fp_template
            query_qualities["fingerprint"] = q_fp
            print(f"  Fingerprint Extracted successfully. Quality: {q_fp:.4f}")
        except Exception as e:
            sys.exit(f"ERROR extracting fingerprint: {e}")
            
    # Resolve matcher and iris_rec instances for matching phase
    if "fingerprint" not in query_templates:
        # Instantiate fallback for matcher signature
        afis_client = SourceAFISClient()
        matcher = SourceAFISMatcher(afis_client)
    if "iris" not in query_templates:
        iris_rec = OpenIrisPipelineManager()
        
    # 3. Match Evaluation
    print("\n==================================================")
    print("               Evaluating Matches                 ")
    print("==================================================")
    
    def process_candidate_match(subject_id):
        """
        Loads the template for subject_id, decrypts in simulated enclave,
        applies cancelable transforms for that subject's token,
        and computes raw, calibrated, and fused matching scores.
        """
        # Fetch enrolled templates
        encrypted_gal = pipeline.db.get_templates(subject_id)
        if not encrypted_gal:
            return None
            
        token = f"token_person_{subject_id.split('_')[1]}"
        
        # Apply transform under target identity token
        f_t = cancelable_transforms.biohash_face(query_templates["face"], token) if "face" in query_templates else None
        
        if "iris" in query_templates:
            code, mask = query_templates["iris"]
            i_code_t, i_mask_t = cancelable_transforms.transform_iris(code, mask, token)
        else:
            i_code_t, i_mask_t = None, None
            
        fp_t = query_templates.get("fingerprint")
        
        # 1. Enclave Multi-Biometric Fusion Match (requires >= 2 active modalities)
        decision, fused_s, combo_key = pipeline.enclave.verify_and_fuse(
            encrypted_gal, f_t, i_code_t, i_mask_t, fp_t,
            query_qualities["face"], query_qualities["iris"], query_qualities["fingerprint"],
            matcher, iris_rec
        )
        
        # Adjust decision using tuned threshold (if verify_and_fuse returned REJECT_COMPROMISED, it stays rejected)
        if combo_key not in ["REJECT_UNCONFIGURED", "REJECT_COMPROMISED"]:
            threshold_applied = pipeline.thresholds[combo_key]
            decision = "MATCH" if fused_s >= threshold_applied else "REJECT"
        else:
            threshold_applied = 1.0
            
        # 2. Modality-specific Raw and Calibrated Match Scores for Debugging/Individual accuracy
        decrypted_gal = pipeline.enclave.decrypt_gallery_templates(encrypted_gal)
        modality_scores = {}
        
        # Face Cosine & Calibration
        if "face" in query_templates and "face" in decrypted_gal:
            raw_s = float(np.dot(decrypted_gal["face"]["embedding"], f_t))
            p_val = float(pipeline.clf_face.predict_proba([[raw_s]])[0, 1])
            modality_scores["face"] = {"raw": raw_s, "calibrated": p_val}
            
        # Iris Hamming & Calibration
        if "iris" in query_templates and "iris" in decrypted_gal:
            try:
                hd = float(iris_rec.compute_masked_distance(
                    decrypted_gal["iris"]["code"], decrypted_gal["iris"]["mask"],
                    i_code_t, i_mask_t
                ))
                raw_s = 1.0 - hd
                p_val = float(pipeline.clf_iris.predict_proba([[raw_s]])[0, 1])
                modality_scores["iris"] = {"raw": raw_s, "calibrated": p_val}
            except BiometricQualityFailure:
                modality_scores["iris"] = {"raw": 0.0, "calibrated": 0.0}
                
        # Fingerprint Minutiae & Calibration
        if "fingerprint" in query_templates and "fingerprint" in decrypted_gal:
            raw_s = float(matcher.match(decrypted_gal["fingerprint"]["template_b64"], fp_t))
            p_val = float(pipeline.clf_fp.predict_proba([[raw_s]])[0, 1])
            modality_scores["fingerprint"] = {"raw": raw_s, "calibrated": p_val}
            
        # Single modality fallback check
        if combo_key in ["REJECT_COMPROMISED", "REJECT_UNCONFIGURED"]:
            active_single = []
            for mod, score_dict in modality_scores.items():
                active_single.append((mod, score_dict["calibrated"]))
            
            if len(active_single) == 1:
                mod_name, p_val = active_single[0]
                combo_key = f"single_{mod_name}"
                fused_s = p_val
                
                # Single-modality step-up / floor thresholds on calibrated probability space
                AUTO_ACCEPT_PROB = 0.85
                FLOOR_PROB = 0.50
                
                if p_val >= AUTO_ACCEPT_PROB:
                    decision = "MATCH"
                    threshold_applied = AUTO_ACCEPT_PROB
                elif p_val >= FLOOR_PROB:
                    decision = "STEP-UP REQUIRED"
                    threshold_applied = FLOOR_PROB
                else:
                    decision = "REJECT"
                    threshold_applied = FLOOR_PROB
                
        return {
            "subject_id": subject_id,
            "fusion_score": fused_s,
            "fusion_decision": decision,
            "fusion_combination": combo_key,
            "fusion_threshold": threshold_applied,
            "modality_scores": modality_scores
        }

    # Run 1:1 Verification
    if args.claimed_id:
        claimed_subject = args.claimed_id
        # Normalize name format to Person_XXX
        if not claimed_subject.startswith("Person_"):
            try:
                num = int(claimed_subject)
                claimed_subject = f"Person_{num:03d}"
            except ValueError:
                sys.exit(f"ERROR: Claimed ID '{args.claimed_id}' is invalid. Use standard name like Person_005.")
                
        res = process_candidate_match(claimed_subject)
        if not res:
            sys.exit(f"ERROR: Enrolled templates for claimed ID '{claimed_subject}' not found in database.")
            
        print(f"\n--- 1:1 Verification Result for claimed identity: {claimed_subject} ---")
        print(f"Multi-Biometric Fusion Outcome:")
        print(f"  Active Modal Combination:   {res['fusion_combination']}")
        print(f"  Fused Score (Probability):  {res['fusion_score']:.6f}")
        print(f"  Combination Threshold:      {res['fusion_threshold']:.6f}")
        print(f"  Decision Outcome:           {res['fusion_decision']}")
        
        # Output explicit acceptance/rejection outcome
        fusion_performed = res['fusion_combination'] in ['face_iris_fp', 'face_iris', 'face_fp', 'iris_fp']
        step_up_required = res['fusion_decision'] == 'STEP-UP REQUIRED'
        
        if res['fusion_decision'] == 'MATCH':
            if fusion_performed:
                print("\n>>> RESULT: User Accepted after performing adaptive score-level fusion <<<")
            else:
                print(f"\n>>> RESULT: User Accepted via single modality fallback ({res['fusion_combination']}) <<<")
        elif step_up_required:
            mod_name = res['fusion_combination'].split('_')[1].upper()
            print(f"\n>>> RESULT: STEP-UP REQUIRED (Borderline {mod_name} similarity) <<<")
            print("  Required Action: Please scan another modality (Fingerprint or Iris) to complete verification.")
        else:
            if fusion_performed:
                print("\n>>> RESULT: User Rejected after performing adaptive score-level fusion <<<")
            elif res['fusion_combination'] == 'REJECT_COMPROMISED':
                print("\n>>> RESULT: User Rejected (Compromised: Insufficient active modalities for fusion) <<<")
            else:
                print(f"\n>>> RESULT: User Rejected via single modality fallback ({res['fusion_combination']}) <<<")
                
        print("\nIndividual Modality Metrics:")
        for mod, score_dict in res["modality_scores"].items():
            print(f"  {mod.capitalize()}:")
            print(f"    Raw Match Similarity:     {score_dict['raw']:.6f}")
            print(f"    Calibrated Probability:   {score_dict['calibrated']:.6f} (Floor threshold: {FLOORS[mod if mod != 'fingerprint' else 'fp']})")
            
    # Run 1:N Identification
    else:
        print("Running 1:N search across all enrolled database subjects...")
        all_results = []
        for i in range(1, 101):
            subj_id = f"Person_{i:03d}"
            res = process_candidate_match(subj_id)
            if res:
                all_results.append(res)
                
        if not all_results:
            sys.exit("ERROR: No enrolled records found in SQLite database.")
            
        # Determine best match using fusion score first, fallback to individual max probability if fusion rejected
        # (This handles the case where less than 2 modalities were provided by the user)
        def get_sort_key(item):
            # If fusion failed due to floor or compromise, sort by max individual modality probability
            if item["fusion_combination"] in ["REJECT_UNCONFIGURED", "REJECT_COMPROMISED"]:
                probs = [v["calibrated"] for v in item["modality_scores"].values()]
                return max(probs) if probs else 0.0
            return item["fusion_score"]
            
        all_results.sort(key=get_sort_key, reverse=True)
        
        # Display Top 5 match candidates
        print("\nTop 5 Match Candidates:")
        print(f"{'Rank':<5} | {'Subject ID':<10} | {'Fused Score':<12} | {'Active Combination':<20} | {'Decision':<10}")
        print("-" * 68)
        for rank, res in enumerate(all_results[:5], 1):
            score_str = f"{res['fusion_score']:.6f}" if res['fusion_combination'] not in ["REJECT_UNCONFIGURED", "REJECT_COMPROMISED"] else "N/A"
            print(f"{rank:<5} | {res['subject_id']:<10} | {score_str:<12} | {res['fusion_combination']:<20} | {res['fusion_decision']:<10}")
            
        # Display best match details
        best = all_results[0]
        print(f"\n--- Best Match Result: {best['subject_id']} ---")
        fusion_performed = best["fusion_combination"] in ['face_iris_fp', 'face_iris', 'face_fp', 'iris_fp']
        step_up_required = best['fusion_decision'] == 'STEP-UP REQUIRED'
        
        if best["fusion_combination"] in ["REJECT_UNCONFIGURED", "REJECT_COMPROMISED"]:
            print("Note: Multi-biometric fusion was bypassed because less than 2 active modalities were present.")
            print("\n>>> RESULT: User Rejected (Compromised/Insufficient Modalities) <<<")
        else:
            print(f"Fusion Score:       {best['fusion_score']:.6f}")
            print(f"Fusion Decision:    {best['fusion_decision']}")
            print(f"Fusion Combination: {best['fusion_combination']}")
            
            if best['fusion_decision'] == 'MATCH':
                if fusion_performed:
                    print("\n>>> RESULT: User Accepted after performing adaptive score-level fusion <<<")
                else:
                    print(f"\n>>> RESULT: User Accepted via single modality fallback ({best['fusion_combination']}) <<<")
            elif step_up_required:
                mod_name = best['fusion_combination'].split('_')[1].upper()
                print(f"\n>>> RESULT: STEP-UP REQUIRED (Borderline {mod_name} similarity) <<<")
                print("  Required Action: Please scan another modality (Fingerprint or Iris) to complete verification.")
            else:
                if fusion_performed:
                    print("\n>>> RESULT: User Rejected after performing adaptive score-level fusion <<<")
                else:
                    print(f"\n>>> RESULT: User Rejected via single modality fallback ({best['fusion_combination']}) <<<")
            
        print("\nBest Match Individual Modality Details:")
        for mod, score_dict in best["modality_scores"].items():
            print(f"  {mod.capitalize()}:")
            print(f"    Raw Match Similarity:     {score_dict['raw']:.6f}")
            print(f"    Calibrated Probability:   {score_dict['calibrated']:.6f} (Floor threshold: {FLOORS[mod if mod != 'fingerprint' else 'fp']})")

if __name__ == "__main__":
    main()
