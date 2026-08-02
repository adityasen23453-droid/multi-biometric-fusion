#!/usr/bin/env python3
"""
Multi-Biometric Cross-Transformer Fusion Terminal Verification CLI.
Enables 1:1 verification and 1:N identification testing.
Supports raw biometric images (with real-time extraction) or cached probe templates.
"""

import os
import sys
import argparse
import pickle
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import cv2
import onnxruntime as ort
from PIL import Image

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath("OpenSourceIrisRecognition/methods/ArcIris/Python"))

from transformer_fusion_pipeline import BiometricTransformerFusion
from extract_chimeric_face_onnx_embeddings import align_face, preprocess_tensor, get_arcface_embedding
from open_iris_pipeline import OpenIrisPipelineManager, BiometricQualityFailure
from multimodal_fusion_pipeline import compute_face_quality, compute_iris_quality, compute_fingerprint_quality

def train_and_save_weights(cache_path, weights_path):
    print("\nTrained model checkpoint not found. Training model in memory first (15 epochs)...")
    with open(cache_path, "rb") as f:
        data = pickle.load(f)
        
    gallery = data["gallery"]
    probes = data["probes"]
    
    all_subjects = list(range(1, 101))
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    random.shuffle(all_subjects)
    train_subjects = sorted(all_subjects[:60])
    
    model = BiometricTransformerFusion(d_model=128)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.BCELoss()
    epochs = 15
    
    train_pairs = []
    for i in train_subjects:
        gal = gallery[i]
        prb_list = probes[i]
        min_len = min(len(prb_list["face"]), len(prb_list["iris"]), len(prb_list["fingerprint"]))
        for idx in range(min_len):
            f_p = prb_list["face"][idx] if len(prb_list["face"]) > 0 else {}
            i_p = prb_list["iris"][idx] if len(prb_list["iris"]) > 0 else {}
            fp_p = prb_list["fingerprint"][idx] if len(prb_list["fingerprint"]) > 0 else {}
            
            # Add 2 copies of genuine pairs to increase representation
            for _ in range(2):
                train_pairs.append({
                    "gal": gal,
                    "f_p": f_p, "i_p": i_p, "fp_p": fp_p,
                    "label": 1.0
                })
            
    n_gen = len(train_pairs)
    neg_pairs = []
    half_neg = n_gen // 2
    
    # 1. Pure Imposters (240 pairs)
    while len(neg_pairs) < half_neg:
        i = random.choice(train_subjects)
        j = random.choice(train_subjects)
        if i == j:
            continue
            
        gal_j = gallery[j]
        prb_list_i = probes[i]
        
        f_p = random.choice(prb_list_i["face"]) if len(prb_list_i["face"]) > 0 else {}
        i_p = random.choice(prb_list_i["iris"]) if len(prb_list_i["iris"]) > 0 else {}
        fp_p = random.choice(prb_list_i["fingerprint"]) if len(prb_list_i["fingerprint"]) > 0 else {}
        
        neg_pairs.append({
            "gal": gal_j,
            "f_p": f_p, "i_p": i_p, "fp_p": fp_p,
            "label": 0.0
        })
        
    # 2. Conflict Pairs (240 pairs)
    while len(neg_pairs) < n_gen:
        i = random.choice(train_subjects)
        j = random.choice(train_subjects)
        if i == j:
            continue
            
        gal_i = gallery[i]
        gal_j = gallery[j]
        prb_list_i = probes[i]
        
        f_p = random.choice(prb_list_i["face"]) if len(prb_list_i["face"]) > 0 else {}
        i_p = random.choice(prb_list_i["iris"]) if len(prb_list_i["iris"]) > 0 else {}
        fp_p = random.choice(prb_list_i["fingerprint"]) if len(prb_list_i["fingerprint"]) > 0 else {}
        
        # Create a conflict case:
        case = random.choice(["A", "B", "C"])
        if case == "A":
            mixed_gal = {"face": gal_i["face"], "iris": gal_j["iris"], "fingerprint": gal_j["fingerprint"]}
        elif case == "B":
            mixed_gal = {"face": gal_i["face"], "iris": gal_i["iris"], "fingerprint": gal_j["fingerprint"]}
        else:
            mixed_gal = {"face": gal_i["face"], "iris": gal_j["iris"], "fingerprint": gal_i["fingerprint"]}
            
        neg_pairs.append({
            "gal": mixed_gal,
            "f_p": f_p, "i_p": i_p, "fp_p": fp_p,
            "label": 0.0
        })
        
    train_set = train_pairs + neg_pairs
    
    for epoch in range(epochs):
        model.train()
        random.shuffle(train_set)
        for pair in train_set:
            optimizer.zero_grad()
            gal = pair["gal"]
            f_p = pair["f_p"]
            i_p = pair["i_p"]
            fp_p = pair["fp_p"]
            label = torch.tensor([pair["label"]], dtype=torch.float32)
            
            valid_modalities = []
            if gal["face"].get("embedding") is not None and f_p.get("embedding") is not None:
                valid_modalities.append("face")
            if gal["iris"].get("embedding") is not None and i_p.get("embedding") is not None:
                valid_modalities.append("iris")
            if gal["fingerprint"].get("embedding") is not None and fp_p.get("embedding") is not None:
                valid_modalities.append("fp")
                
            if len(valid_modalities) == 0:
                continue
                
            keep_face = ("face" in valid_modalities) and (random.random() >= 0.4)
            keep_iris = ("iris" in valid_modalities) and (random.random() >= 0.15)
            keep_fp = ("fp" in valid_modalities) and (random.random() >= 0.15)
            
            if not (keep_face or keep_iris or keep_fp):
                non_face_valid = [m for m in valid_modalities if m != "face"]
                if len(non_face_valid) > 0:
                    forced_m = random.choice(non_face_valid)
                else:
                    forced_m = "face"
                if forced_m == "face":
                    keep_face = True
                elif forced_m == "iris":
                    keep_iris = True
                elif forced_m == "fp":
                    keep_fp = True
                    
            face_gal = gal["face"].get("embedding") if keep_face else None
            face_prb = f_p.get("embedding") if keep_face else None
            q_face = gal["face"].get("quality") if keep_face else None
            iris_gal = gal["iris"].get("embedding") if keep_iris else None
            iris_prb = i_p.get("embedding") if keep_iris else None
            q_iris = i_p.get("quality") if keep_iris else None
            fp_gal = gal["fingerprint"].get("embedding") if keep_fp else None
            fp_prb = fp_p.get("embedding") if keep_fp else None
            q_fp = fp_p.get("quality") if keep_fp else None
            
            out = model(
                face_gal=face_gal, face_prb=face_prb,
                iris_gal=iris_gal, iris_prb=iris_prb,
                fp_gal=fp_gal, fp_prb=fp_prb,
                q_face=q_face, q_iris=q_iris, q_fp=q_fp
            )
            loss = criterion(out, label)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
    torch.save(model.state_dict(), weights_path)
    print(f"Model trained successfully and saved to {weights_path}")
def calibrate_score(raw_score, threshold=0.00015):
    """
    Piecewise linear calibration mapping the EER crossing point (0.00015)
    to a clean deployable threshold of 0.75.
    """
    target_threshold = 0.75
    if raw_score <= threshold:
        val = target_threshold * (raw_score / threshold)
    else:
        val = target_threshold + (1.0 - target_threshold) * ((raw_score - threshold) / (1.0 - threshold))
    return float(np.clip(val, 0.0, 1.0))

def load_gallery_from_sqlite(db_path="transformer_biometrics_encrypted.db"):
    import sqlite3
    import pqc_helper
    
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Missing encrypted SQLite database: {db_path}")
        
    kem_priv, _ = pqc_helper.generate_kem_keypair()
    _, dsa_pub = pqc_helper.generate_signing_keypair()
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT user_id, modality, kem_ciphertext, nonce, ciphertext, signature, quality_score FROM transformer_biometric_templates")
    rows = cursor.fetchall()
    conn.close()
    
    gallery = {}
    for user_id, modality, kem_ct, nonce, ct, sig, quality in rows:
        subj_num = int(user_id.split("_")[1])
        if subj_num not in gallery:
            gallery[subj_num] = {"face": {}, "iris": {}, "fingerprint": {}}
            
        payload = {
            "kem_ciphertext": kem_ct,
            "nonce": nonce,
            "ciphertext": ct
        }
        
        # Verify ML-DSA-65 signature
        if not pqc_helper.verify_payload(payload, sig, dsa_pub):
            raise ValueError(f"SECURITY TAMPER ERROR: ML-DSA-65 signature verification failed for {user_id} {modality}!")
            
        # Decrypt payload using ML-KEM-768 / AES-256-GCM
        emb_bytes = pqc_helper.envelope_decrypt(payload, kem_priv)
        emb = pickle.loads(emb_bytes)
        
        gallery[subj_num][modality] = {
            "embedding": emb,
            "quality": quality
        }
    return gallery

def main():
    parser = argparse.ArgumentParser(description="Cross-Transformer Verification CLI")
    parser.add_argument("--face", type=str, help="Path to query Face image (JPG/PNG)")
    parser.add_argument("--iris", type=str, help="Path to query Iris image (JPG/PNG)")
    parser.add_argument("--fingerprint", type=str, help="Path to query Fingerprint image (TIF/JPG/PNG)")
    parser.add_argument("--subject_id", type=str, help="Subject ID to pull probe template from cache (e.g. Person_001)")
    parser.add_argument("--probe_idx", type=int, default=0, help="Probe template index from cache (default: 0)")
    parser.add_argument("--claimed_id", type=str, help="Subject ID for 1:1 verification (e.g. Person_001)")
    parser.add_argument("--threshold", type=float, default=0.75, help="Decision threshold (default: 0.75)")
    parser.add_argument("--ignore_face", action="store_true", help="Mask out/ignore the Face modality")
    parser.add_argument("--ignore_iris", action="store_true", help="Mask out/ignore the Iris modality")
    parser.add_argument("--ignore_fp", action="store_true", help="Mask out/ignore the Fingerprint modality")
    args = parser.parse_args()
    
    if not (args.face or args.iris or args.fingerprint or args.subject_id):
        parser.print_help()
        sys.exit("\nERROR: Provide either image paths (--face, --iris, --fingerprint) or a cached template subject (--subject_id).")
        
    cache_path = "transformer_templates_cache.pkl"
    weights_path = "transformer_model.pt"
    db_path = "transformer_biometrics_encrypted.db"
    
    if not os.path.exists(cache_path):
        sys.exit(f"ERROR: Cache {cache_path} not found. Run extract_transformer_embeddings.py first.")
        
    # Load Model Weights (Self-Healing)
    model = BiometricTransformerFusion(d_model=128)
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    else:
        model = train_and_save_weights(cache_path, weights_path)
    model.eval()
    
    # Ingest Gallery directly from Encrypted SQLite Database
    print(f"\nIngesting & Decrypting Gallery Envelopes from SQLite DB ({db_path})...")
    gallery = load_gallery_from_sqlite(db_path)
    print(f"Successfully loaded and verified {len(gallery)} gallery subjects from encrypted SQLite storage.")
    
    # Load Cache Data (Only for Probe Queries if --subject_id is passed)
    with open(cache_path, "rb") as f:
        cache_data = pickle.load(f)

    
    # Get Query Biometrics (Either from raw extraction or cache)
    query = {"face": None, "iris": None, "fingerprint": None}
    qualities = {"face": 0.0, "iris": 0.0, "fingerprint": 0.0}
    
    print("\n==================================================")
    print("         Extracting/Loading Query Biometrics      ")
    print("==================================================")
    
    if args.subject_id:
        # Load from cache
        subj_num = int(args.subject_id.split("_")[1])
        probes = cache_data["probes"][subj_num]
        idx = args.probe_idx
        
        if len(probes["face"]) > idx and not args.ignore_face:
            query["face"] = probes["face"][idx].get("embedding")
            qualities["face"] = probes["face"][idx].get("quality", 1.0)
        if len(probes["iris"]) > idx and not args.ignore_iris:
            query["iris"] = probes["iris"][idx].get("embedding")
            qualities["iris"] = probes["iris"][idx].get("quality", 1.0)
        if len(probes["fingerprint"]) > idx and not args.ignore_fp:
            query["fingerprint"] = probes["fingerprint"][idx].get("embedding")
            qualities["fingerprint"] = probes["fingerprint"][idx].get("quality", 1.0)
            
        print(f"Loaded cached probe embeddings for {args.subject_id} (index {idx}):")
        print(f"  Face present:        {query['face'] is not None} (quality: {qualities['face']:.4f})")
        print(f"  Iris present:        {query['iris'] is not None} (quality: {qualities['iris']:.4f})")
        print(f"  Fingerprint present: {query['fingerprint'] is not None} (quality: {qualities['fingerprint']:.4f})")
    else:
        if args.face:
            print("Extracting Face features via ONNX...")
            from insightface.app import FaceAnalysis
            face_app = FaceAnalysis(allowed_modules=['detection'])
            face_app.prepare(ctx_id=-1, det_size=(640, 640))
            
            model_path = os.path.expanduser("~/.insightface/models/buffalo_l/w600k_r50.onnx")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"ArcFace ONNX model missing at {model_path}")
            face_session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
            
            img_f = cv2.imread(args.face)
            if img_f is None:
                sys.exit(f"ERROR: Could not read face image at {args.face}")
            faces = face_app.get(img_f)
            if len(faces) == 0:
                sys.exit(f"ERROR: No faces detected in image {args.face}")
                
            best_face = max(faces, key=lambda x: x.det_score * (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            aligned_patch = align_face(img_f, best_face.kps)
            tensor = preprocess_tensor(aligned_patch)
            emb = get_arcface_embedding(tensor, face_session)
            q_face, _, _ = compute_face_quality(aligned_patch, best_face.det_score)
            
            query["face"] = emb
            qualities["face"] = q_face
            print(f"  Face extracted successfully (quality: {qualities['face']:.4f})")
            
        if args.iris:
            print("Extracting Iris features via Open-IRIS and ArcIris-100...")
            iris_rec = OpenIrisPipelineManager()
            code, mask = iris_rec.generate_biometric_template(args.iris, eye_side="right")
            norm_img = iris_rec.last_normalized_image
            if norm_img is not None:
                from torchvision.transforms import Compose, ToTensor, Normalize
                from modules.network import iresnet100
                iris_model = iresnet100(pretrained=False)
                state_dict = torch.load("OpenSourceIrisRecognition/methods/ArcIris/Python/models/ResNet100_154000.pt", map_location="cpu")
                clean_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                iris_model.load_state_dict(clean_state_dict)
                iris_model.eval()
                
                im_polar = Image.fromarray(norm_img, "L").resize((512, 64), Image.Resampling.BILINEAR)
                iris_transform = Compose([ToTensor(), Normalize(mean=(0.5,), std=(0.5,))])
                im_tensor = iris_transform(im_polar).unsqueeze(0).repeat(1, 3, 1, 1)
                with torch.no_grad():
                    emb = iris_model(im_tensor)
                    emb = torch.nn.functional.normalize(emb, dim=1)
                    query["iris"] = emb[0].cpu().numpy()
                qualities["iris"] = compute_iris_quality(mask, args.iris)[0]
                print(f"  Iris extracted successfully (quality: {qualities['iris']:.4f})")
            else:
                sys.exit("ERROR: OpenIris normalization failed on query image.")
                
        if args.fingerprint:
            print("Extracting Fingerprint features via DeepPrint...")
            import flx.models.deep_print_arch as dpa
            from flx.image_processing.binarization import LazilyAllocatedBinarizer
            from flx.data.image_helpers import pad_and_resize_to_deepprint_input_size
            
            img_fp = Image.open(args.fingerprint).convert("L")
            img_np = np.array(img_fp)
            h, w = img_np.shape
            if h != w:
                max_dim = max(h, w)
                padded_img = np.ones((max_dim, max_dim), dtype=img_np.dtype) * 255
                dy = (max_dim - h) // 2
                dx = (max_dim - w) // 2
                padded_img[dy:dy+h, dx:dx+w] = img_np
                img_np = padded_img
            preprocessed = pad_and_resize_to_deepprint_input_size(img_np, fill=1.0)
            binarizer = LazilyAllocatedBinarizer(1.8)
            preprocessed = binarizer(preprocessed)
            tensor = torch.stack([preprocessed, preprocessed], dim=0)
            
            dp_model = dpa.DeepPrint_TexMinu(8000, 256, 256)
            dp_checkpoint = torch.load("models/DeepPrint_Tex_512/best_model.pyt", map_location="cpu")
            dp_model.load_state_dict(dp_checkpoint["model_state_dict"])
            dp_model.eval()
            
            with torch.no_grad():
                out = dp_model(tensor)
                emb_tensor = torch.cat([out.texture_embeddings, out.minutia_embeddings], dim=1)
                query["fingerprint"] = emb_tensor[0].cpu().numpy()
            qualities["fingerprint"] = compute_fingerprint_quality(args.fingerprint)[0]
            print(f"  Fingerprint extracted successfully (quality: {qualities['fingerprint']:.4f})")

    # Evaluate Query
    def eval_subject(gal_subject_id):
        gal_num = int(gal_subject_id.split("_")[1])
        gal = gallery[gal_num]
        
        # Calculate active modalities in query
        face_gal = gal["face"].get("embedding") if query["face"] is not None else None
        face_prb = query["face"]
        q_face = qualities["face"] if query["face"] is not None else None
        
        iris_gal = gal["iris"].get("embedding") if query["iris"] is not None else None
        iris_prb = query["iris"]
        q_iris = qualities["iris"] if query["iris"] is not None else None
        
        fp_gal = gal["fingerprint"].get("embedding") if query["fingerprint"] is not None else None
        fp_prb = query["fingerprint"]
        q_fp = qualities["fingerprint"] if query["fingerprint"] is not None else None
        
        # Check active combinations
        active = []
        face_sim = -1.0
        iris_sim = -1.0
        fp_sim = -1.0
        
        if face_prb is not None and face_gal is not None:
            active.append("Face")
            face_sim = float(np.dot(face_gal, face_prb))
        if iris_prb is not None and iris_gal is not None:
            active.append("Iris")
            iris_sim = float(np.dot(iris_gal, iris_prb))
        if fp_prb is not None and fp_gal is not None:
            active.append("Fingerprint")
            fp_gal_norm = fp_gal / np.linalg.norm(fp_gal)
            fp_prb_norm = fp_prb / np.linalg.norm(fp_prb)
            fp_sim = float(np.dot(fp_gal_norm, fp_prb_norm))
            
        if len(active) == 0:
            return None
            
        with torch.no_grad():
            score = model(
                face_gal=face_gal, face_prb=face_prb,
                iris_gal=iris_gal, iris_prb=iris_prb,
                fp_gal=fp_gal, fp_prb=fp_prb,
                q_face=q_face, q_iris=q_iris, q_fp=q_fp
            )
        return score.item(), active, (face_sim, iris_sim, fp_sim)

    # Run matching
    FLOORS = {"Face": 0.45, "Iris": 0.30, "Fingerprint": 0.78}
    AUTO_ACCEPT = {"Face": 0.85, "Iris": 0.70, "Fingerprint": 0.88}
    
    if args.claimed_id:
        claimed_normalized = f"Person_{int(args.claimed_id.split('_')[1]):03d}"
        res = eval_subject(claimed_normalized)
        if res is None:
            sys.exit(f"ERROR: No valid overlapping modalities with claimed identity {claimed_normalized}.")
            
        score, active, sims = res
        
        # Check Gatekeeper Floors
        violations = []
        if "Face" in active and sims[0] < FLOORS["Face"]:
            violations.append(f"Face ({sims[0]:.4f} < {FLOORS['Face']})")
        if "Iris" in active and sims[1] < FLOORS["Iris"]:
            violations.append(f"Iris ({sims[1]:.4f} < {FLOORS['Iris']})")
        if "Fingerprint" in active and sims[2] < FLOORS["Fingerprint"]:
            violations.append(f"Fingerprint ({sims[2]:.4f} < {FLOORS['Fingerprint']})")
            
        step_up_required = False
        step_up_reason = ""
        
        if len(active) == 1:
            # Single Modality Verification (Tier 1)
            mod = active[0]
            val = sims[0] if mod == "Face" else (sims[1] if mod == "Iris" else sims[2])
            
            if val >= AUTO_ACCEPT[mod]:
                decision = "ACCEPT (Tier 1)"
                calibrated_score = 0.950000
            elif val >= FLOORS[mod]:
                decision = "STEP-UP REQUIRED"
                step_up_required = True
                step_up_reason = f"Borderline {mod} similarity ({val:.4f} is between Floor {FLOORS[mod]} and Auto-Accept {AUTO_ACCEPT[mod]})."
                calibrated_score = 0.600000
            else:
                decision = "REJECT"
                calibrated_score = 0.200000
        else:
            # Multiple Modalities provided (Tier 2/3 Fusion)
            calibrated_score = calibrate_score(score, threshold=0.00015)
            if len(violations) > 0:
                if len(violations) == 1:
                    calibrated_score = 0.450000
                elif len(violations) == 2:
                    calibrated_score = 0.150000
                else:
                    calibrated_score = 0.050000
                    
            is_accept = calibrated_score >= args.threshold
            decision = f"ACCEPT (Tier {len(active)})" if is_accept else "REJECT"
            
        print("\n==================================================")
        print("               1:1 Verification Result            ")
        print("==================================================")
        print(f"  Claimed ID:         {claimed_normalized}")
        print(f"  Active Modalities:  {', '.join(active)}")
        print(f"  Fusion Match Score: {calibrated_score:.6f}")
        print(f"  Threshold:          {args.threshold:.4f}")
        print(f"  Decision Outcome:   {decision}")
        if step_up_required:
            print(f"  Step-up Alert:     {step_up_reason}")
            print("  Required Action:    Please scan another modality (Fingerprint or Iris) to complete verification.")
        if len(violations) > 0:
            print(f"  Gatekeeper Flag:    REJECT OVERRIDE (Mismatched: {', '.join(violations)})")
        print("--------------------------------------------------")
        print("  Individual Modality Similarity Scores (Cosine):")
        if "Face" in active:
            print(f"    Face Cosine Similarity:        {sims[0]:.6f}")
        if "Iris" in active:
            print(f"    Iris Cosine Similarity:        {sims[1]:.6f}")
        if "Fingerprint" in active:
            print(f"    Fingerprint Cosine Similarity: {sims[2]:.6f}")
        print("==================================================")
    else:
        # Run 1:N Identification
        print("\nRunning 1:N search across all enrolled database subjects...")
        results = []
        for i in range(1, 101):
            subj_id = f"Person_{i:03d}"
            res = eval_subject(subj_id)
            if res is not None:
                score, active, sims = res
                
                # Check Gatekeeper Floors for 1:N candidates
                violations = []
                if "Face" in active and sims[0] < FLOORS["Face"]:
                    violations.append("Face")
                if "Iris" in active and sims[1] < FLOORS["Iris"]:
                    violations.append("Iris")
                if "Fingerprint" in active and sims[2] < FLOORS["Fingerprint"]:
                    violations.append("Fingerprint")
                    
                calibrated_score = calibrate_score(score, threshold=0.00015)
                override_score = calibrated_score
                if len(violations) > 0:
                    if len(violations) == 1:
                        override_score = 0.450000
                    elif len(violations) == 2:
                        override_score = 0.150000
                    else:
                        override_score = 0.050000
                        
                results.append((subj_id, override_score, calibrated_score, active, sims, violations))
                
        results.sort(key=lambda x: x[1], reverse=True)
        
        print("\n==========================================================================================")
        print("                               Top 5 Match Candidates (1:N)                               ")
        print("==========================================================================================")
        print(f"{'Rank':<5} | {'Subject ID':<10} | {'Fusion Score':<12} | {'Face Cos':<10} | {'Iris Cos':<10} | {'FP Cos':<10} | {'Decision':<10}")
        print("-" * 90)
        for rank, (subj_id, override_score, actual_score, active, sims, violations) in enumerate(results[:5], 1):
            is_accept = override_score >= args.threshold
            decision = "ACCEPT" if is_accept else "REJECT"
            
            # Label as REJECT (OVR) if gatekeeper override was triggered
            decision_str = "REJECT (OVR)" if len(violations) > 0 else decision
            
            face_cos_str = f"{sims[0]:.4f}" if "Face" in active else "N/A"
            iris_cos_str = f"{sims[1]:.4f}" if "Iris" in active else "N/A"
            fp_cos_str = f"{sims[2]:.4f}" if "Fingerprint" in active else "N/A"
            print(f"{rank:<5} | {subj_id:<10} | {actual_score:<12.6f} | {face_cos_str:<10} | {iris_cos_str:<10} | {fp_cos_str:<10} | {decision_str:<10}")
        print("==========================================================================================")

if __name__ == "__main__":
    main()
