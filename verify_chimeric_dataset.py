import os
import hashlib
import numpy as np
import cv2

def calculate_md5(filepath):
    if not os.path.exists(filepath):
        return None
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        buf = f.read()
        hasher.update(buf)
    return hasher.hexdigest()

def compare_fingerprints_pixel(p_gal, p_prb):
    if not os.path.exists(p_gal) or not os.path.exists(p_prb):
        return False
    img_gal = cv2.imread(p_gal, cv2.IMREAD_GRAYSCALE)
    img_prb = cv2.imread(p_prb, cv2.IMREAD_GRAYSCALE)
    if img_gal is None or img_prb is None:
        return False
    
    if img_gal.shape != img_prb.shape:
        img_prb_resized = cv2.resize(img_prb, (img_gal.shape[1], img_gal.shape[0]))
        diff = np.abs(img_gal.astype(float) - img_prb_resized.astype(float))
    else:
        diff = np.abs(img_gal.astype(float) - img_prb.astype(float))
    
    return np.mean(diff) < 3.0

def verify_dataset():
    print("Verifying Chimeric Dataset Noisy structure and asserting ZERO data leakage...")
    
    train_dir = "Chimeric_Dataset_Noisy/training"
    test_dir = "Chimeric_Dataset_Noisy/testing"
    
    if not os.path.exists(train_dir):
        print("ERROR: Training directory does not exist!")
        return False
        
    if not os.path.exists(test_dir):
        print("ERROR: Testing directory does not exist!")
        return False
        
    errors = 0
    warnings = 0
    
    for i in range(1, 101):
        person = f"Person_{i:03d}"
        
        # Verify training folder
        person_train_dir = os.path.join(train_dir, person)
        if not os.path.exists(person_train_dir):
            print(f"ERROR: {person} training folder missing!")
            errors += 1
            continue
            
        required_train_files = ["face.jpg", "iris_right.jpg", "fingerprint_right_thumb.jpg"]
        for f in required_train_files:
            p = os.path.join(person_train_dir, f)
            if not os.path.exists(p):
                print(f"ERROR: {person} training is missing {f}!")
                errors += 1
                
        # Verify testing folder
        person_test_dir = os.path.join(test_dir, person)
        if not os.path.exists(person_test_dir):
            print(f"ERROR: {person} testing folder missing!")
            errors += 1
            continue
            
        test_files = os.listdir(person_test_dir)
        
        face_tests = [f for f in test_files if f.startswith("face_") and f.endswith(".jpg")]
        iris_tests = [f for f in test_files if f.startswith("iris_R_") and f.endswith(".jpg")]
        finger_tests = [f for f in test_files if f.startswith("fingerprint_") and f.endswith(".tif")]
        
        # Expected counts in Chimeric_Dataset_Noisy
        if len(face_tests) != 14:
            print(f"WARNING: {person} testing has {len(face_tests)} face JPEGs (expected 14)")
            warnings += 1
            
        if len(iris_tests) != 5:
            print(f"WARNING: {person} testing has {len(iris_tests)} iris images (expected 5)")
            warnings += 1
            
        if len(finger_tests) not in [7, 8]:
            print(f"WARNING: {person} testing has {len(finger_tests)} fingerprint images (expected 7 or 8 after leakage fix)")
            warnings += 1
            
        # 1. Assert Face Leakage (MD5 hash match against the actual face gallery used: face_06.jpg)
        gal_face_path = os.path.join(person_test_dir, "face_06.jpg")
        gal_face_hash = calculate_md5(gal_face_path)
        if gal_face_hash is not None:
            for f in face_tests:
                if f == "face_06.jpg":
                    continue
                p_f = os.path.join(person_test_dir, f)
                if calculate_md5(p_f) == gal_face_hash:
                    print(f"ERROR: DATA LEAKAGE: Face probe {f} is byte-identical to gallery face_06.jpg for {person}!")
                    errors += 1
                    
        # 2. Assert Iris Leakage (MD5 hash match)
        gal_iris_path = os.path.join(person_train_dir, "iris_right.jpg")
        gal_iris_hash = calculate_md5(gal_iris_path)
        if gal_iris_hash is not None:
            for f in iris_tests:
                p_i = os.path.join(person_test_dir, f)
                if calculate_md5(p_i) == gal_iris_hash:
                    print(f"ERROR: DATA LEAKAGE: Iris probe {f} is byte-identical to gallery iris_right.jpg for {person}!")
                    errors += 1
                    
        # 3. Assert Fingerprint Leakage (Decoded pixel comparison)
        gal_fp_path = os.path.join(person_train_dir, "fingerprint_right_thumb.jpg")
        if os.path.exists(gal_fp_path):
            for f in finger_tests:
                p_fp = os.path.join(person_test_dir, f)
                if compare_fingerprints_pixel(gal_fp_path, p_fp):
                    print(f"ERROR: DATA LEAKAGE: Fingerprint probe {f} is pixel-identical to gallery fingerprint_right_thumb.jpg for {person}!")
                    errors += 1
 
    # Verify separate folders
    separate_folders = {
        "Used_Faces": 400,
        "Used_Irises": 400,
        "Used_Fingerprints": 400
    }
    
    for folder, expected_count in separate_folders.items():
        if not os.path.exists(folder):
            print(f"ERROR: Separate folder {folder} does not exist!")
            errors += 1
        else:
            files_count = len(os.listdir(folder))
            print(f"Folder {folder} has {files_count} files (expected {expected_count})")
            if files_count < expected_count:
                print(f"WARNING: Folder {folder} has fewer files than expected!")
                warnings += 1

    print("\n--- Verification Summary ---")
    print(f"Total Errors: {errors}")
    print(f"Total Warnings: {warnings}")
    
    if errors == 0:
        print("Verification SUCCESSFUL!")
        return True
    else:
        print("Verification FAILED!")
        return False

if __name__ == "__main__":
    verify_dataset()
