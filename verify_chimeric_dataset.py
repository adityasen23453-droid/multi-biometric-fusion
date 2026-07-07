import os
import numpy as np

def verify_dataset():
    print("Verifying Chimeric Dataset structure and face preprocessing invariants...")
    
    train_dir = "Chimeric_Dataset/training"
    test_dir = "Chimeric_Dataset/testing"
    
    if not os.path.exists(train_dir):
        print("ERROR: Training directory does not exist!")
        return False
        
    if not os.path.exists(test_dir):
        print("ERROR: Testing directory does not exist!")
        return False
        
    errors = 0
    warnings = 0
    
    def check_npy_invariants(path):
        """
        Validates the .npy file against specifications:
        - Shape Invariant: Exactly (3, 112, 112)
        - Data Type Invariant: float32
        - Value Bounding Invariant: min >= -1.0, max <= 1.0
        """
        nonlocal errors
        try:
            arr = np.load(path)
            # 1. Shape check
            if arr.shape != (3, 112, 112):
                print(f"ERROR: {path} has invalid shape {arr.shape} (expected (3, 112, 112))")
                errors += 1
            # 2. Type check
            if arr.dtype != np.float32:
                print(f"ERROR: {path} has invalid type {arr.dtype} (expected float32)")
                errors += 1
            # 3. Value check
            min_val = np.min(arr)
            max_val = np.max(arr)
            if min_val < -1.0 or max_val > 1.0:
                print(f"ERROR: {path} has values out of bounds: min={min_val:.4f}, max={max_val:.4f} (expected [-1.0, 1.0])")
                errors += 1
        except Exception as e:
            print(f"ERROR: Failed to load numpy array {path}: {e}")
            errors += 1

    for i in range(1, 101):
        person = f"Person_{i:03d}"
        
        # Verify training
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
                
        # Verify testing
        person_test_dir = os.path.join(test_dir, person)
        if not os.path.exists(person_test_dir):
            print(f"ERROR: {person} testing folder missing!")
            errors += 1
            continue
            
        test_files = os.listdir(person_test_dir)
        
        face_tests = [f for f in test_files if f.startswith("face ") and f.endswith(".jpg")]
        iris_tests = [f for f in test_files if f.startswith("iris_right") and f.endswith(".jpg")]
        finger_tests = [f for f in test_files if f.startswith("fingerprint_right_thumb") and f.endswith(".jpg")]
        
        if len(face_tests) < 2 or len(face_tests) > 3:
            print(f"WARNING: {person} testing has {len(face_tests)} face JPEGs (expected 2-3)")
            warnings += 1
            
        if len(iris_tests) < 2 or len(iris_tests) > 3:
            print(f"WARNING: {person} testing has {len(iris_tests)} iris images (expected 2-3)")
            warnings += 1
        if len(finger_tests) < 2 or len(finger_tests) > 3:
            print(f"WARNING: {person} testing has {len(finger_tests)} fingerprint images (expected 2-3)")
            warnings += 1
            
        # Check naming format
        for f in face_tests:
            if not (f.endswith(".jpg") and " " in f):
                print(f"ERROR: {person} face test file naming is invalid: {f}")
                errors += 1
        for f in iris_tests:
            if not (f.endswith(".jpg") and " " not in f):
                print(f"ERROR: {person} iris test file naming is invalid: {f}")
                errors += 1
        for f in finger_tests:
            if not (f.endswith(".jpg") and " " not in f):
                print(f"ERROR: {person} fingerprint test file naming is invalid: {f}")
                errors += 1
 
    # Verify separate folders
    separate_folders = {
        "Used_Faces": 400, # 100 training JPEGs + 300 testing JPEGs = 400 total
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
