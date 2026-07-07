import os
import shutil
from huggingface_hub import snapshot_download

def clear_lock_files(directory):
    print("Clearing any lock files...")
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".lock"):
                lock_path = os.path.join(root, file)
                try:
                    os.remove(lock_path)
                    print(f"Removed lock file: {lock_path}")
                except Exception as e:
                    print(f"Error removing {lock_path}: {e}")

if __name__ == "__main__":
    local_dir = "Fingerprint dataset"
    
    # Clear lock files in case previous run left them
    if os.path.exists(local_dir):
        clear_lock_files(local_dir)
        
    print(f"Downloading tourmii/FVC2004 to {local_dir}...")
    try:
        snapshot_download(
            repo_id="tourmii/FVC2004",
            repo_type="dataset",
            local_dir=local_dir,
            max_workers=4
        )
        print("Download completed successfully!")
    except Exception as e:
        print(f"Error during download: {e}")
