import os
import requests
from tqdm import tqdm

def download_file(url, dest_path):
    print(f"Downloading from {url} to {dest_path}...")
    response = requests.get(url, stream=True)
    if response.status_code != 200:
        raise Exception(f"Failed to download file, HTTP status code: {response.status_code}")
    
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024 * 1024 # 1MB chunks
    
    # Ensure parent directories exist
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    
    with open(dest_path, 'wb') as file, tqdm(
        desc=os.path.basename(dest_path),
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(block_size):
            size = file.write(data)
            bar.update(size)
            
    print(f"Finished downloading {os.path.basename(dest_path)}!")

if __name__ == "__main__":
    models_dir = "OpenSourceIrisRecognition/methods/ArcIris/Python/models"
    
    # 1. CircleNet Segmentation Model
    circ_url = "https://notredame.box.com/index.php?rm=box_download_shared_file&shared_name=3palriosrj34fzg2uok58p34au6rvenq&file_id=f_2091500389796"
    circ_path = os.path.join(models_dir, "resnet18-1543-0.047488-maskIoU-0.934494.pth")
    if not os.path.exists(circ_path):
        download_file(circ_url, circ_path)
    else:
        print(f"{circ_path} already exists, skipping download.")
        
    # 2. ArcIris Embedding Model
    arc_url = "https://notredame.box.com/index.php?rm=box_download_shared_file&shared_name=3palriosrj34fzg2uok58p34au6rvenq&file_id=f_2091493566707"
    arc_path = os.path.join(models_dir, "ResNet100_154000.pt")
    if not os.path.exists(arc_path):
        download_file(arc_url, arc_path)
    else:
        print(f"{arc_path} already exists, skipping download.")
        
    print("All weights setup complete!")
