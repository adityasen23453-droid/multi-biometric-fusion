#!/usr/bin/env python3
"""
Generate Similarity Heatmaps for Face Recognition Modality.

Computes a 100x100 identity similarity matrix (subject-averaged)
and a 100x300 detailed similarity matrix (gallery vs probe)
using the ArcFace ONNX models, and saves the heatmaps to the audit_results directory.

Author: Antigravity
Date: June 25, 2026
"""

import os
import sys
import glob
import numpy as np
import cv2
import onnxruntime as ort
import matplotlib.pyplot as plt

# Ensure project root is in path
sys.path.append(os.path.abspath("."))
from extract_chimeric_face_onnx_embeddings import align_face, preprocess_tensor, get_arcface_embedding

def main():
    print("==================================================")
    print("    Generating Face Similarity Heatmap Script    ")
    print("==================================================")

    output_dir = "audit_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load ONNX Session
    model_path = os.path.expanduser("~/.insightface/models/buffalo_l/w600k_r50.onnx")
    if not os.path.exists(model_path):
        print(f"ERROR: ArcFace ONNX model missing at {model_path}")
        return
        
    print(f"Loading ONNX Model from {model_path}...")
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    print("ONNX Model loaded successfully.")

    # 2. Load Gallery Embeddings
    print("\nLoading gallery embeddings...")
    gallery_dir = "face_onnx_embeddings/training"
    gallery_embs = {}      # maps identity (int) -> embedding vector
    
    for i in range(1, 101):
        person_name = f"Person_{i:03d}"
        gal_folder = os.path.join(gallery_dir, person_name)
        emb_files = glob.glob(os.path.join(gal_folder, "*.npy"))
        if len(emb_files) != 1:
            print(f"WARNING: {person_name} has {len(emb_files)} gallery embeddings. Skipping.")
            continue
        gallery_embs[i] = np.load(emb_files[0])
    
    print(f"Loaded {len(gallery_embs)} gallery embeddings.")

    # 3. Extract Probe Embeddings
    print("\nExtracting probe embeddings from Chimeric Dataset testing split...")
    probe_embs = {}       # maps identity (int) -> list of extracted embeddings
    
    for i in range(1, 101):
        person_name = f"Person_{i:03d}"
        probe_embs[i] = []
        probe_folder = f"Chimeric_Dataset/testing/{person_name}"
        img_files = sorted(glob.glob(os.path.join(probe_folder, "face*.jpg")))
        
        for img_path in img_files:
            img = cv2.imread(img_path)
            if img is None:
                print(f"ERROR: Failed to read image {img_path}")
                continue
            aligned_patch = align_face(img)
            tensor = preprocess_tensor(aligned_patch)
            emb = get_arcface_embedding(tensor, session)
            probe_embs[i].append(emb)
            
    print("Probe embeddings extraction complete.")

    # 4. Compute Pairwise Similarity Matrices
    # A. 100x100 averaged matrix
    sim_matrix_100x100 = np.zeros((100, 100))
    # B. 100x300 detailed matrix
    sim_matrix_100x300 = np.zeros((100, 300))
    
    # We will also flatten probes to compute 100x300
    all_probes_list = []
    probe_labels_300 = []
    for j in range(1, 101):
        for idx, p_emb in enumerate(probe_embs[j]):
            all_probes_list.append(p_emb)
            probe_labels_300.append(f"P{j:03d}_{idx+1}")
            
    all_probes = np.array(all_probes_list) # shape: (300, 512)
    
    for i in range(1, 101):
        gal_emb = gallery_embs[i] # shape: (512,)
        
        # Compute 100x100 averaged similarities
        for j in range(1, 101):
            p_embs = probe_embs[j]
            scores = [float(np.dot(gal_emb, p)) for p in p_embs]
            sim_matrix_100x100[i-1, j-1] = np.mean(scores)
            
        # Compute 100x300 detailed similarities
        for col_idx, p_emb in enumerate(all_probes_list):
            sim_matrix_100x300[i-1, col_idx] = float(np.dot(gal_emb, p_emb))

    # 5. Plot Heatmaps
    # A. 100x100 Heatmap
    plt.figure(figsize=(12, 10))
    plt.imshow(sim_matrix_100x100, cmap="viridis", interpolation="nearest")
    cbar = plt.colorbar()
    cbar.set_label("Mean Cosine Similarity", fontsize=12)
    plt.title("Face Modality Identity Similarity Heatmap (100x100 Subject Average)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Probe Subject Index (0-99)", fontsize=12)
    plt.ylabel("Gallery Subject Index (0-99)", fontsize=12)
    
    # Set tick locations and labels
    ticks = np.arange(0, 101, 10)
    plt.xticks(ticks, ticks)
    plt.yticks(ticks, ticks)
    plt.grid(False)
    
    heatmap_path = os.path.join(output_dir, "face_similarity_heatmap.png")
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved 100x100 subject average heatmap to {heatmap_path}")

    # B. 100x300 Heatmap
    plt.figure(figsize=(18, 8))
    plt.imshow(sim_matrix_100x300, cmap="viridis", aspect="auto", interpolation="nearest")
    cbar2 = plt.colorbar()
    cbar2.set_label("Cosine Similarity", fontsize=12)
    plt.title("Face Modality Detailed Similarity Heatmap (100 Galleries x 300 Probes)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Probe Index (0-299) [3 Probes per Subject]", fontsize=12)
    plt.ylabel("Gallery Subject Index (0-99)", fontsize=12)
    
    ticks_x = np.arange(0, 301, 30)
    ticks_y = np.arange(0, 101, 10)
    plt.xticks(ticks_x, ticks_x)
    plt.yticks(ticks_y, ticks_y)
    plt.grid(False)
    
    detailed_heatmap_path = os.path.join(output_dir, "face_detailed_similarity_heatmap.png")
    plt.savefig(detailed_heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved 100x300 detailed heatmap to {detailed_heatmap_path}")
    print("==================================================")
    print("                  Success!                        ")
    print("==================================================")

if __name__ == "__main__":
    main()
