#!/usr/bin/env python3
"""
Generate Similarity Heatmaps for Fingerprint (DeepPrint) Modality.

Computes a 100x100 identity similarity matrix (subject-averaged)
and a 100x700 detailed similarity matrix (gallery vs probe)
using the cached DeepPrint embeddings in transformer_templates_cache.pkl,
and saves the heatmaps to the audit_results directory.

Author: Antigravity
Date: July 19, 2026
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

def main():
    print("==================================================")
    print(" Generating Fingerprint Similarity Heatmap Script ")
    print("==================================================")

    output_dir = "audit_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load Templates Cache
    cache_path = "transformer_templates_cache.pkl"
    if not os.path.exists(cache_path):
        print(f"ERROR: Templates cache missing at {cache_path}")
        return
        
    print(f"Loading cached templates from {cache_path}...")
    with open(cache_path, "rb") as f:
        cache_data = pickle.load(f)
    print("Templates cache loaded successfully.")

    gallery_templates = cache_data["gallery"]
    probe_templates = cache_data["probes"]

    # 2. Extract Gallery and Probe Embeddings
    # Gallery embeddings mapping: subject_id (1-100) -> embedding
    gallery_embs = {}
    for i in range(1, 101):
        gal_entry = gallery_templates.get(i)
        if gal_entry and gal_entry["fingerprint"]["embedding"] is not None:
            emb = gal_entry["fingerprint"]["embedding"]
            gallery_embs[i] = emb / np.linalg.norm(emb)
            
    print(f"Loaded {len(gallery_embs)} fingerprint gallery embeddings (L2-normalized).")

    # Probe embeddings mapping: subject_id (1-100) -> list of embeddings
    probe_embs = {}
    for i in range(1, 101):
        probe_embs[i] = []
        # Filter out fingerprint_2.tif if it was gallery or check files from cache
        for item in probe_templates[i]["fingerprint"]:
            if item["embedding"] is not None:
                emb = item["embedding"]
                probe_embs[i].append(emb / np.linalg.norm(emb))
                
    print(f"Loaded probe embeddings for {len(probe_embs)} subjects.")

    # 3. Compute Pairwise Similarity Matrices
    # A. 100x100 subject average matrix
    sim_matrix_100x100 = np.zeros((100, 100))
    
    # B. 100xN detailed matrix (N is total number of active probes)
    all_probes_list = []
    for j in range(1, 101):
        for p_emb in probe_embs[j]:
            all_probes_list.append(p_emb)
            
    print(f"Total probes found: {len(all_probes_list)}")
    sim_matrix_100x_detailed = np.zeros((100, len(all_probes_list)))
    
    for i in range(1, 101):
        gal_emb = gallery_embs[i]
        
        # Compute 100x100 averaged similarities (dot products)
        for j in range(1, 101):
            p_embs = probe_embs[j]
            scores = [float(np.dot(gal_emb, p)) for p in p_embs]
            sim_matrix_100x100[i-1, j-1] = np.mean(scores)
            
        # Compute detailed similarities (dot products)
        for col_idx, p_emb in enumerate(all_probes_list):
            sim_matrix_100x_detailed[i-1, col_idx] = float(np.dot(gal_emb, p_emb))

    # 4. Plot Heatmaps
    # A. 100x100 Heatmap
    plt.figure(figsize=(12, 10))
    plt.imshow(sim_matrix_100x100, cmap="viridis", interpolation="nearest")
    cbar = plt.colorbar()
    cbar.set_label("Mean Dot Product Similarity", fontsize=12)
    plt.title("Fingerprint Modality Identity Similarity Heatmap (100x100 Subject Average)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Probe Subject Index (0-99)", fontsize=12)
    plt.ylabel("Gallery Subject Index (0-99)", fontsize=12)
    
    # Set tick locations and labels
    ticks = np.arange(0, 101, 10)
    plt.xticks(ticks, ticks)
    plt.yticks(ticks, ticks)
    plt.grid(False)
    
    heatmap_path = os.path.join(output_dir, "fingerprint_similarity_heatmap.png")
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved 100x100 subject average heatmap to {heatmap_path}")

    # B. 100xN Detailed Heatmap
    plt.figure(figsize=(18, 8))
    plt.imshow(sim_matrix_100x_detailed, cmap="viridis", aspect="auto", interpolation="nearest")
    cbar2 = plt.colorbar()
    cbar2.set_label("Dot Product Similarity", fontsize=12)
    plt.title(f"Fingerprint Modality Detailed Similarity Heatmap (100 Galleries x {len(all_probes_list)} Probes)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Probe Index (0-698) [7 Probes per Subject]", fontsize=12)
    plt.ylabel("Gallery Subject Index (0-99)", fontsize=12)
    
    ticks_x = np.arange(0, len(all_probes_list) + 1, 70)
    ticks_y = np.arange(0, 101, 10)
    plt.xticks(ticks_x, ticks_x)
    plt.yticks(ticks_y, ticks_y)
    plt.grid(False)
    
    detailed_heatmap_path = os.path.join(output_dir, "fingerprint_detailed_similarity_heatmap.png")
    plt.savefig(detailed_heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved detailed heatmap to {detailed_heatmap_path}")
    print("==================================================")
    print("                  Success!                        ")
    print("==================================================")

if __name__ == '__main__':
    main()
