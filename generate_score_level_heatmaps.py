#!/usr/bin/env python3
"""
Generates the Ground-Truth Score-Level Fusion 100x100 Similarity Heatmap and 20x20 Zoom Heatmap
from verification_scores.csv for Score_Level_Fusion_Reports/sub_folder_1_fusion_reports/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def generate_score_level_heatmaps():
    csv_path = r"d:\Biometric Fusion till iris emb - Copy\verification_scores.csv"
    output_dir = r"d:\Biometric Fusion till iris emb - Copy\Score_Level_Fusion_Reports\sub_folder_1_fusion_reports"
    
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    df = df[df['Score'] >= 0.0]

    subjects = [f"Person_{i:03d}" for i in range(1, 101)]
    heatmap_matrix = np.zeros((100, 100))

    # Parse probe subject identity
    df['ProbeSubject'] = df['Probe ID'].apply(lambda x: x.split('_')[0] + '_' + x.split('_')[1])
    
    grouped = df.groupby(['Gallery ID', 'ProbeSubject'])['Score'].mean().reset_index()
    
    subj_to_idx = {s: i for i, s in enumerate(subjects)}
    for _, row in grouped.iterrows():
        g_sub = row['Gallery ID']
        p_sub = row['ProbeSubject']
        score = row['Score']
        if g_sub in subj_to_idx and p_sub in subj_to_idx:
            i = subj_to_idx[g_sub]
            j = subj_to_idx[p_sub]
            heatmap_matrix[i, j] = score

    # 1. Save 100x100 Fused Similarity Heatmap
    plt.figure(figsize=(9, 8))
    im = plt.imshow(heatmap_matrix, cmap='viridis', aspect='auto', origin='upper')
    cbar = plt.colorbar(im, label="Calibrated Match Probability P(M|S)")
    plt.title("Score-Level Fusion: 100x100 Subject Fused Similarity Heatmap", fontsize=12, fontweight='bold')
    plt.xlabel("Probe Subject Index (1 - 100)")
    plt.ylabel("Gallery Subject Index (1 - 100)")
    plt.tight_layout()
    hmap_path = os.path.join(output_dir, "score_level_similarity_heatmap.png")
    plt.savefig(hmap_path, dpi=300)
    plt.close()
    print(f"Saved: {hmap_path}")

    # 2. Save 20x20 Detailed Zoom Heatmap
    plt.figure(figsize=(9, 7.5))
    im_zoom = plt.imshow(heatmap_matrix[:20, :20], cmap='magma', aspect='auto', origin='upper')
    plt.colorbar(im_zoom, label="Calibrated Match Probability P(M|S)")
    plt.xticks(range(20), [f"P_{i:02d}" for i in range(1, 21)], rotation=45, fontsize=8)
    plt.yticks(range(20), [f"P_{i:02d}" for i in range(1, 21)], fontsize=8)
    for i in range(20):
        for j in range(20):
            val = heatmap_matrix[i, j]
            text_color = "white" if val < 0.25 else "black"
            plt.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=6)
    plt.title("Score-Level Fusion: Detailed 20x20 Subject Zoom Matrix", fontsize=11, fontweight='bold')
    plt.xlabel("Probe Subject (Person_001 to Person_020)")
    plt.ylabel("Gallery Subject (Person_001 to Person_020)")
    plt.tight_layout()
    zoom_path = os.path.join(output_dir, "score_level_detailed_similarity_heatmap.png")
    plt.savefig(zoom_path, dpi=300)
    plt.close()
    print(f"Saved: {zoom_path}")

if __name__ == "__main__":
    generate_score_level_heatmaps()
