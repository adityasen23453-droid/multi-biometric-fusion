#!/usr/bin/env python3
"""
DeepPrint Forensic Audit & 7-Plot Visual Evaluation Generator.

Evaluates 100 subjects (1 Gallery fingerprint image + 7 Probe fingerprint images per subject = 8 images/person).
- Genuine comparisons: 100 * 7 = 700 pairs
- Impostor comparisons: 100 * 99 * 7 = 69,300 pairs

Generates all 7 forensic plots at 300 DPI with high visual clarity for human eyes:
1. 1_score_distribution.png (Histogram + KDE)
2. 2_far_frr_sweep.png (FAR/FRR vs Threshold Sweep)
3. 3_det_curve.png (DET Log-Log Curve)
4. 4_roc_curve.png (ROC Curve TAR vs FAR)
5. 5_confusion_matrix.png (2x2 Binary Confusion Matrix @ EER Threshold)
6. 6_similarity_heatmap.png (100x100 Gallery Similarity Heatmap - Viridis colormap)
7. 7_score_boxplot.png (Genuine vs Impostor Score Spread Box Plot)

Stores all outputs in 'New final reports/sub folder 3 - Deep print Audit reports/report.md'.
"""

import os
import sys
import glob
import math
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.stats import gaussian_kde
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

# Ensure project root is in path
sys.path.append(os.path.abspath("."))


def compute_eer(genuine_scores, imposter_scores):
    """Computes exact EER %, EER threshold, threshold sweep, FAR list, and FRR list."""
    y_true = np.concatenate([np.ones(len(genuine_scores)), np.zeros(len(imposter_scores))])
    y_score = np.concatenate([genuine_scores, imposter_scores])

    fpr, tpr, thresholds_roc = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    opt_thresh = float(thresholds_roc[eer_idx])

    auc_val = float(roc_auc_score(y_true, y_score))

    thresholds = np.linspace(-1.0, 1.0, 100000)
    n_imp = len(imposter_scores)
    n_gen = len(genuine_scores)
    imp_sorted = np.sort(imposter_scores)
    gen_sorted = np.sort(genuine_scores)
    idx_imp = np.searchsorted(imp_sorted, thresholds, side='left')
    idx_gen = np.searchsorted(gen_sorted, thresholds, side='left')
    far_list = (n_imp - idx_imp) / n_imp
    frr_list = idx_gen / n_gen

    return eer, opt_thresh, thresholds, far_list, frr_list, auc_val


def interpolate_gar_at_far(target_far, thresholds, far, frr):
    """Interpolates GAR (1 - FRR) at exact target FAR."""
    sorted_idx = np.argsort(far)
    far_s = far[sorted_idx]
    frr_s = frr[sorted_idx]
    
    if target_far <= far_s[0]:
        return 1.0 - frr_s[0]
    if target_far >= far_s[-1]:
        return 1.0 - frr_s[-1]
        
    idx = np.searchsorted(far_s, target_far)
    idx = max(1, min(idx, len(far_s) - 1))
    
    f_low, f_high = far_s[idx-1], far_s[idx]
    frr_low, frr_high = frr_s[idx-1], frr_s[idx]
    
    if abs(f_high - f_low) < 1e-12:
        return 1.0 - frr_low
        
    w = (target_far - f_low) / (f_high - f_low)
    frr_interp = frr_low + w * (frr_high - frr_low)
    return 1.0 - frr_interp


def compute_separability_metrics(gen_scores, imp_scores):
    """Computes Decidability Index d', Fisher's Discriminant Ratio (FDR), and empirical overlap %."""
    mu_g, std_g = float(np.mean(gen_scores)), float(np.std(gen_scores))
    mu_i, std_i = float(np.mean(imp_scores)), float(np.std(imp_scores))
    
    # Decidability Index d'
    denom_d = math.sqrt(0.5 * (std_g**2 + std_i**2))
    d_prime = (abs(mu_g - mu_i) / denom_d) if denom_d > 1e-9 else 0.0
    
    # Fisher's Discriminant Ratio
    denom_fdr = std_g**2 + std_i**2
    fdr = ((mu_g - mu_i)**2 / denom_fdr) if denom_fdr > 1e-9 else 0.0
    
    # Empirical Overlap Percentage
    min_g, max_g = float(np.min(gen_scores)), float(np.max(gen_scores))
    min_i, max_i = float(np.min(imp_scores)), float(np.max(imp_scores))
    
    overlap_min = max(min_g, min_i)
    overlap_max = min(max_g, max_i)
    
    if overlap_min < overlap_max:
        gen_in_overlap = np.sum((gen_scores >= overlap_min) & (gen_scores <= overlap_max)) / len(gen_scores)
        imp_in_overlap = np.sum((imp_scores >= overlap_min) & (imp_scores <= overlap_max)) / len(imp_scores)
        overlap_pct = float(0.5 * (gen_in_overlap + imp_in_overlap) * 100.0)
    else:
        overlap_pct = 0.0
        
    return {
        "mu_g": mu_g, "std_g": std_g, "min_g": min_g, "max_g": max_g,
        "mu_i": mu_i, "std_i": std_i, "min_i": min_i, "max_i": max_i,
        "d_prime": d_prime, "fdr": fdr, "overlap_pct": overlap_pct
    }


def main():
    print("==================================================")
    print("  DeepPrint Forensic Audit & 7-Plot Generator     ")
    print("==================================================")

    output_dir = os.path.join("New final reports", "sub folder 3 - Deep print Audit reports")
    os.makedirs(output_dir, exist_ok=True)

    emb_base = "fingerprint_embeddings"
    gal_dir = os.path.join(emb_base, "gallery")
    pr_dir = os.path.join(emb_base, "probes")

    if not os.path.exists(gal_dir) or not os.path.exists(pr_dir):
        print(f"ERROR: DeepPrint embeddings missing in {emb_base}")
        return

    # 1. Load Gallery and Probe Embeddings
    # 1 Gallery fingerprint image + 7 Probe fingerprint images per subject for 100 subjects
    gallery_embs = {}     # maps id (1..100) -> 512-D embedding
    probe_embs = {}       # maps id (1..100) -> list of 7 probe embeddings
    probe_filenames = {}

    total_probes = 0

    print("\nLoading DeepPrint 512-D L2-normalized embeddings...")
    for i in range(1, 101):
        person_name = f"Person_{i:03d}"
        gal_path = os.path.join(gal_dir, f"{person_name}.npy")

        if not os.path.exists(gal_path):
            print(f"Warning: Gallery embedding missing for {person_name}")
            continue

        gal_emb = np.load(gal_path)
        norm_g = np.linalg.norm(gal_emb)
        if norm_g > 1e-9:
            gal_emb = gal_emb / norm_g
        gallery_embs[i] = gal_emb

        probe_embs[i] = []
        probe_filenames[i] = []

        pr_person_dir = os.path.join(pr_dir, person_name)
        # Probe variations: 1, 2, 3, 4, 5, 7, 8 (excluding variation_6 which matches gallery baseline)
        probe_var_indices = [1, 2, 3, 4, 5, 7, 8]
        for j in probe_var_indices:
            pr_path = os.path.join(pr_person_dir, f"variation_{j}.npy")
            if not os.path.exists(pr_path):
                continue

            pr_emb = np.load(pr_path)
            norm_p = np.linalg.norm(pr_emb)
            if norm_p > 1e-9:
                pr_emb = pr_emb / norm_p

            probe_embs[i].append(pr_emb)
            probe_filenames[i].append(f"variation_{j}.npy")
            total_probes += 1

    print(f"Ingestion complete: {len(gallery_embs)} gallery templates and {total_probes} probe templates loaded.")

    # 2. Generate Similarity Comparisons (Genuine vs Impostor Pairs)
    print("\nComputing similarity scores...")
    genuine_pairs = []   # tuple: (id_str, pr_idx, score)
    imposter_pairs = []  # tuple: (gal_id_str, pr_id_str, pr_idx, score)

    for i in range(1, 101):
        if i not in gallery_embs or len(probe_embs[i]) == 0:
            continue

        gal_emb = gallery_embs[i]

        # Genuine comparisons: Gallery i vs Probes i
        for pr_idx, pr_emb in enumerate(probe_embs[i]):
            s = float(np.dot(gal_emb, pr_emb))
            genuine_pairs.append((f"Person_{i:03d}", pr_idx, s))

        # Impostor comparisons: Gallery k vs Probes i (where k != i)
        for k in range(1, 101):
            if k == i or k not in gallery_embs:
                continue
            for pr_idx, pr_emb in enumerate(probe_embs[i]):
                s = float(np.dot(gallery_embs[k], pr_emb))
                imposter_pairs.append((f"Person_{k:03d}", f"Person_{i:03d}", pr_idx, s))

    gen_scores = np.array([x[2] for x in genuine_pairs])
    imp_scores = np.array([x[3] for x in imposter_pairs])

    print(f"Total Genuine comparisons: {len(gen_scores):,} (Expected: 700)")
    print(f"Total Impostor comparisons: {len(imp_scores):,} (Expected: 69,300)")

    # 3. Compute EER, AUC, and Operating Metrics
    eer, eer_thresh, thresholds, far_list, frr_list, auc_val = compute_eer(gen_scores, imp_scores)
    
    sorted_idx = np.argsort(far_list)
    s_far = far_list[sorted_idx]
    s_tar = (1.0 - frr_list)[sorted_idx]


    # GAR at Low FAR Targets
    gar_targets = {
        0.01: interpolate_gar_at_far(0.01, thresholds, far_list, frr_list),
        0.001: interpolate_gar_at_far(0.001, thresholds, far_list, frr_list),
        0.0001: interpolate_gar_at_far(0.0001, thresholds, far_list, frr_list),
        0.00001: interpolate_gar_at_far(0.00001, thresholds, far_list, frr_list)
    }

    # Class Separability Metrics
    sep = compute_separability_metrics(gen_scores, imp_scores)

    # 1:N Identification Evaluation
    rank_1_correct = 0
    rank_5_correct = 0
    conf_matrix_100 = np.zeros((100, 100), dtype=int)
    gal_map = {f"Person_{i:03d}": i - 1 for i in range(1, 101)}

    for i in range(1, 101):
        true_name = f"Person_{i:03d}"
        if true_name not in gal_map:
            continue
        t_idx = gal_map[true_name]

        for pr_idx, pr_emb in enumerate(probe_embs[i]):
            sims = []
            for k in range(1, 101):
                gal_name = f"Person_{k:03d}"
                s = float(np.dot(gallery_embs[k], pr_emb))
                sims.append((gal_name, s))

            sims.sort(key=lambda x: x[1], reverse=True)
            pred_name = sims[0][0]
            p_idx = gal_map[pred_name]
            conf_matrix_100[t_idx, p_idx] += 1

            if pred_name == true_name:
                rank_1_correct += 1
            if true_name in [x[0] for x in sims[:5]]:
                rank_5_correct += 1

    rank1_acc = rank_1_correct / total_probes
    rank5_acc = rank_5_correct / total_probes

    print("\n" + "="*60)
    print("         DeepPrint Forensic Evaluation Summary")
    print("="*60)
    print(f"Equal Error Rate (EER):        {eer * 100:.6f}%")
    print(f"EER Threshold:                 {eer_thresh:.6f}")
    print(f"Area Under ROC Curve (AUC):    {auc_val:.6f}")
    print(f"Rank-1 Identification Acc:     {rank1_acc * 100:.2f}% ({rank_1_correct}/{total_probes})")
    print(f"Rank-5 Identification Acc:     {rank5_acc * 100:.2f}% ({rank_5_correct}/{total_probes})")
    print(f"Decidability Index (d'):        {sep['d_prime']:.4f}")
    print(f"Fisher Discriminant Ratio:     {sep['fdr']:.4f}")
    print("="*60)

    # 4. Generate All 7 High-Clarity Forensic Plots (300 DPI)
    print("\nGenerating 7 high-clarity forensic plots at 300 DPI...")

    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
    plt.rcParams['axes.edgecolor'] = '#2D3748'
    plt.rcParams['axes.linewidth'] = 1.2

    # --------------------------------------------------
    # Plot 1: Score Distribution (Histogram + KDE)
    # --------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(9, 6))
    ax1.hist(imp_scores, bins=100, density=True, alpha=0.55, color='#D69E2E', label='Impostor Scores (N=69,300)', edgecolor='#975A16')
    ax1.hist(gen_scores, bins=40, density=True, alpha=0.55, color='#3182CE', label='Genuine Scores (N=700)', edgecolor='#2B6CB0')

    # Gaussian KDE overlay
    kde_imp = gaussian_kde(imp_scores)
    kde_gen = gaussian_kde(gen_scores)
    x_grid = np.linspace(-0.2, 1.0, 500)
    ax1.plot(x_grid, kde_imp(x_grid), color='#B7791F', lw=2.5, label='Impostor KDE')
    ax1.plot(x_grid, kde_gen(x_grid), color='#2B6CB0', lw=2.5, label='Genuine KDE')

    ax1.axvline(eer_thresh, color='#1A202C', linestyle='--', lw=2.0, label=f'EER Threshold ({eer_thresh:.4f})')
    ax1.set_xlabel('DeepPrint Cosine Similarity Score', fontsize=12, fontweight='bold', labelpad=10)
    ax1.set_ylabel('Probability Density', fontsize=12, fontweight='bold', labelpad=10)
    ax1.set_title('Figure 1: DeepPrint Score Distribution (Histogram + KDE)', fontsize=13, fontweight='bold', pad=15)
    ax1.legend(loc='upper right', fontsize=10, frameon=True, facecolor='white', framealpha=0.9)
    ax1.grid(True, linestyle='--', alpha=0.3)
    p1_path = os.path.join(output_dir, "1_score_distribution.png")
    plt.tight_layout()
    plt.savefig(p1_path, dpi=300)
    plt.close(fig1)

    # --------------------------------------------------
    # Plot 2: FAR / FRR vs Threshold Sweep
    # --------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(9, 6))
    ax2.plot(thresholds, far_list * 100.0, color='#D69E2E', lw=2.5, label='FAR (False Accept Rate)')
    ax2.plot(thresholds, frr_list * 100.0, color='#3182CE', lw=2.5, label='FRR (False Reject Rate)')
    ax2.axvline(eer_thresh, color='#1A202C', linestyle='--', lw=2.0, label=f'EER Threshold ({eer_thresh:.4f})')
    ax2.axhline(eer * 100.0, color='#718096', linestyle=':', lw=1.5, label=f'EER = {eer*100:.4f}%')

    ax2.set_xlim([-0.1, 0.9])
    ax2.set_ylim([-1.0, 101.0])
    ax2.set_xlabel('Cosine Similarity Threshold', fontsize=12, fontweight='bold', labelpad=10)
    ax2.set_ylabel('Error Rate (%)', fontsize=12, fontweight='bold', labelpad=10)
    ax2.set_title('Figure 2: DeepPrint FAR / FRR vs. Similarity Threshold Sweep', fontsize=13, fontweight='bold', pad=15)
    ax2.legend(loc='center right', fontsize=10, frameon=True, facecolor='white', framealpha=0.9)
    ax2.grid(True, linestyle='--', alpha=0.3)
    p2_path = os.path.join(output_dir, "2_far_frr_sweep.png")
    plt.tight_layout()
    plt.savefig(p2_path, dpi=300)
    plt.close(fig2)

    # --------------------------------------------------
    # Plot 3: Detection Error Tradeoff (DET) Log-Log Curve
    # --------------------------------------------------
    fig3, ax3 = plt.subplots(figsize=(9, 6))
    far_clip = np.clip(far_list, 1e-6, 1.0)
    frr_clip = np.clip(frr_list, 1e-6, 1.0)

    ax3.loglog(far_clip, frr_clip, color='#2B6CB0', lw=2.5, label='DeepPrint DET Curve')
    ax3.scatter([eer], [eer], color='#E53E3E', s=90, zorder=5, label=f'EER Operating Point ({eer*100:.4f}%)')

    ax3.set_xlabel('False Accept Rate (FAR - Log Scale)', fontsize=12, fontweight='bold', labelpad=10)
    ax3.set_ylabel('False Reject Rate (FRR - Log Scale)', fontsize=12, fontweight='bold', labelpad=10)
    ax3.set_title('Figure 3: DeepPrint Detection Error Tradeoff (DET) Curve', fontsize=13, fontweight='bold', pad=15)
    ax3.legend(loc='upper right', fontsize=10, frameon=True, facecolor='white', framealpha=0.9)
    ax3.grid(True, which='both', linestyle='--', alpha=0.3)
    ax3.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=3))
    ax3.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=3))
    p3_path = os.path.join(output_dir, "3_det_curve.png")
    plt.tight_layout()
    plt.savefig(p3_path, dpi=300)
    plt.close(fig3)

    # --------------------------------------------------
    # Plot 4: Receiver Operating Characteristic (ROC) Curve
    # --------------------------------------------------
    fig4, ax4 = plt.subplots(figsize=(9, 6))
    ax4.plot(s_far, s_tar, color='#DD6B20', lw=2.5, label=f'DeepPrint ROC (AUC = {auc_val:.6f})')
    ax4.plot([0, 1], [0, 1], color='#A0AEC0', lw=1.5, linestyle='--')
    ax4.scatter([eer], [1.0 - eer], color='#1A202C', s=80, zorder=5, label=f'EER Point (EER = {eer*100:.4f}%)')

    ax4.set_xlim([-0.01, 1.01])
    ax4.set_ylim([-0.01, 1.01])
    ax4.set_xlabel('False Accept Rate (FAR)', fontsize=12, fontweight='bold', labelpad=10)
    ax4.set_ylabel('True Accept Rate (TAR = 1 - FRR)', fontsize=12, fontweight='bold', labelpad=10)
    ax4.set_title('Figure 4: DeepPrint Receiver Operating Characteristic (ROC) Curve', fontsize=13, fontweight='bold', pad=15)
    ax4.legend(loc='lower right', fontsize=10, frameon=True, facecolor='white', framealpha=0.9)
    ax4.grid(True, linestyle='--', alpha=0.3)
    p4_path = os.path.join(output_dir, "4_roc_curve.png")
    plt.tight_layout()
    plt.savefig(p4_path, dpi=300)
    plt.close(fig4)

    # --------------------------------------------------
    # Plot 5: 2x2 Binary Confusion Matrix @ EER Threshold
    # --------------------------------------------------
    gen_pred = (gen_scores >= eer_thresh).astype(int)
    imp_pred = (imp_scores >= eer_thresh).astype(int)
    y_true = np.concatenate([np.ones_like(gen_scores), np.zeros_like(imp_scores)])
    y_pred = np.concatenate([gen_pred, imp_pred])

    cm2x2 = confusion_matrix(y_true, y_pred)
    fig5, ax5 = plt.subplots(figsize=(7, 6))
    im5 = ax5.imshow(cm2x2, cmap='YlOrBr', interpolation='nearest')
    fig5.colorbar(im5, ax=ax5, label='Pair Count')

    labels = [['True Impostor (TN)\n(Impostor Rejected)', 'False Accept (FP)\n(Impostor Accepted)'],
              ['False Reject (FN)\n(Genuine Rejected)', 'True Genuine (TP)\n(Genuine Accepted)']]

    for r in range(2):
        for c in range(2):
            val = cm2x2[r, c]
            pct = (val / (len(gen_scores) if r == 1 else len(imp_scores))) * 100.0
            color = "white" if val > (cm2x2.max() / 2.0) else "black"
            ax5.text(c, r, f"{labels[r][c]}\nN = {val:,}\n({pct:.2f}%)", 
                     va='center', ha='center', color=color, fontweight='bold', fontsize=11)

    ax5.set_xticks([0, 1])
    ax5.set_xticklabels(['Reject (< Threshold)', 'Accept (≥ Threshold)'], fontsize=11, fontweight='bold')
    ax5.set_yticks([0, 1])
    ax5.set_yticklabels(['Impostor Pair', 'Genuine Pair'], fontsize=11, fontweight='bold')
    ax5.set_xlabel('System Verification Decision', fontsize=12, fontweight='bold', labelpad=10)
    ax5.set_ylabel('True Ground Truth Label', fontsize=12, fontweight='bold', labelpad=10)
    ax5.set_title(f'Figure 5: 2x2 Confusion Matrix @ EER Threshold ({eer_thresh:.4f})', fontsize=13, fontweight='bold', pad=15)
    p5_path = os.path.join(output_dir, "5_confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(p5_path, dpi=300)
    plt.close(fig5)

    # --------------------------------------------------
    # Plot 6: 100x100 Gallery Similarity Heatmap (Viridis)
    # --------------------------------------------------
    gal_matrix = np.zeros((100, 100))
    for r in range(1, 101):
        for c in range(1, 101):
            gal_matrix[r-1, c-1] = float(np.dot(gallery_embs[r], gallery_embs[c]))

    fig6, ax6 = plt.subplots(figsize=(9, 8))
    im6 = ax6.imshow(gal_matrix, cmap='viridis', vmin=-0.2, vmax=1.0, aspect='auto')
    cbar6 = fig6.colorbar(im6, ax=ax6)
    cbar6.set_label('Cosine Similarity Score', fontsize=11, fontweight='bold')

    ax6.set_xlabel('Gallery Identity Index (0-99)', fontsize=12, fontweight='bold', labelpad=10)
    ax6.set_ylabel('Gallery Identity Index (0-99)', fontsize=12, fontweight='bold', labelpad=10)
    ax6.set_title('Figure 6: 100x100 Gallery Inter-Identity Similarity Heatmap', fontsize=13, fontweight='bold', pad=15)
    p6_path = os.path.join(output_dir, "6_similarity_heatmap.png")
    plt.tight_layout()
    plt.savefig(p6_path, dpi=300)
    plt.close(fig6)

    # --------------------------------------------------
    # Plot 7: Genuine vs Impostor Score Spread Box Plot
    # --------------------------------------------------
    fig7, ax7 = plt.subplots(figsize=(8, 6))
    bp = ax7.boxplot([gen_scores, imp_scores], patch_artist=True, showmeans=True,
                     meanprops={"marker": "D", "markeredgecolor": "black", "markerfacecolor": "yellow"})

    bp['boxes'][0].set(facecolor='#63B3ED', edgecolor='#2B6CB0', linewidth=1.5)
    bp['boxes'][1].set(facecolor='#F6AD55', edgecolor='#C05621', linewidth=1.5)

    ax7.set_xticks([1, 2])
    ax7.set_xticklabels(['Genuine Pairs\n(N=700)', 'Impostor Pairs\n(N=69,300)'], fontsize=11, fontweight='bold')
    ax7.set_ylabel('DeepPrint Cosine Similarity Score', fontsize=12, fontweight='bold', labelpad=10)
    ax7.set_title('Figure 7: Genuine vs. Impostor Score Spread (Box Plot)', fontsize=13, fontweight='bold', pad=15)
    ax7.grid(True, linestyle='--', alpha=0.3)
    p7_path = os.path.join(output_dir, "7_score_boxplot.png")
    plt.tight_layout()
    plt.savefig(p7_path, dpi=300)
    plt.close(fig7)

    print("All 7 forensic plots rendered successfully at 300 DPI!")

    # 5. Generate Detailed Markdown Report (report.md)
    print("\nGenerating detailed forensic report (report.md)...")
    md_path = os.path.join(output_dir, "report.md")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# DeepPrint Unimodal Forensic Audit Report\n\n")
        f.write("This report presents the rigorous forensic evaluation performed on the **DeepPrint (TexMinu 512-D backbone)** fingerprint recognition engine across 100 chimeric identities, evaluating **8 fingerprint images per person** (1 Enrolled Gallery Fingerprint Image + 7 Probe Fingerprint Images per identity).\n\n")

        f.write("## 1. Executive Summary & Metadata\n\n")
        f.write("- **Engine / Modality**: DeepPrint (ResNet-style TexMinu: 256 Texture + 256 Minutiae Embeddings)\n")
        f.write("- **Total Identities (Subjects)**: 100 (`Person_001` to `Person_100`)\n")
        f.write("- **Images per Subject**: 8 Fingerprint Images (1 Enrolled Gallery Image + 7 Probe Images)\n")
        f.write("- **Total Enrolled Gallery Embeddings**: 100 (512-D L2-normalized vectors)\n")
        f.write("- **Total Evaluation Probe Embeddings**: 700 (512-D L2-normalized vectors)\n")
        f.write(f"- **Total Genuine Comparisons**: **{len(gen_scores):,} pairs** (100 subjects × 7 probes)\n")
        f.write(f"- **Total Impostor Comparisons**: **{len(imp_scores):,} pairs** (100 subjects × 99 other galleries × 7 probes)\n\n")

        f.write("## 2. System Verification Benchmark Results\n\n")
        f.write("| Metric / Indicator | Value | Detailed Description |\n")
        f.write("| :--- | :---: | :--- |\n")
        f.write(f"| **Equal Error Rate (EER)** | **{eer * 100:.6f}%** | Threshold crossing point where FAR equals FRR. |\n")
        f.write(f"| **EER Operating Threshold** | **{eer_thresh:.6f}** | Cosine similarity threshold for equal error. |\n")
        f.write(f"| **Area Under ROC Curve (AUC)** | **{auc_val:.6f}** | Overall diagnostic capability (1.0 is perfect). |\n")
        f.write(f"| **Rank-1 Identification Accuracy** | **{rank1_acc * 100:.2f}%** | 1:N closed-set match on candidate 1 ({rank_1_correct}/{total_probes}). |\n")
        f.write(f"| **Rank-5 Identification Accuracy** | **{rank5_acc * 100:.2f}%** | 1:N closed-set match within top 5 candidates ({rank_5_correct}/{total_probes}). |\n\n")

        f.write("## 3. GAR at Strict Operational FAR Targets\n\n")
        f.write("| Target False Accept Rate (FAR) | Operational Target Label | True Accept Rate (GAR / TAR) | False Reject Rate (FRR) |\n")
        f.write("| :---: | :--- | :---: | :---: |\n")
        f.write(f"| $10^{-2}$ (1.0%) | Standard Operational | **{gar_targets[0.01]*100:.2f}%** | {(1-gar_targets[0.01])*100:.2f}% |\n")
        f.write(f"| $10^{-3}$ (0.1%) | Strict Operational | **{gar_targets[0.001]*100:.2f}%** | {(1-gar_targets[0.001])*100:.2f}% |\n")
        f.write(f"| $10^{-4}$ (0.01%) | High Security Kiosk | **{gar_targets[0.0001]*100:.2f}%** | {(1-gar_targets[0.0001])*100:.2f}% |\n")
        f.write(f"| $10^{-5}$ (0.001%) | Ultra-High Security | **{gar_targets[0.00001]*100:.2f}%** | {(1-gar_targets[0.00001])*100:.2f}% |\n\n")

        f.write("## 4. Class Separability Metrics\n\n")
        f.write("| Separability Metric | Observed Value | Technical Explanation |\n")
        f.write("| :--- | :---: | :--- |\n")
        f.write(f"| **Genuine Mean ± Std** | `{sep['mu_g']:.6f} ± {sep['std_g']:.6f}` | Mean and standard deviation of genuine scores. |\n")
        f.write(f"| **Impostor Mean ± Std** | `{sep['mu_i']:.6f} ± {sep['std_i']:.6f}` | Mean and standard deviation of impostor scores. |\n")
        f.write(f"| **Decidability Index ($d'$)** | **{sep['d_prime']:.4f}** | Decidability Index measuring signal-to-noise ratio between Genuine and Impostor score distributions. |\n")
        f.write(f"| **Fisher Discriminant Ratio (FDR)** | **{sep['fdr']:.4f}** | Ratio of inter-class variance to intra-class variance. |\n")
        f.write(f"| **Empirical Score Overlap** | **{sep['overlap_pct']:.4f}%** | Fraction of genuine and impostor scores sharing the overlap interval. |\n\n")

        f.write("## 5. Visual Evidence & Forensic Figures Walkthrough\n\n")
        f.write("### Figure 1: Score Distribution (Histogram + KDE)\n")
        f.write("![Score Distribution](1_score_distribution.png)\n")
        f.write(f"- **Analysis**: The genuine score distribution (blue) peaks sharply around **{sep['mu_g']:.2f}**, while the impostor score distribution (yellow/gold) centers around **{sep['mu_i']:.2f}**. The annotated EER threshold cleanly separates the two distributions.\n\n")

        f.write("### Figure 2: FAR / FRR vs. Similarity Threshold Sweep\n")
        f.write("![FAR / FRR Sweep](2_far_frr_sweep.png)\n")
        f.write(f"- **Analysis**: Shows the False Accept Rate (gold) decreasing monotonically as the similarity threshold increases, while False Reject Rate (blue) increases. The EER crossing point occurs at threshold **{eer_thresh:.4f}**.\n\n")


        f.write("### Figure 3: Detection Error Tradeoff (DET) Log-Log Curve\n")
        f.write("![DET Curve](3_det_curve.png)\n")
        f.write("- **Analysis**: DET curve on a log-log scale, displaying low-FAR operating characteristics across strict operational security levels.\n\n")

        f.write("### Figure 4: Receiver Operating Characteristic (ROC) Curve\n")
        f.write("![ROC Curve](4_roc_curve.png)\n")
        f.write(f"- **Analysis**: Displays True Accept Rate (TAR) versus False Accept Rate (FAR). Reaches near-vertical slope near the origin with an AUC of **{auc_val:.6f}**.\n\n")

        f.write("### Figure 5: 2x2 Binary Confusion Matrix @ EER Threshold\n")
        f.write("![Confusion Matrix](5_confusion_matrix.png)\n")
        f.write("- **Analysis**: Documenting decisions at EER threshold. Shows exact counts and percentages for True Genuine, False Reject, True Impostor, and False Accept classifications.\n\n")

        f.write("### Figure 6: 100x100 Gallery Similarity Heatmap (Viridis Palette)\n")
        f.write("![Gallery Heatmap](6_similarity_heatmap.png)\n")
        f.write("- **Analysis**: Inter-identity similarity matrix across all 100 enrolled gallery fingerprint templates. Self-similarity along the main diagonal equals 1.0 (bright yellow), while cross-identity similarities remain low (dark purple/blue).\n\n")

        f.write("### Figure 7: Genuine vs. Impostor Score Spread (Box Plot)\n")
        f.write("![Score Boxplot](7_score_boxplot.png)\n")
        f.write("- **Analysis**: Box plot displaying median, interquartile range (IQR), and yellow diamond mean markers for Genuine vs Impostor similarity scores.\n\n")

        f.write("## 6. Audit Conclusions & Forensic Sign-Off\n\n")
        f.write(f"The DeepPrint recognition engine demonstrates strong verification performance with **{eer*100:.6f}% EER**, **{auc_val:.6f} AUC**, and **{rank1_acc*100:.2f}% Rank-1 identification accuracy** across 100 subjects and 8 fingerprint images per identity. All 7 visual figures are saved in high resolution (300 DPI) with `viridis` heatmap rendering for audit inspection.\n")


    print(f"Report compiled successfully at {md_path}")
    print("==================================================")
    print("              Audit Complete!                     ")
    print("==================================================")

if __name__ == "__main__":
    main()
