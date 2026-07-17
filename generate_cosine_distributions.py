import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

def compute_eer(genuine_scores, imposter_scores):
    """Computes Equal Error Rate (EER) and the crossing threshold via interpolation."""
    gen_scores = np.sort(genuine_scores)
    imp_scores = np.sort(imposter_scores)
    
    thresholds = np.unique(np.concatenate([gen_scores, imp_scores]))
    thresholds = np.concatenate([[thresholds[0] - 0.01], thresholds, [thresholds[-1] + 0.01]])
    
    n_imp = len(imp_scores)
    n_gen = len(gen_scores)
    
    # FAR(T) is fraction of impostors >= T
    far = (n_imp - np.searchsorted(imp_scores, thresholds, side='left')) / n_imp
    # FRR(T) is fraction of genuines < T
    frr = np.searchsorted(gen_scores, thresholds, side='left') / n_gen
    
    diffs = far - frr
    crossing_idx = -1
    for idx in range(len(diffs) - 1):
        if (diffs[idx] >= 0 and diffs[idx+1] < 0) or (diffs[idx] <= 0 and diffs[idx+1] > 0):
            crossing_idx = idx
            break
            
    if crossing_idx != -1:
        t_low, t_high = thresholds[crossing_idx], thresholds[crossing_idx+1]
        y_low, y_high = diffs[crossing_idx], diffs[crossing_idx+1]
        opt_thresh = t_low - y_low * (t_high - t_low) / (y_high - y_low)
        opt_far = far[crossing_idx] + (opt_thresh - t_low) * (far[crossing_idx+1] - far[crossing_idx]) / (t_high - t_low)
        opt_frr = frr[crossing_idx] + (opt_thresh - t_low) * (far[crossing_idx+1] - far[crossing_idx]) / (t_high - t_low)
        eer = (opt_far + opt_frr) / 2.0
    else:
        closest_idx = np.argmin(np.abs(diffs))
        opt_thresh = thresholds[closest_idx]
        eer = (far[closest_idx] + frr[closest_idx]) / 2.0
        
    return eer, opt_thresh

def main():
    cache_path = "transformer_templates_cache.pkl"
    if not os.path.exists(cache_path):
        print(f"Error: {cache_path} not found.")
        return
        
    with open(cache_path, "rb") as f:
        data = pickle.load(f)
        
    gallery = data["gallery"]
    probes = data["probes"]
    
    modalities = ["face", "iris", "fingerprint"]
    display_names = {
        "face": "Face",
        "iris": "Iris",
        "fingerprint": "Fingerprint"
    }
    
    os.makedirs("audit_results/distributions", exist_ok=True)
    
    # Enable modern clean styling features
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
    plt.rcParams['axes.edgecolor'] = '#333333'
    plt.rcParams['axes.linewidth'] = 0.8
    
    for mod in modalities:
        print(f"Processing modality: {mod}...")
        genuine_scores = []
        imposter_scores = []
        
        # 1. Genuine comparisons
        for i in sorted(gallery.keys()):
            gal_emb = gallery[i][mod].get("embedding")
            if gal_emb is None:
                continue
            
            # Normalize gallery
            gal_norm = gal_emb / np.linalg.norm(gal_emb)
            
            # Compare with own probes
            for probe_info in probes[i][mod]:
                prb_emb = probe_info.get("embedding")
                if prb_emb is None:
                    continue
                prb_norm = prb_emb / np.linalg.norm(prb_emb)
                sim = float(np.dot(gal_norm, prb_norm))
                genuine_scores.append(sim)
                
        # 2. Imposter comparisons
        for j in sorted(gallery.keys()):
            gal_emb = gallery[j][mod].get("embedding")
            if gal_emb is None:
                continue
            gal_norm = gal_emb / np.linalg.norm(gal_emb)
            
            for i in sorted(probes.keys()):
                if i == j:
                    continue
                for probe_info in probes[i][mod]:
                    prb_emb = probe_info.get("embedding")
                    if prb_emb is None:
                        continue
                    prb_norm = prb_emb / np.linalg.norm(prb_emb)
                    sim = float(np.dot(gal_norm, prb_norm))
                    imposter_scores.append(sim)
                    
        genuine_scores = np.array(genuine_scores)
        imposter_scores = np.array(imposter_scores)
        
        print(f"  Genuine comparisons: {len(genuine_scores)}")
        print(f"  Imposter comparisons: {len(imposter_scores)}")
        
        # Compute EER
        eer, eer_thresh = compute_eer(genuine_scores, imposter_scores)
        print(f"  EER: {eer * 100:.4f}%")
        print(f"  Threshold: {eer_thresh:.4f}")
        
        # Plot distributions
        fig, ax = plt.subplots(figsize=(10, 6.5))
        
        # Soft coral/peach for imposter, soft periwinkle blue for genuine
        # Alpha=0.6 for perfect overlap visibility, no edge lines to keep it clean
        ax.hist(imposter_scores, bins=100, alpha=0.6, label="Imposter Scores", color="#ff9e91", density=True, edgecolor='none')
        ax.hist(genuine_scores, bins=100, alpha=0.6, label="Genuine Scores", color="#99b3f2", density=True, edgecolor='none')
        
        # EER threshold dashed line
        ax.axvline(eer_thresh, color="black", linestyle="--", linewidth=1.5, label=f"EER Threshold ({eer_thresh:.4f})")
        
        # Title and Labels
        ax.set_title(f"{display_names[mod]} Cosine Similarity Distributions", fontsize=15, fontweight="bold", pad=15, color="#111111")
        ax.set_xlabel("Cosine Similarity Score", fontsize=12, labelpad=8)
        ax.set_ylabel("Density", fontsize=12, labelpad=8)
        
        # Grid lines: very light grey
        ax.grid(True, linestyle="-", alpha=0.15, color="#c0c0c0")
        
        # Legend styling
        ax.legend(loc="upper left", fontsize=11, frameon=True, facecolor="white", edgecolor="none", shadow=False)
        
        # Clean background and layout
        plt.tight_layout()
        
        # Save plot
        out_png = f"audit_results/distributions/{mod}_cosine_distributions.png"
        plt.savefig(out_png, dpi=300)
        plt.close()
        print(f"  Saved plot to {out_png}")

if __name__ == "__main__":
    main()
