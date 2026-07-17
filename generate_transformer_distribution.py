import os
import random
import pickle
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Set seeds for reproducibility
RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

class BiometricTransformerFusion(nn.Module):
    def __init__(self, d_model=128):
        super().__init__()
        # Input size: 1024 (512 for Gallery + 512 for Probe concatenated)
        self.proj_face = nn.Linear(1024, d_model)
        self.proj_iris = nn.Linear(1024, d_model)
        self.proj_fp = nn.Linear(1024, d_model)
        
        # Modality embeddings (Face = 0, Iris = 1, Fingerprint = 2)
        self.modality_embed = nn.Parameter(torch.randn(3, d_model))
        
        # Transformer Layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=256, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # Classification Head
        self.fc = nn.Linear(d_model, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, face_gal, face_prb, iris_gal, iris_prb, fp_gal, fp_prb, q_face, q_iris, q_fp):
        tokens = []
        weights = []
        
        # --- Face Modality ---
        if face_gal is not None and face_prb is not None:
            fg = torch.tensor(face_gal, dtype=torch.float32)
            fp = torch.tensor(face_prb, dtype=torch.float32)
            face_feat = torch.cat([fg * fp, torch.abs(fg - fp)], dim=-1).unsqueeze(0) # shape [1, 1024]
            t_face = self.proj_face(face_feat) + self.modality_embed[0]
            tokens.append(t_face)
            weights.append(q_face if q_face is not None else 1.0)
            
        # --- Iris Modality ---
        if iris_gal is not None and iris_prb is not None:
            ig = torch.tensor(iris_gal, dtype=torch.float32)
            ip = torch.tensor(iris_prb, dtype=torch.float32)
            iris_feat = torch.cat([ig * ip, torch.abs(ig - ip)], dim=-1).unsqueeze(0)
            t_iris = self.proj_iris(iris_feat) + self.modality_embed[1]
            tokens.append(t_iris)
            weights.append(q_iris if q_iris is not None else 1.0)
            
        # --- Fingerprint Modality ---
        if fp_gal is not None and fp_prb is not None:
            fpg = torch.tensor(fp_gal, dtype=torch.float32)
            fpp = torch.tensor(fp_prb, dtype=torch.float32)
            fp_feat = torch.cat([fpg * fpp, torch.abs(fpg - fpp)], dim=-1).unsqueeze(0)
            t_fp = self.proj_fp(fp_feat) + self.modality_embed[2]
            tokens.append(t_fp)
            weights.append(q_fp if q_fp is not None else 1.0)
            
        if len(tokens) == 0:
            return torch.tensor([0.0], dtype=torch.float32)
            
        # Stack tokens along sequence dimension -> shape: [1, seq_len, d_model]
        tokens_tensor = torch.stack(tokens, dim=1).squeeze(2)
        
        # Pass through Transformer encoder
        fused_tokens = self.transformer(tokens_tensor) # shape: [1, seq_len, d_model]
        
        # Quality-weighted pooling
        weights_tensor = torch.tensor(weights, dtype=torch.float32, device=fused_tokens.device)
        total_w = torch.sum(weights_tensor)
        if total_w > 1e-5:
            weights_tensor = weights_tensor / total_w
        else:
            weights_tensor = torch.ones_like(weights_tensor) / len(weights)
            
        # Weighted sum: [seq_len] * [seq_len, d_model] -> [d_model]
        fused_rep = torch.sum(fused_tokens.squeeze(0) * weights_tensor.unsqueeze(1), dim=0, keepdim=True)
        
        # Classification
        out = self.fc(fused_rep)
        return self.sigmoid(out).squeeze(0)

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
    weights_path = "transformer_model.pt"
    
    if not os.path.exists(cache_path):
        print(f"Error: {cache_path} not found.")
        return
    if not os.path.exists(weights_path):
        print(f"Error: {weights_path} not found.")
        return
        
    with open(cache_path, "rb") as f:
        data = pickle.load(f)
        
    gallery = data["gallery"]
    probes = data["probes"]
    
    # Evaluate across all 100 subjects in the dataset
    test_subjects = sorted(list(gallery.keys()))
    
    # Load Model
    model = BiometricTransformerFusion(d_model=128)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    
    genuine_scores = []
    imposter_scores = []
    
    with torch.no_grad():
        # --- Evaluate Genuine Scores ---
        for i in test_subjects:
            gal = gallery[i]
            prb_list = probes[i]
            
            min_len = min(len(prb_list["face"]), len(prb_list["iris"]), len(prb_list["fingerprint"]))
            for idx in range(min_len):
                f_p = prb_list["face"][idx] if len(prb_list["face"]) > 0 else {}
                i_p = prb_list["iris"][idx] if len(prb_list["iris"]) > 0 else {}
                fp_p = prb_list["fingerprint"][idx] if len(prb_list["fingerprint"]) > 0 else {}
                
                out = model(
                    face_gal=gal["face"].get("embedding"),
                    face_prb=f_p.get("embedding"),
                    iris_gal=gal["iris"].get("embedding"),
                    iris_prb=i_p.get("embedding"),
                    fp_gal=gal["fingerprint"].get("embedding"),
                    fp_prb=fp_p.get("embedding"),
                    q_face=gal["face"].get("quality"),
                    q_iris=i_p.get("quality"),
                    q_fp=fp_p.get("quality")
                )
                genuine_scores.append(out.item())
                
        # --- Evaluate Imposter Scores ---
        for i in test_subjects:
            prb_list = probes[i]
            
            for j in test_subjects:
                if i == j:
                    continue
                gal_j = gallery[j]
                
                min_len = min(len(prb_list["face"]), len(prb_list["iris"]), len(prb_list["fingerprint"]))
                for idx in range(min_len):
                    f_p = prb_list["face"][idx] if len(prb_list["face"]) > 0 else {}
                    i_p = prb_list["iris"][idx] if len(prb_list["iris"]) > 0 else {}
                    fp_p = prb_list["fingerprint"][idx] if len(prb_list["fingerprint"]) > 0 else {}
                    
                    out = model(
                        face_gal=gal_j["face"].get("embedding"),
                        face_prb=f_p.get("embedding"),
                        iris_gal=gal_j["iris"].get("embedding"),
                        iris_prb=i_p.get("embedding"),
                        fp_gal=gal_j["fingerprint"].get("embedding"),
                        fp_prb=fp_p.get("embedding"),
                        q_face=gal_j["face"].get("quality"),
                        q_iris=i_p.get("quality"),
                        q_fp=fp_p.get("quality")
                    )
                    imposter_scores.append(out.item())
                    
    genuine_scores = np.array(genuine_scores)
    imposter_scores = np.array(imposter_scores)
    
    print(f"Genuine comparisons:  {len(genuine_scores)}")
    print(f"Imposter comparisons: {len(imposter_scores)}")
    
    eer, eer_thresh = compute_eer(genuine_scores, imposter_scores)
    print(f"Cross-Transformer EER: {eer * 100:.4f}%")
    print(f"EER Threshold: {eer_thresh:.6f}")
    
    # Plot distributions
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
    plt.rcParams['axes.edgecolor'] = '#333333'
    plt.rcParams['axes.linewidth'] = 0.8
    
    fig, ax = plt.subplots(figsize=(10, 6.5))
    
    # Use relative frequency (weights normalized by count) to make both peaks 1.0 (100%) high and perfectly visible,
    # since the scores are extremely concentrated at exactly 0.0 and 1.0.
    ax.hist(imposter_scores, bins=20, range=(0.0, 1.0), weights=np.ones_like(imposter_scores)/len(imposter_scores), alpha=0.6, label="Imposter Scores", color="#ff9e91", edgecolor='white', linewidth=1.5)
    ax.hist(genuine_scores, bins=20, range=(0.0, 1.0), weights=np.ones_like(genuine_scores)/len(genuine_scores), alpha=0.6, label="Genuine Scores", color="#99b3f2", edgecolor='white', linewidth=1.5)
    
    # EER threshold line
    ax.axvline(eer_thresh, color="black", linestyle="--", linewidth=1.5, label=f"EER Threshold ({eer_thresh:.4f})")
    
    # Title and labels
    ax.set_title("Cross-Transformer Fusion Score Distributions", fontsize=15, fontweight="bold", pad=15, color="#111111")
    ax.set_xlabel("Fused Match Probability Score", fontsize=12, labelpad=8)
    ax.set_ylabel("Percentage of Scores", fontsize=12, labelpad=8)
    
    # Set X-axis limit with padding to prevent clipping of the bars at 0.0 and 1.0
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0.0, 1.1)
    
    # Grid lines
    ax.grid(True, linestyle="-", alpha=0.15, color="#c0c0c0")
    
    # Legend
    ax.legend(loc="upper center", fontsize=11, frameon=True, facecolor="white", edgecolor="none")
    
    plt.tight_layout()
    
    out_png = "audit_results/distributions/cross_transformer_distributions.png"
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"Saved plot to {out_png}")

if __name__ == "__main__":
    main()
