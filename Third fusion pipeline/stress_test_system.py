"""
stress_test_system.py
---------------------
Advanced stress-test suite for multi-modal biometric systems.
Adapted to run directly on the cached templates of the biometric system.
"""

import os
import sys
from pathlib import Path

# Add script directory and parent directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import time
import pickle
import random
import argparse
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Local imports
from fusion import BiometricFusion
from metrics import BiometricMetrics

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class StressTester:
    def __init__(self, fusion: BiometricFusion, modalities: List[str]):
        self.fusion = fusion
        self.modalities = modalities

    def _fuse_tensors(self, tensors):
        if self.fusion.mode == "C":
            face = tensors[0] if self.modalities[0] == "face" else None
            iris = tensors[1] if self.modalities[1] == "iris" else None
            finger = tensors[2] if self.modalities[2] == "fingerprint" else None
            return self.fusion.fuse_embeddings_gcb(face, iris, finger)
        elif self.fusion.mode == "D":
            face = tensors[0] if self.modalities[0] == "face" else None
            iris = tensors[1] if self.modalities[1] == "iris" else None
            finger = tensors[2] if self.modalities[2] == "fingerprint" else None
            return self.fusion.fuse_embeddings_transformer(face, iris, finger)
        else:
            valid = [t for t in tensors if t is not None]
            if not valid:
                return torch.zeros(1, 512, device=DEVICE)
            return torch.mean(torch.cat(valid, dim=0), dim=0, keepdim=True)

    def test_hard_negatives(
        self,
        gallery: Dict[str, torch.Tensor],
        probes: Dict[str, List[List[Optional[torch.Tensor]]]],
    ) -> Dict[str, Any]:
        """Find the impostor with highest similarity for each probe."""
        gallery_ids = list(gallery.keys())
        gal_stack = torch.stack([gallery[uid] for uid in gallery_ids])

        hard_results = []
        for uid, p_list in probes.items():
            for p_tensors in p_list:
                f_tensors = []
                for i, mod in enumerate(self.modalities):
                    if p_tensors[i] is not None:
                        f_tensors.append(p_tensors[i].unsqueeze(0).to(DEVICE))
                    else:
                        f_tensors.append(None)
                p_emb = self._fuse_tensors(f_tensors).squeeze(0)
                sims = F.cosine_similarity(gal_stack, p_emb.unsqueeze(0), dim=1).cpu().numpy()
                
                if uid in gallery_ids:
                    idx = gallery_ids.index(uid)
                    gen_sim = sims[idx]
                    sims[idx] = -1.0
                else:
                    gen_sim = None
                    
                hard_neg_sim = float(np.max(sims))
                hard_neg_id = gallery_ids[np.argmax(sims)] if np.max(sims) > -1 else None
                hard_results.append({
                    "probe_id": uid,
                    "genuine_sim": gen_sim,
                    "hard_neg_sim": hard_neg_sim,
                    "hard_neg_id": hard_neg_id,
                    "margin": (gen_sim - hard_neg_sim) if gen_sim is not None else None,
                })
        return {"hard_negatives": hard_results}

    def test_ultra_low_far(
        self,
        gen_scores: np.ndarray,
        imp_scores: np.ndarray,
        target_far: float = 1e-5,
    ) -> Dict[str, float]:
        """Compute threshold and FRR at extremely low FAR."""
        if len(imp_scores) == 0 or len(gen_scores) == 0:
            return {"threshold": 0.0, "frr": 1.0, "far_actual": 0.0}

        sorted_imp = np.sort(imp_scores)[::-1]
        idx = max(0, int(len(sorted_imp) * target_far) - 1)
        threshold = sorted_imp[idx] if idx < len(sorted_imp) else sorted_imp[-1]

        far_actual = np.sum(imp_scores >= threshold) / len(imp_scores)
        frr = np.sum(gen_scores < threshold) / len(gen_scores)
        return {"threshold": float(threshold), "frr": float(frr), "far_actual": float(far_actual)}

    def test_robustness(
        self,
        gallery: Dict[str, torch.Tensor],
        probes: Dict[str, List[List[Optional[torch.Tensor]]]],
        severities: List[float] = [0.2, 0.5, 0.8],
    ) -> Dict[str, Any]:
        """Simulate adversarial robustness test (adds random perturbation to tensors)."""
        results = {"noise": {"severities": {}, "baseline_eer": 0.0}}
        
        # Baseline EER
        gen_scores, imp_scores = self._compute_scores(gallery, probes)
        baseline_eer = self._compute_eer(gen_scores, imp_scores)
        results["noise"]["baseline_eer"] = baseline_eer

        for sev in severities:
            # Simulate embedding degradation by adding gaussian noise
            perturbed_probes = {}
            for uid, p_list in probes.items():
                perturbed_probes[uid] = []
                for p_tensors in p_list:
                    pert = []
                    for t in p_tensors:
                        if t is not None:
                            noise = torch.randn_like(t) * sev * 0.1
                            pert.append(F.normalize(t + noise, p=2, dim=0))
                        else:
                            pert.append(None)
                    perturbed_probes[uid].append(pert)
            gen_s, imp_s = self._compute_scores(gallery, perturbed_probes)
            eer = self._compute_eer(gen_s, imp_s)
            results["noise"]["severities"][sev] = {
                "eer": eer,
                "degradation": eer - baseline_eer,
            }
        return results

    def test_modality_dropout(
        self,
        gallery: Dict[str, torch.Tensor],
        probes: Dict[str, List[List[Optional[torch.Tensor]]]],
    ) -> Dict[str, float]:
        """Mask out one modality and see EER degradation."""
        results = {}
        # Baseline: all modalities
        gen_all, imp_all = self._compute_scores(gallery, probes)
        baseline_eer = self._compute_eer(gen_all, imp_all)
        results["baseline"] = baseline_eer

        for drop_idx, mod in enumerate(self.modalities):
            # Drop modality during score computation
            gallery_ids = list(gallery.keys())
            gal_dropped = []
            for uid in gallery_ids:
                # Re-fuse with dropped modality
                tensors = []
                for idx in range(len(self.modalities)):
                    if idx == drop_idx:
                        tensors.append(None)
                    else:
                        tensors.append(gallery[uid].unsqueeze(0).to(DEVICE))
                gal_dropped.append(self._fuse_tensors(tensors))
            gal_stack = torch.cat(gal_dropped, dim=0)

            gen_scores, imp_scores = [], []
            for uid, p_list in probes.items():
                for p_tensors in p_list:
                    tensors = []
                    for idx, t in enumerate(p_tensors):
                        if idx == drop_idx or t is None:
                            tensors.append(None)
                        else:
                            tensors.append(t.unsqueeze(0).to(DEVICE))
                    p_vec = self._fuse_tensors(tensors)
                    sims = F.cosine_similarity(gal_stack, p_vec, dim=1).cpu().numpy()
                    if uid in gallery_ids:
                        gen_scores.append(float(sims[gallery_ids.index(uid)]))
                    for j, g_uid in enumerate(gallery_ids):
                        if g_uid != uid:
                            imp_scores.append(float(sims[j]))
            eer_drop = self._compute_eer(np.array(gen_scores), np.array(imp_scores))
            results[f"drop_{mod}"] = eer_drop
        return results

    def _compute_scores(self, gallery, probes):
        gallery_ids = list(gallery.keys())
        gal_stack = torch.stack([gallery[uid] for uid in gallery_ids])
        gen_scores, imp_scores = [], []
        for uid, p_list in probes.items():
            for p_tensors in p_list:
                f_tensors = []
                for i, mod in enumerate(self.modalities):
                    if p_tensors[i] is not None:
                        f_tensors.append(p_tensors[i].unsqueeze(0).to(DEVICE))
                    else:
                        f_tensors.append(None)
                p_vec = self._fuse_tensors(f_tensors)
                sims = F.cosine_similarity(gal_stack, p_vec, dim=1).cpu().numpy()
                if uid in gallery_ids:
                    gen_scores.append(float(sims[gallery_ids.index(uid)]))
                for j, g_uid in enumerate(gallery_ids):
                    if g_uid != uid:
                        imp_scores.append(float(sims[j]))
        return np.array(gen_scores), np.array(imp_scores)

    def _compute_eer(self, gen_scores, imp_scores):
        if len(gen_scores) == 0 or len(imp_scores) == 0:
            return 1.0
        metrics = BiometricMetrics(gen_scores.tolist(), imp_scores.tolist())
        eer, _ = metrics.compute_eer()
        return eer

def main():
    parser = argparse.ArgumentParser(description="Stress Test Suite for Biometric Fusion")
    parser.add_argument("--data_dir", type=str, default="Chimeric_Dataset_Noisy", help="Dataset directory")
    parser.add_argument("--weights_dir", type=str, default="models", help="Weights folder")
    parser.add_argument("--modalities", type=str, nargs="+", default=["face", "iris", "fingerprint"])
    parser.add_argument("--fusion", type=str, default="c", choices=["a", "b", "c", "d"], help="Fusion mode to test")
    parser.add_argument("--output_dir", type=str, default="reports/stress_test", help="Output directory")
    parser.add_argument("--cross_data_dir", type=str, default=None, help="Cross dataset directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print("=" * 70)
    print("  STRESS TEST SUITE – BIOMETRIC FUSION SYSTEM")
    print("=" * 70)

    # 1. Load cached embeddings
    cache_path = "transformer_templates_cache.pkl"
    if not os.path.exists(cache_path):
        print(f"[ERROR] Cache not found: {cache_path}")
        return
        
    with open(cache_path, "rb") as f:
        cache_data = pickle.load(f)

    # 2. Partition eval subjects
    all_subjects = sorted(list(cache_data["gallery"].keys()))
    random.seed(42)
    shuffled = list(all_subjects)
    random.shuffle(shuffled)
    n_calib = min(60, int(len(shuffled) * 0.6))
    eval_subjs = sorted(shuffled[n_calib:])

    print(f"  Enrolled subjects (eval): {len(eval_subjs)}")

    # 3. Build gallery and probes tensors
    gallery = {}
    probes = {}
    fusion = BiometricFusion(mode=args.fusion.upper(), device="cpu")

    for uid in eval_subjs:
        subj_str = f"Person_{uid:03d}"
        g_tensors = []
        for mod in args.modalities:
            emb = torch.tensor(cache_data["gallery"][uid][mod]["embedding"])
            g_tensors.append(emb.unsqueeze(0).to(DEVICE))
            
        # Fuse gallery template
        if args.fusion.lower() == "c":
            f = fusion.fuse_embeddings_gcb(g_tensors[0], g_tensors[1], g_tensors[2]).squeeze(0)
        elif args.fusion.lower() == "d":
            f = fusion.fuse_embeddings_transformer(g_tensors[0], g_tensors[1], g_tensors[2]).squeeze(0)
        else:
            f = torch.mean(torch.cat(g_tensors, dim=0), dim=0, keepdim=True).squeeze(0)
            
        gallery[subj_str] = F.normalize(f, p=2, dim=0)

        # Probes
        probe_list = []
        min_lens = min(
            len(cache_data["probes"][uid]["face"]),
            len(cache_data["probes"][uid]["iris"]),
            len(cache_data["probes"][uid]["fingerprint"])
        )
        for idx in range(min_lens):
            p_tensors = []
            for mod in args.modalities:
                emb = torch.tensor(cache_data["probes"][uid][mod][idx]["embedding"])
                p_tensors.append(emb)
            probe_list.append(p_tensors)
        probes[subj_str] = probe_list

    # 4. Instantiate tester & run stress tests
    tester = StressTester(fusion, args.modalities)

    # Hard negatives
    print("\n[3.1] Test: Hard-Negative Mining...")
    hard_res = tester.test_hard_negatives(gallery, probes)
    margins = [r["margin"] for r in hard_res["hard_negatives"] if r["margin"] is not None]
    min_margin = min(margins) if margins else 0.0
    avg_margin = np.mean(margins) if margins else 0.0
    print(f"  Minimum genuine-impostor margin: {min_margin:.6f}")
    print(f"  Average margin: {avg_margin:.6f}")

    # Ultra-low FAR
    print("\n[3.2] Test: Ultra-Low FAR (0.001%)...")
    gen_scores, imp_scores = tester._compute_scores(gallery, probes)
    ultra_res = tester.test_ultra_low_far(gen_scores, imp_scores, target_far=1e-5)
    print(f"  Threshold @ FAR=0.001%: {ultra_res['threshold']:.6f}")
    print(f"  FRR @ FAR=0.001%: {ultra_res['frr']*100:.2f}%")

    # Robustness
    print("\n[3.3] Test: Adversarial Robustness (Simulated Noise)...")
    rob_res = tester.test_robustness(gallery, probes)
    for sev in [0.2, 0.5, 0.8]:
        stats = rob_res["noise"]["severities"][sev]
        print(f"  Noise Severity {sev:.1f} | EER: {stats['eer']*100:.2f}% (Degradation: {stats['degradation']*100:.2f}%)")

    # Modality Dropout
    print("\n[3.4] Test: Modality Dropout (Graceful Degradation)...")
    drop_res = tester.test_modality_dropout(gallery, probes)
    print(f"  Baseline EER: {drop_res['baseline']*100:.2f}%")
    for mod in args.modalities:
        print(f"  Drop {mod.upper()} EER: {drop_res.get(f'drop_{mod}', 1.0)*100:.2f}%")

    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_serializable(x) for x in obj]
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        return obj

    # Save JSON report
    report = {
        "modalities": args.modalities,
        "fusion_mode": args.fusion,
        "hard_negatives": {"min_margin": min_margin, "avg_margin": avg_margin},
        "ultra_low_far": ultra_res,
        "modality_dropout": drop_res,
        "robustness": rob_res
    }
    out_path = Path(args.output_dir) / "stress_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(make_serializable(report), f, indent=4)
    print(f"\n[OK] Stress test report saved to: {out_path}")

if __name__ == "__main__":
    main()
