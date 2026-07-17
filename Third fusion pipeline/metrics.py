"""
metrics.py
----------
Biometric Evaluation Metrics Module.

Computes:
    FAR  – False Acceptance Rate:  P(accept | impostor)
    FRR  – False Rejection Rate:   P(reject  | genuine)
    EER  – Equal Error Rate:       threshold where FAR ≈ FRR

Usage:
    from core.metrics import BiometricMetrics

    scores_genuine  = [0.91, 0.87, 0.78, ...]   # cosine sims, genuine pairs
    scores_impostor = [0.12, 0.34, 0.05, ...]   # cosine sims, impostor pairs

    metrics = BiometricMetrics(scores_genuine, scores_impostor)
    results = metrics.evaluate()
    metrics.print_report()

    # Batch evaluation helper
    results = BiometricMetrics.batch_evaluate(
        inference_fn, user_db, test_pairs, fusion_mode='A'
    )
"""

from __future__ import annotations

import numpy as np
from typing import List, Dict, Tuple, Optional


class BiometricMetrics:
    """
    Strict biometric evaluation module.

    Args:
        genuine_scores  (List[float]): Similarity scores for genuine (same-person) pairs.
        impostor_scores (List[float]): Similarity scores for impostor (different-person) pairs.
        thresholds      (Optional): Custom threshold array. Auto-generated if None.
    """

    def __init__(
        self,
        genuine_scores:  List[float],
        impostor_scores: List[float],
        thresholds:      Optional[np.ndarray] = None,
    ) -> None:
        self.genuine_scores  = np.array(genuine_scores,  dtype=np.float64)
        self.impostor_scores = np.array(impostor_scores, dtype=np.float64)

        all_scores = np.concatenate([self.genuine_scores, self.impostor_scores])
        if thresholds is not None:
            self.thresholds = np.sort(thresholds)
        else:
            # 1000 evenly-spaced thresholds across the score range
            self.thresholds = np.linspace(all_scores.min(), all_scores.max(), 1000)

    # ─────────────────────────────────────────────────────────────────────────
    # Core Computations
    # ─────────────────────────────────────────────────────────────────────────

    def compute_far_frr_curve(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute FAR and FRR at each threshold.

        FAR(t) = |{impostor : score >= t}| / |impostor|
        FRR(t) = |{genuine  : score <  t}| / |genuine|

        Returns:
            far_arr (ndarray): FAR at each threshold.
            frr_arr (ndarray): FRR at each threshold.
        """
        n_genuine  = len(self.genuine_scores)
        n_impostor = len(self.impostor_scores)

        far_arr = np.empty(len(self.thresholds))
        frr_arr = np.empty(len(self.thresholds))

        for i, t in enumerate(self.thresholds):
            fa = np.sum(self.impostor_scores >= t)   # impostors accepted
            fr = np.sum(self.genuine_scores  <  t)   # genuines rejected

            far_arr[i] = fa / n_impostor if n_impostor > 0 else 0.0
            frr_arr[i] = fr / n_genuine  if n_genuine  > 0 else 0.0

        return far_arr, frr_arr

    def compute_eer(self) -> Tuple[float, float]:
        """
        Compute the Equal Error Rate (EER) – the operating point where FAR ≈ FRR.

        Method: Find the threshold where |FAR - FRR| is minimised.
        If exact equality is not achieved, interpolate linearly between the two
        adjacent points that straddle the crossing.

        Returns:
            eer       (float): Equal Error Rate in [0, 1].
            threshold (float): Decision threshold at EER.
        """
        far_arr, frr_arr = self.compute_far_frr_curve()

        # Difference signal flips sign at the EER crossing
        diff = far_arr - frr_arr

        # Find the index where FAR crosses FRR (diff changes from positive to negative)
        # since far_arr is decreasing and frr_arr is increasing, diff = far_arr - frr_arr is decreasing.
        crossing_idx = np.where(diff >= 0)[0]
        if len(crossing_idx) > 0:
            idx = crossing_idx[-1]  # Last index where diff is >= 0
            if idx < len(self.thresholds) - 1:
                d0, d1 = diff[idx], diff[idx + 1]
                if d0 != d1:
                    # Solve: d0 + (d1-d0)*alpha = 0 → alpha = -d0/(d1-d0)
                    alpha = -d0 / (d1 - d0)
                    alpha = float(np.clip(alpha, 0.0, 1.0))
                    eer_threshold = float(
                        self.thresholds[idx] +
                        alpha * (self.thresholds[idx + 1] - self.thresholds[idx])
                    )
                    eer = float(
                        far_arr[idx] +
                        alpha * (far_arr[idx + 1] - far_arr[idx])
                    )
                else:
                    eer_threshold = float(self.thresholds[idx])
                    eer = float((far_arr[idx] + frr_arr[idx]) / 2.0)
            else:
                eer_threshold = float(self.thresholds[idx])
                eer = float((far_arr[idx] + frr_arr[idx]) / 2.0)
        else:
            # All diffs are negative (FAR is always < FRR, e.g. at minimum threshold)
            eer_threshold = float(self.thresholds[0])
            eer = float((far_arr[0] + frr_arr[0]) / 2.0)

        return eer, eer_threshold

    def compute_far_at_frr(self, target_frr: float = 0.01) -> Tuple[float, float]:
        """
        Return the FAR at a specific FRR operating point (e.g., FAR at 1% FRR).

        Args:
            target_frr (float): Target FRR, default 0.01 (1%).

        Returns:
            far_at_target (float): FAR at the target FRR.
            threshold     (float): Corresponding threshold.
        """
        far_arr, frr_arr = self.compute_far_frr_curve()
        # Find threshold where FRR is closest to target
        idx = np.argmin(np.abs(frr_arr - target_frr))
        return float(far_arr[idx]), float(self.thresholds[idx])

    # ─────────────────────────────────────────────────────────────────────────
    # High-Level API
    # ─────────────────────────────────────────────────────────────────────────

    def evaluate(self) -> Dict[str, float]:
        """
        Run full evaluation and return all key metrics.

        Returns:
            dict with keys:
                eer, eer_threshold,
                far_at_eer, frr_at_eer,
                far_at_1pct_frr,
                n_genuine, n_impostor,
                mean_genuine_score, std_genuine_score,
                mean_impostor_score, std_impostor_score,
                decidability_index
        """
        far_arr, frr_arr = self.compute_far_frr_curve()
        eer, eer_thresh  = self.compute_eer()
        far_at_1, thresh_at_1 = self.compute_far_at_frr(0.01)

        # Score statistics
        mu_gen  = float(self.genuine_scores.mean())
        std_gen = float(self.genuine_scores.std())
        mu_imp  = float(self.impostor_scores.mean())
        std_imp = float(self.impostor_scores.std())

        # Decidability index d' (Fisher's discrimination)
        d_prime = abs(mu_gen - mu_imp) / (
            np.sqrt(0.5 * (std_gen**2 + std_imp**2)) + 1e-9
        )

        # FAR/FRR at EER threshold
        idx_eer = np.argmin(np.abs(self.thresholds - eer_thresh))
        far_at_eer = float(far_arr[idx_eer])
        frr_at_eer = float(frr_arr[idx_eer])

        return {
            "eer":                  eer,
            "eer_threshold":        eer_thresh,
            "far_at_eer":           far_at_eer,
            "frr_at_eer":           frr_at_eer,
            "far_at_1pct_frr":      far_at_1,
            "threshold_at_1pct_frr": thresh_at_1,
            "n_genuine":            len(self.genuine_scores),
            "n_impostor":           len(self.impostor_scores),
            "mean_genuine_score":   mu_gen,
            "std_genuine_score":    std_gen,
            "mean_impostor_score":  mu_imp,
            "std_impostor_score":   std_imp,
            "decidability_index":   float(d_prime),
        }

    def print_report(self) -> None:
        """Print a formatted evaluation report to stdout."""
        r = self.evaluate()
        print("=" * 60)
        print("  BIOMETRIC SYSTEM EVALUATION REPORT")
        print("=" * 60)
        print(f"  Genuine pairs  : {r['n_genuine']}")
        print(f"  Impostor pairs : {r['n_impostor']}")
        print("-" * 60)
        print(f"  Mean genuine  score : {r['mean_genuine_score']:.4f} "
              f"(±{r['std_genuine_score']:.4f})")
        print(f"  Mean impostor score : {r['mean_impostor_score']:.4f} "
              f"(±{r['std_impostor_score']:.4f})")
        print(f"  Decidability (d')   : {r['decidability_index']:.4f}")
        print("-" * 60)
        print(f"  EER             : {r['eer']*100:.3f}%")
        print(f"  EER Threshold   : {r['eer_threshold']:.6f}")
        print(f"  FAR @ EER       : {r['far_at_eer']*100:.3f}%")
        print(f"  FRR @ EER       : {r['frr_at_eer']*100:.3f}%")
        print(f"  FAR @ 1% FRR    : {r['far_at_1pct_frr']*100:.3f}%")
        print("=" * 60)

    # ─────────────────────────────────────────────────────────────────────────
    # Static helpers for building score lists from an inference engine
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def compute_genuine_impostor_scores(
        user_ids:    List[str],
        score_fn,               # Callable(uid_a, uid_b) -> float
    ) -> Tuple[List[float], List[float]]:
        """
        Build genuine and impostor score lists by exhaustive pair evaluation.

        IMPORTANT: ``user_ids`` must be a list where the same subject ID appears
        multiple times — once per sample/session.  For example::

            user_ids = ["Alice", "Alice", "Bob", "Bob"]  # 2 samples each

        Pairs (i, j) where ``user_ids[i] == user_ids[j]`` are genuine pairs.
        Pairs where they differ are impostor pairs.

        Args:
            user_ids:  List of subject IDs, one entry per sample image (may repeat).
            score_fn:  A callable that takes (index_a, index_b) and returns a
                       similarity score. Use with inference_engine.match_pair().

        Returns:
            genuine_scores, impostor_scores

        Note:
            If ``user_ids`` contains each subject exactly once (no repeats), then
            NO genuine pairs can be formed and ``genuine_scores`` will be empty.
            In that case, EER/AUC are undefined. Always use multi-sample datasets.
        """
        genuine_scores  = []
        impostor_scores = []

        n = len(user_ids)
        for i in range(n):
            for j in range(i + 1, n):
                uid_a = user_ids[i]
                uid_b = user_ids[j]
                score = score_fn(i, j)   # pass indices so score_fn can retrieve the sample
                if uid_a == uid_b:
                    genuine_scores.append(score)
                else:
                    impostor_scores.append(score)

        return genuine_scores, impostor_scores
