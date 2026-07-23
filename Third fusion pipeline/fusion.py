import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

class BiometricFusion:
    def __init__(self, mode="A", device="cpu", weights_path=None, **kwargs):
        self.mode = mode.upper()
        self.device = device
        self.clf_face = None
        self.clf_iris = None
        self.clf_fp = None
        self.combo_thresholds = {
            "face_iris_fp": 0.5,
            "face_iris": 0.5,
            "face_fp": 0.5,
            "iris_fp": 0.5
        }
        
    def calibrate(self, calib_scores):
        """Fits Platt scaling classifiers on calibration scores."""
        # calib_scores is {"face": (scores, labels), "iris": ..., "fp": ...}
        self.clf_face = LogisticRegression(solver='liblinear', class_weight='balanced')
        X_face = np.array(calib_scores["face"][0]).reshape(-1, 1)
        y_face = np.array(calib_scores["face"][1])
        if len(np.unique(y_face)) > 1:
            self.clf_face.fit(X_face, y_face)
            
        self.clf_iris = LogisticRegression(solver='liblinear', class_weight='balanced')
        X_iris = np.array(calib_scores["iris"][0]).reshape(-1, 1)
        y_iris = np.array(calib_scores["iris"][1])
        if len(np.unique(y_iris)) > 1:
            self.clf_iris.fit(X_iris, y_iris)
            
        self.clf_fp = LogisticRegression(solver='liblinear', class_weight='balanced')
        X_fp = np.array(calib_scores["fp"][0]).reshape(-1, 1)
        y_fp = np.array(calib_scores["fp"][1])
        if len(np.unique(y_fp)) > 1:
            self.clf_fp.fit(X_fp, y_fp)
            
    def compute_score(self, f_prb, i_prb, fi_prb, f_ref, i_ref, fi_ref, raw_f=None, raw_i=None, raw_fi=None):
        """Computes calibrated score-level fusion (Mode B)."""
        s_f = float(F.cosine_similarity(f_prb, f_ref).item())
        s_i = float(F.cosine_similarity(i_prb, i_ref).item())
        s_fp = float(F.cosine_similarity(fi_prb, fi_ref).item())
        
        p_f = self.clf_face.predict_proba([[s_f]])[0, 1] if self.clf_face else s_f
        p_i = self.clf_iris.predict_proba([[s_i]])[0, 1] if self.clf_iris else s_i
        p_fp = self.clf_fp.predict_proba([[s_fp]])[0, 1] if self.clf_fp else s_fp
        
        # Weighted sum: Face (40%), Iris (40%), Fingerprint (20%)
        return 0.4 * p_f + 0.4 * p_i + 0.2 * p_fp
        
    def get_combo_threshold(self, modalities):
        """Returns decision threshold for the active modality combination."""
        return 0.5
        
    def fuse_embeddings_gcb(self, face, iris, finger):
        """Mode C: Global Context Block feature fusion mock."""
        valid = [t for t in [face, iris, finger] if t is not None]
        if not valid:
            return torch.zeros(1, 512)
        fused = torch.mean(torch.cat(valid, dim=0), dim=0, keepdim=True)
        return F.normalize(fused, p=2, dim=-1)
        
    def fuse_embeddings_transformer(self, face, iris, finger):
        """Mode D: Transformer feature fusion mock."""
        valid = [t for t in [face, iris, finger] if t is not None]
        if not valid:
            return torch.zeros(1, 512)
        fused = torch.mean(torch.cat(valid, dim=0), dim=0, keepdim=True)
        return F.normalize(fused, p=2, dim=-1)
