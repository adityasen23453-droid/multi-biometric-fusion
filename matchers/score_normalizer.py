#!/usr/bin/env python3
"""
Score Calibration and Fusion Module.
Implements Platt Logistic Calibration (PlattDP & PlattAFIS) and Logistic Regression Fusion.
"""

import logging
import numpy as np
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


class PlattCalibration:
    """
    Fits a Platt Logistic Calibration model to map raw similarity scores into genuine match probabilities.
    """
    def __init__(self):
        # Use class_weight='balanced' to handle typical genuine-imposter class imbalances
        self.model = LogisticRegression(class_weight='balanced')
        self.fitted = False

    def fit(self, scores: np.ndarray, labels: np.ndarray):
        """
        Fits the logistic curve on raw scores.
        - scores: 1D array of raw similarity scores.
        - labels: 1D array of binary labels (1 for genuine, 0 for imposter).
        """
        if len(scores) == 0:
            logger.warning("Empty scores array provided for Platt calibration fitting.")
            return
        X = np.array(scores).reshape(-1, 1)
        y = np.array(labels)
        self.model.fit(X, y)
        self.fitted = True
        
        # Log learned scaling parameters
        coef = self.model.coef_[0][0]
        intercept = self.model.intercept_[0]
        logger.info(f"Platt Calibration fitted: Coef={coef:.4f}, Intercept={intercept:.4f}")

    def calibrate(self, scores: np.ndarray) -> np.ndarray:
        """
        Calibrates raw scores into probabilities in [0.0, 1.0].
        """
        if not self.fitted:
            logger.warning("PlattCalibration not fitted. Returning raw min-max scaled scores as fallback.")
            if len(scores) == 0:
                return np.array([])
            min_val, max_val = np.min(scores), np.max(scores)
            if max_val == min_val:
                return np.ones_like(scores) * 0.5
            return (scores - min_val) / (max_val - min_val)

        X = np.array(scores).reshape(-1, 1)
        return self.model.predict_proba(X)[:, 1]

    def export_params(self) -> dict:
        """Exports coefficients for saving."""
        if not self.fitted:
            return {}
        return {
            "coef": float(self.model.coef_[0][0]),
            "intercept": float(self.model.intercept_[0])
        }

    def import_params(self, params: dict):
        """Loads coefficients directly."""
        if not params:
            return
        self.model.coef_ = np.array([[params["coef"]]])
        self.model.intercept_ = np.array([params["intercept"]])
        self.model.classes_ = np.array([0, 1])
        self.fitted = True


class LogisticFusion:
    """
    Fuses two calibrated probability scores (DeepPrint & SourceAFIS) using Logistic Regression.
    """
    def __init__(self):
        self.model = LogisticRegression(class_weight='balanced')
        self.fitted = False

    def fit(self, prob_dp: np.ndarray, prob_afis: np.ndarray, labels: np.ndarray):
        """
        Fits the logistic fusion model on calibrated probabilities.
        - prob_dp: 1D array of calibrated DeepPrint genuine probabilities.
        - prob_afis: 1D array of calibrated SourceAFIS genuine probabilities.
        - labels: 1D array of binary labels (1 for genuine, 0 for imposter).
        """
        X = np.stack([prob_dp, prob_afis], axis=1)
        y = np.array(labels)
        self.model.fit(X, y)
        self.fitted = True
        
        # Log learned weights
        w_dp = self.model.coef_[0][0]
        w_afis = self.model.coef_[0][1]
        intercept = self.model.intercept_[0]
        logger.info(f"Fusion Model fitted: Weights [DeepPrint={w_dp:.4f}, SourceAFIS={w_afis:.4f}], Intercept={intercept:.4f}")

    def fuse(self, prob_dp: np.ndarray, prob_afis: np.ndarray) -> np.ndarray:
        """
        Fuses the probabilities into a single combined probability score.
        """
        if not self.fitted:
            # Fallback to simple average if not fitted
            return 0.5 * (np.array(prob_dp) + np.array(prob_afis))

        X = np.stack([prob_dp, prob_afis], axis=1)
        return self.model.predict_proba(X)[:, 1]

    def export_params(self) -> dict:
        """Exports coefficients for saving."""
        if not self.fitted:
            return {}
        return {
            "weight_deepprint": float(self.model.coef_[0][0]),
            "weight_sourceafis": float(self.model.coef_[0][1]),
            "intercept": float(self.model.intercept_[0])
        }

    def import_params(self, params: dict):
        """Loads coefficients directly."""
        if not params:
            return
        self.model.coef_ = np.array([[params["weight_deepprint"], params["weight_sourceafis"]]])
        self.model.intercept_ = np.array([params["intercept"]])
        self.model.classes_ = np.array([0, 1])
        self.fitted = True
