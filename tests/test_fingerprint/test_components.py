#!/usr/bin/env python3
"""
Unit Test Suite for Modernized Fingerprint recognition system components.
"""

import os
import sys
import unittest
import numpy as np
import torch

# Adjust sys.path to resolve root directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from extractors.sourceafis_client import SourceAFISClient
from extractors.deepprint_wrapper import DeepPrintWrapper, detect_poincare_core, align_rotation
from matchers.deepprint_matcher import DeepPrintMatcher
from matchers.sourceafis_matcher import SourceAFISMatcher
from matchers.score_normalizer import PlattCalibration, LogisticFusion


class TestSourceAFISClient(unittest.TestCase):
    def setUp(self):
        self.client = SourceAFISClient()

    def test_client_initialization(self):
        self.assertTrue(self.client.enabled, "SourceAFIS JPype JVM client failed to initialize.")

    def test_template_extraction_and_matching(self):
        if not self.client.enabled:
            self.skipTest("SourceAFIS JPype Client is disabled.")
            
        # Generate dummy 150x150 gray image
        img = (np.random.rand(150, 150) * 255).astype(np.uint8)
        
        # Extract template
        template = self.client.extract_template(img, dpi=500.0)
        self.assertIsInstance(template, str)
        self.assertTrue(len(template) > 100)
        
        # Match template with itself (should be very high similarity)
        score = self.client.match(template, template)
        self.assertIsInstance(score, float)
        self.assertTrue(score > 100.0)


class TestDeepPrintWrapper(unittest.TestCase):
    def setUp(self):
        # We can pass an empty weights path or a mock so that it doesn't fail if best_model.pyt is missing
        # But here we use best_model.pyt which exists in the workspace
        self.wrapper = DeepPrintWrapper(weights_path="best_model.pyt")

    def test_poincare_core_detection(self):
        # Create dummy image
        img = np.ones((256, 256), dtype=np.uint8) * 255
        xc, yc = detect_poincare_core(img)
        # Should return coordinates inside image boundaries
        self.assertTrue(0 <= xc < 256)
        self.assertTrue(0 <= yc < 256)

    def test_rotation_alignment(self):
        img = np.ones((256, 256), dtype=np.uint8) * 255
        aligned = align_rotation(img, 128, 128)
        self.assertEqual(aligned.shape, (256, 256))

    def test_preprocessing_pipeline(self):
        img = np.ones((256, 256), dtype=np.uint8) * 255
        tensor = self.wrapper.preprocess_image(img)
        # DeepPrint strictly expects (1, 1, 299, 299)
        self.assertEqual(tensor.shape, (1, 1, 299, 299))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertTrue(0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0)


class TestScoreNormalizer(unittest.TestCase):
    def test_platt_calibration(self):
        calibrator = PlattCalibration()
        
        # Generate dummy data
        dev_scores = np.concatenate([
            np.random.normal(loc=0.7, scale=0.1, size=100),  # genuine
            np.random.normal(loc=0.2, scale=0.1, size=100)   # imposter
        ])
        dev_labels = np.concatenate([
            np.ones(100),
            np.zeros(100)
        ])
        
        calibrator.fit(dev_scores, dev_labels)
        self.assertTrue(calibrator.fitted)
        
        # Test calibration
        test_scores = np.array([0.1, 0.5, 0.8])
        calibrated = calibrator.calibrate(test_scores)
        self.assertEqual(len(calibrated), 3)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in calibrated))
        # Higher score should map to higher genuine probability
        self.assertTrue(calibrated[0] < calibrated[1] < calibrated[2])

    def test_logistic_fusion(self):
        fusion = LogisticFusion()
        
        # Generate dummy calibrated probabilities
        prob_dp = np.concatenate([np.random.uniform(0.6, 1.0, 50), np.random.uniform(0.0, 0.4, 50)])
        prob_afis = np.concatenate([np.random.uniform(0.7, 1.0, 50), np.random.uniform(0.0, 0.3, 50)])
        labels = np.concatenate([np.ones(50), np.zeros(50)])
        
        fusion.fit(prob_dp, prob_afis, labels)
        self.assertTrue(fusion.fitted)
        
        # Test fusion
        fused = fusion.fuse(np.array([0.1, 0.9]), np.array([0.2, 0.8]))
        self.assertEqual(len(fused), 2)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in fused))
        self.assertTrue(fused[0] < fused[1])


if __name__ == "__main__":
    unittest.main()
