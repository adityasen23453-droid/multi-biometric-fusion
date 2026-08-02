#!/usr/bin/env python3
"""
SourceAFIS Matcher Module.
Compares templates using the JPype Client.
"""

class SourceAFISMatcher:
    """
    Computes similarity scores for SourceAFIS templates using the JPype client.
    """
    def __init__(self, client):
        self.client = client

    def match(self, template1_b64: str, template2_b64: str) -> float:
        """
        Matches two base64-encoded serialized binary templates.
        Returns the raw similarity score.
        """
        if not self.client or not self.client.enabled or not template1_b64 or not template2_b64:
            return 0.0
        try:
            return self.client.match(template1_b64, template2_b64)
        except Exception:
            return 0.0

    def batch_match(self, probe_template_b64: str, candidate_templates_b64: list) -> list:
        """
        Performs high-performance matching of a single probe against a list of candidates.
        Returns a list of raw matching scores.
        """
        if not self.client or not self.client.enabled or not probe_template_b64 or not candidate_templates_b64:
            return [0.0] * len(candidate_templates_b64)
        try:
            return self.client.batch_match(probe_template_b64, candidate_templates_b64)
        except Exception:
            return [0.0] * len(candidate_templates_b64)
