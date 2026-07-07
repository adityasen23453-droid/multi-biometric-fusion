#!/usr/bin/env python3
import os
import sys
import json
import random
import pickle
import numpy as np

# Ensure local import paths work
sys.path.append(os.path.abspath("."))
from extractors.sourceafis_client import SourceAFISClient

# Configuration
RANDOM_STATE = 42
CACHE_FILE = "multimodal_templates_cache.pkl"

def run_fingerprint_matching(client, eval_subjects, data):
    scores = {}
    
    # Run matching for all genuine and impostor pairs
    for i in eval_subjects:
        gal_name = f"Person_{i:03d}"
        gal_fp = data["gallery"][i]["fingerprint"]["template_b64"]
        if not gal_fp:
            continue
            
        # Genuine comparisons
        probes_i = data["probes"][i]["fingerprint"]
        for idx, p in enumerate(probes_i):
            probe_fp = p["template_b64"]
            if not probe_fp:
                continue
            key = f"{gal_name}_{gal_name}_{idx}"
            score = client.match(gal_fp, probe_fp)
            scores[key] = float(score)
            
        # Impostor comparisons
        for j in eval_subjects:
            if j == i:
                continue
            gal_other_name = f"Person_{j:03d}"
            gal_other_fp = data["gallery"][j]["fingerprint"]["template_b64"]
            if not gal_other_fp:
                continue
                
            for idx, p in enumerate(probes_i):
                probe_fp = p["template_b64"]
                if not probe_fp:
                    continue
                key = f"{gal_other_name}_{gal_name}_{idx}"
                score = client.match(gal_other_fp, probe_fp)
                scores[key] = float(score)
                
    return scores

def main():
    print("==================================================")
    print("      Fingerprint Matcher Determinism Test        ")
    print("==================================================")
    
    # 1. Load data
    if not os.path.exists(CACHE_FILE):
        print(f"ERROR: templates cache {CACHE_FILE} not found.")
        sys.exit(1)
        
    with open(CACHE_FILE, "rb") as f:
        data = pickle.load(f)
        
    # Get 40 evaluation subjects
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    all_subjects = list(range(1, 101))
    random.shuffle(all_subjects)
    eval_subjects = sorted(all_subjects[60:])
    
    # Initialize client
    print("Initializing SourceAFIS client...")
    client = SourceAFISClient()
    if not client.enabled:
        print("ERROR: SourceAFIS client failed to initialize.")
        sys.exit(1)
        
    # Run Baseline (Uncached)
    print("\nRunning matching with CACHE DISABLED...")
    client.use_cache = False
    baseline_scores = run_fingerprint_matching(client, eval_subjects, data)
    
    with open("baseline_scores.json", "w") as f:
        json.dump(baseline_scores, f, indent=4)
    print(f"Baseline run complete: {len(baseline_scores)} scores saved to baseline_scores.json.")
    
    # Run Cached
    print("\nRunning matching with CACHE ENABLED...")
    client.use_cache = True
    # Clear client cache first to ensure empty initial state
    if hasattr(client, "_template_cache"):
        client._template_cache.clear()
        
    cached_scores = run_fingerprint_matching(client, eval_subjects, data)
    
    with open("cached_scores.json", "w") as f:
        json.dump(cached_scores, f, indent=4)
    print(f"Cached run complete: {len(cached_scores)} scores saved to cached_scores.json.")
    
    # Compare Entry by Entry
    print("\nComparing scores entry by entry...")
    mismatches = 0
    total_comparisons = len(baseline_scores)
    
    for key, b_score in baseline_scores.items():
        c_score = cached_scores.get(key)
        if c_score is None:
            print(f"ERROR: Key {key} is missing in cached scores!")
            mismatches += 1
            continue
            
        if b_score != c_score:
            print(f"LOUD FAILURE: Score mismatch for key {key}!")
            print(f"  Baseline score: {b_score}")
            print(f"  Cached score:   {c_score}")
            mismatches += 1
            
    if mismatches > 0:
        print(f"\nFAILURE: {mismatches} mismatches found out of {total_comparisons} comparisons!")
        sys.exit(1)
    else:
        print(f"\nDETERMINISM VERIFIED: {total_comparisons}/{total_comparisons} scores identical.")
        print("Caching optimization does not change match results.")

if __name__ == "__main__":
    main()
