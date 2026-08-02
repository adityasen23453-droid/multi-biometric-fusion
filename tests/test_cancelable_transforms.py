import sys
import os
import numpy as np

sys.path.append(os.path.abspath("."))
import cancelable_transforms
from open_iris_pipeline import OpenIrisPipelineManager

def test_face_biohash():
    print("Testing Face BioHashing...")
    
    # Generate mock 512-D face embedding
    rng = np.random.default_rng(42)
    embedding_a = rng.normal(0.0, 1.0, 512)
    embedding_a = embedding_a / np.linalg.norm(embedding_a)
    
    # Create a slightly modified face embedding (genuine match)
    embedding_a_noisy = embedding_a + rng.normal(0.0, 0.1, 512)
    embedding_a_noisy = embedding_a_noisy / np.linalg.norm(embedding_a_noisy)
    
    # Create a completely different face embedding (impostor match)
    embedding_b = rng.normal(0.0, 1.0, 512)
    embedding_b = embedding_b / np.linalg.norm(embedding_b)
    
    # BioHash with SAME token
    token_1 = "student_101_secret_token"
    bio_a1 = cancelable_transforms.biohash_face(embedding_a, token_1)
    bio_a1_noisy = cancelable_transforms.biohash_face(embedding_a_noisy, token_1)
    bio_b1 = cancelable_transforms.biohash_face(embedding_b, token_1)
    
    # Match using cosine similarity (dot product of normalized vectors)
    sim_genuine = float(np.dot(bio_a1, bio_a1_noisy))
    sim_impostor = float(np.dot(bio_a1, bio_b1))
    
    print(f"  Genuine similarity (same token):  {sim_genuine:.4f}")
    print(f"  Impostor similarity (same token): {sim_impostor:.4f}")
    assert sim_genuine > sim_impostor, "BioHashing matching failed: Genuine similarity is not higher than Impostor"
    
    # BioHash with DIFFERENT token (rekeying/revocation/tamper check)
    token_2 = "student_101_revoked_token"
    bio_a2 = cancelable_transforms.biohash_face(embedding_a, token_2)
    
    sim_revoked = float(np.dot(bio_a1, bio_a2))
    print(f"  Revoked/Rekeyed similarity:       {sim_revoked:.4f}")
    assert abs(sim_revoked) < 0.25, "BioHashing unlinkability failed: different tokens correlate!"
    print("Face BioHashing cancelability... PASSED")

def test_iris_keyed_transform():
    print("Testing Iris Keyed Transform...")
    
    # Generate mock IrisCode and mask lists
    # Each list item is (16, 256, 2) boolean array
    rng = np.random.default_rng(42)
    
    code_a = [rng.choice([True, False], size=(16, 256, 2)) for _ in range(1)]
    mask_a = [rng.choice([True, False], size=(16, 256, 2), p=[0.9, 0.1]) for _ in range(1)] # 90% valid
    
    # Introduce small noise to create genuine probe
    code_a_noisy = [c.copy() for c in code_a]
    noise_mask = rng.choice([True, False], size=(16, 256, 2), p=[0.05, 0.95]) # 5% flips
    code_a_noisy[0] = code_a_noisy[0] ^ noise_mask
    
    # Generate a completely different code (impostor)
    code_b = [rng.choice([True, False], size=(16, 256, 2)) for _ in range(1)]
    mask_b = [rng.choice([True, False], size=(16, 256, 2), p=[0.9, 0.1]) for _ in range(1)]
    
    # Compute original distances (baseline)
    dist_gen_orig = OpenIrisPipelineManager.compute_masked_distance(code_a, mask_a, code_a_noisy, mask_a)
    dist_imp_orig = OpenIrisPipelineManager.compute_masked_distance(code_a, mask_a, code_b, mask_b)
    
    print(f"  Original Genuine Distance:  {dist_gen_orig:.4f}")
    print(f"  Original Impostor Distance: {dist_imp_orig:.4f}")
    
    token_1 = "iris_token_user_1"
    
    # Transform with SAME token
    t_code_a, t_mask_a = cancelable_transforms.transform_iris(code_a, mask_a, token_1)
    t_code_a_noisy, t_mask_a_noisy = cancelable_transforms.transform_iris(code_a_noisy, mask_a, token_1)
    t_code_b, t_mask_b = cancelable_transforms.transform_iris(code_b, mask_b, token_1)
    
    # Compute transformed distances (should match original distance EXACTLY)
    dist_gen_trans = OpenIrisPipelineManager.compute_masked_distance(t_code_a, t_mask_a, t_code_a_noisy, t_mask_a_noisy)
    dist_imp_trans = OpenIrisPipelineManager.compute_masked_distance(t_code_a, t_mask_a, t_code_b, t_mask_b)
    
    print(f"  Transformed Genuine Distance (same token):  {dist_gen_trans:.4f}")
    print(f"  Transformed Impostor Distance (same token): {dist_imp_trans:.4f}")
    
    assert np.isclose(dist_gen_orig, dist_gen_trans), "XOR/Permutation transformation did not preserve genuine matching distance!"
    assert np.isclose(dist_imp_orig, dist_imp_trans), "XOR/Permutation transformation did not preserve impostor matching distance!"
    print("Iris distance-preservation property... PASSED")
    
    # Transform with DIFFERENT token (cross-matching rejection)
    token_2 = "iris_token_user_2"
    t_code_a_other_token, t_mask_a_other_token = cancelable_transforms.transform_iris(code_a_noisy, mask_a, token_2)
    
    # Since tokens differ, distance should degrade to impostor distance (~0.5)
    dist_cross_token = OpenIrisPipelineManager.compute_masked_distance(t_code_a, t_mask_a, t_code_a_other_token, t_mask_a_other_token)
    print(f"  Cross-token Distance (same subject, diff token): {dist_cross_token:.4f}")
    assert dist_cross_token > 0.4, "Cross-token distance did not degrade to random/impostor distribution!"
    print("Iris cancelability/unlinkability... PASSED")
    
    print("All Iris transform tests completed successfully!\n")

def test_projection_cache_security_and_correctness():
    print("Testing Face BioHash Projection Matrix Cache security and correctness...")
    
    # Clear cache before starting
    cancelable_transforms.clear_projection_cache()
    assert len(cancelable_transforms._PROJECTION_CACHE) == 0, "Failed to clear cache initial state"
    
    # Run BioHash once to populate cache
    rng = np.random.default_rng(42)
    emb = rng.normal(0.0, 1.0, 512)
    token_1 = "token_user_1"
    token_2 = "token_user_2"
    
    # Generate hashes
    import hashlib
    hash_1 = hashlib.sha256(token_1.encode("utf-8")).hexdigest()
    hash_2 = hashlib.sha256(token_2.encode("utf-8")).hexdigest()
    
    _ = cancelable_transforms.biohash_face(emb, token_1)
    
    # Verify that cache is populated and key is secure hashed
    assert hash_1 in cancelable_transforms._PROJECTION_CACHE, "Cache key is not the hashed token"
    assert token_1 not in cancelable_transforms._PROJECTION_CACHE, "Plaintext token leaked into cache keys!"
    
    # Save reference to cached Q1
    Q1 = cancelable_transforms._PROJECTION_CACHE[hash_1]
    
    # Run BioHash with second token to populate cache again
    _ = cancelable_transforms.biohash_face(emb, token_2)
    assert hash_2 in cancelable_transforms._PROJECTION_CACHE, "Second cache key is not the hashed token"
    Q2 = cancelable_transforms._PROJECTION_CACHE[hash_2]
    
    # Verify no collision: different tokens yield different orthonormal matrices Q
    assert not np.array_equal(Q1, Q2), "Collision detected: different tokens produced identical projection matrices!"
    
    # Verify that eviction / clear works
    cancelable_transforms.clear_projection_cache()
    assert len(cancelable_transforms._PROJECTION_CACHE) == 0, "Failed to evict projection cache entries!"
    print("Face BioHash cache security and eviction tests... PASSED\n")

if __name__ == "__main__":
    test_face_biohash()
    test_iris_keyed_transform()
    test_projection_cache_security_and_correctness()
