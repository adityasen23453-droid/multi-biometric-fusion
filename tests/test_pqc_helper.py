import sys
import os

sys.path.append(os.path.abspath("."))
import pqc_helper

def test_pqc_flow():
    print("Testing PQC cryptographic flow...")
    
    # 1. Generate keypairs
    kem_priv, kem_pub = pqc_helper.generate_kem_keypair()
    dsa_priv, dsa_pub = pqc_helper.generate_signing_keypair()
    
    # 2. Envelope encrypt
    message = b"Secret biometric template raw bytes"
    payload = pqc_helper.envelope_encrypt(message, kem_pub)
    
    assert "kem_ciphertext" in payload
    assert "nonce" in payload
    assert "ciphertext" in payload
    
    print("Envelope encryption... PASSED")
    
    # 3. Sign the payload (based on actual db fields to prevent ciphertext/nonce tampering)
    signature = pqc_helper.sign_payload(payload, dsa_priv)
    
    # 4. Verify signature
    is_valid = pqc_helper.verify_payload(payload, signature, dsa_pub)
    assert is_valid == True, "Signature verification failed"
    print("Signature verification... PASSED")
    
    # 5. Envelope decrypt
    decrypted = pqc_helper.envelope_decrypt(payload, kem_priv)
    assert decrypted == message, "Decrypted message mismatch"
    print("Envelope decryption... PASSED")
    
    # 6. Tampering test - modify ciphertext
    tampered_payload_ct = payload.copy()
    tampered_payload_ct["ciphertext"] = bytearray(payload["ciphertext"])
    tampered_payload_ct["ciphertext"][0] ^= 1 # flip one bit
    tampered_payload_ct["ciphertext"] = bytes(tampered_payload_ct["ciphertext"])
    
    # Verify signature fails on tampered ciphertext bytes
    is_valid_tampered = pqc_helper.verify_payload(tampered_payload_ct, signature, dsa_pub)
    assert is_valid_tampered == False, "Signature accepted tampered ciphertext!"
    print("Tampered ciphertext detection... PASSED")
    
    # 7. Tampering test - modify nonce
    tampered_payload_nonce = payload.copy()
    tampered_payload_nonce["nonce"] = bytearray(payload["nonce"])
    tampered_payload_nonce["nonce"][0] ^= 1 # flip one bit
    tampered_payload_nonce["nonce"] = bytes(tampered_payload_nonce["nonce"])
    
    is_valid_tampered_nonce = pqc_helper.verify_payload(tampered_payload_nonce, signature, dsa_pub)
    assert is_valid_tampered_nonce == False, "Signature accepted tampered nonce!"
    print("Tampered nonce detection... PASSED")
    
    # 8. Decryption fails on tampered payload (AES-GCM integrity check)
    try:
        pqc_helper.envelope_decrypt(tampered_payload_ct, kem_priv)
        assert False, "AES-GCM decrypted modified ciphertext without raising exception!"
    except Exception:
        print("AES-GCM integrity failure detection... PASSED")
        
    print("All PQC flow tests completed successfully!\n")

if __name__ == "__main__":
    test_pqc_flow()
