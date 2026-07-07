import os
from cryptography.hazmat.primitives.asymmetric import mlkem, mldsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

def generate_kem_keypair():
    """
    Generates an ML-KEM-768 private and public key pair.
    """
    priv = mlkem.MLKEM768PrivateKey.generate()
    return priv, priv.public_key()

def envelope_encrypt(plaintext: bytes, kem_public_key) -> dict:
    """
    Symmetrically encrypts plaintext using AES-256-GCM with a single-use key
    wrapped using ML-KEM-768.
    
    Returns:
        dict: containing 'kem_ciphertext', 'nonce', and 'ciphertext'.
    """
    # encapsulate returns: (shared_secret, ciphertext)
    shared_secret, kem_ciphertext = kem_public_key.encapsulate()
    
    # AES-256-GCM needs a 32-byte key. The shared secret of ML-KEM-768 is 32 bytes.
    aes_key = shared_secret[:32]
    aesgcm = AESGCM(aes_key)
    
    nonce = os.urandom(12)
    ciphertext = aesgcm.encrypt(nonce, plaintext, None)
    
    return {
        "kem_ciphertext": kem_ciphertext,
        "nonce": nonce,
        "ciphertext": ciphertext
    }

def envelope_decrypt(payload: dict, kem_private_key) -> bytes:
    """
    Decrypts the envelope-encrypted payload using the ML-KEM-768 private key.
    """
    kem_ciphertext = payload["kem_ciphertext"]
    nonce = payload["nonce"]
    ciphertext = payload["ciphertext"]
    
    # decapsulate recovers the original 32-byte shared secret
    shared_secret = kem_private_key.decapsulate(kem_ciphertext)
    aes_key = shared_secret[:32]
    
    aesgcm = AESGCM(aes_key)
    return aesgcm.decrypt(nonce, ciphertext, None)

def generate_signing_keypair():
    """
    Generates an ML-DSA-65 private and public signing key pair.
    """
    priv = mldsa.MLDSA65PrivateKey.generate()
    return priv, priv.public_key()

def get_payload_bytes(payload: dict) -> bytes:
    """
    Concatenates the encrypted payload components to form the message bytes.
    This ensures that signature validation protects against cipher text and nonce tampering.
    """
    return payload["kem_ciphertext"] + payload["nonce"] + payload["ciphertext"]

def sign_payload(payload: dict, signing_private_key) -> bytes:
    """
    Signs the concatenated bytes of the encrypted payload database row components
    using ML-DSA-65.
    """
    message_bytes = get_payload_bytes(payload)
    return signing_private_key.sign(message_bytes)

def verify_payload(payload: dict, signature: bytes, signing_public_key) -> bool:
    """
    Verifies the ML-DSA-65 signature against the concatenated payload bytes.
    Returns True if valid, False otherwise.
    """
    message_bytes = get_payload_bytes(payload)
    try:
        signing_public_key.verify(signature, message_bytes)
        return True
    except Exception:
        return False
