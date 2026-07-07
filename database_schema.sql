-- Database Schema for Multi-Biometric Fusion Encryption Prototype
-- Target DBMS: PostgreSQL

CREATE TABLE IF NOT EXISTS users (
    user_id VARCHAR(36) PRIMARY KEY, -- Using VARCHAR(36) to hold UUID strings portably
    enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS biometric_templates (
    template_id VARCHAR(36) PRIMARY KEY,
    user_id VARCHAR(36) REFERENCES users(user_id) ON DELETE CASCADE,
    modality VARCHAR(20) CHECK (modality IN ('face', 'iris', 'fingerprint')),
    kem_ciphertext BYTEA NOT NULL, -- Encapsulated AES key from ML-KEM-768
    nonce BYTEA NOT NULL,          -- AES-256-GCM IV (12 bytes)
    ciphertext BYTEA NOT NULL,     -- AES-256-GCM ciphertext containing transformed template
    signature BYTEA NOT NULL,      -- ML-DSA-65 signature for integrity verification
    quality_score FLOAT NOT NULL,  -- Pre-calculated modality quality score
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
