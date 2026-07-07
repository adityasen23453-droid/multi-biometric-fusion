import sqlite3
import os

class BiometricDatabase:
    def __init__(self, db_path="biometrics_encrypted.db"):
        self.db_path = db_path
        self.conn = None
        self.connect()
        self.initialize_tables()

    def connect(self):
        """Connects to the SQLite database."""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row

    def initialize_tables(self):
        """Initializes tables for the user biometrics database."""
        cursor = self.conn.cursor()
        
        # Enable foreign keys
        cursor.execute("PRAGMA foreign_keys = ON;")
        
        # Create users table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """)
        
        # Create biometric_templates table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS biometric_templates (
            template_id TEXT PRIMARY KEY,
            user_id TEXT REFERENCES users(user_id) ON DELETE CASCADE,
            modality TEXT CHECK (modality IN ('face', 'iris', 'fingerprint')),
            kem_ciphertext BLOB NOT NULL,
            nonce BLOB NOT NULL,
            ciphertext BLOB NOT NULL,
            signature BLOB NOT NULL,
            quality_score REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """)
        self.conn.commit()

    def enroll_user(self, user_id: str) -> bool:
        """Enrolls a new user in the users table."""
        cursor = self.conn.cursor()
        try:
            cursor.execute("INSERT OR IGNORE INTO users (user_id) VALUES (?);", (user_id,))
            self.conn.commit()
            return True
        except Exception as e:
            print(f"Database Error: Failed to enroll user: {e}")
            return False

    def store_template(self, template_id: str, user_id: str, modality: str, 
                       kem_ciphertext: bytes, nonce: bytes, ciphertext: bytes, 
                       signature: bytes, quality_score: float) -> bool:
        """Stores an encrypted template in the biometric_templates table."""
        cursor = self.conn.cursor()
        try:
            cursor.execute("""
            INSERT OR REPLACE INTO biometric_templates 
            (template_id, user_id, modality, kem_ciphertext, nonce, ciphertext, signature, quality_score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """, (template_id, user_id, modality, kem_ciphertext, nonce, ciphertext, signature, quality_score))
            self.conn.commit()
            return True
        except Exception as e:
            print(f"Database Error: Failed to store template: {e}")
            return False

    def get_templates(self, user_id: str) -> list:
        """Retrieves all encrypted templates for a user."""
        cursor = self.conn.cursor()
        cursor.execute("""
        SELECT modality, kem_ciphertext, nonce, ciphertext, signature, quality_score
        FROM biometric_templates
        WHERE user_id = ?;
        """, (user_id,))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]

    def clear_database(self):
        """Clears all records in the database."""
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM biometric_templates;")
        cursor.execute("DELETE FROM users;")
        self.conn.commit()

    def close(self):
        """Closes the connection."""
        if self.conn:
            self.conn.close()
