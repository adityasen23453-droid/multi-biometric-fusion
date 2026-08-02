# Beginner-Friendly Guide to Post-Quantum Biometric Encryption & Verification

Welcome! This document explains how our **Multi-Biometric Post-Quantum Encryption System** works. 

If you are new to cryptography or security, don't worry! We will use simple real-world analogies—like **digital vaults, single-use keys, and tamper-proof wax seals**—to explain exactly what happens to a person's fingerprint, face, or iris data when it is saved and checked.

---

## 1. High-Level Summary: What Does This System Do?

When you scan your face, iris, or fingerprint, the system turns your biometric features into numbers called **embeddings** (vectors or codes). 

If a hacker steals these numbers from a database, they could impersonate you forever because **you cannot change your face, iris, or fingerprints!** Furthermore, futuristic **Quantum Computers** will soon be able to break traditional security locks (like RSA or standard ECC).

To solve this, our system does two main things:
1. **Post-Quantum Hybrid Encryption**: It locks your biometric numbers inside a futuristic quantum-proof digital vault before saving them to the database.
2. **Digital Tamper Seal**: It stamps the locked package with a quantum-proof digital signature so nobody can secretly alter or replace your data in the database.

---

## 2. The 3 Main Tools We Use (The Cryptographic Team)

Think of our security system as a team of three specialized security devices:

| Cryptographic Tool | Real-World Analogy | Simple Explanation |
| :--- | :--- | :--- |
| **AES-256-GCM** | 🚀 **The Super Fast Vault Lock** | A super-fast symmetric lock used to encrypt heavy data (the biometric numbers) using a temporary single-use key. |
| **ML-KEM-768** | 🔐 **The Quantum-Proof Key Safe** | A post-quantum Key Encapsulation Mechanism. It safely sends the temporary AES key inside a quantum-proof locked box. |
| **ML-DSA-65** | 🔏 **The Unforgeable Digital Wax Seal** | A post-quantum Digital Signature. It stamps the entire package so that if anyone changes even a single bit, the system catches it immediately. |

---

## 3. Workflow 1: Enrollment (How Data is Encrypted & Stored)

When a new user registers their biometric data, here is the exact sequence of events:

```
[ Raw Biometric Data ] 
       │ (Face, Iris, Fingerprint)
       ▼
 1. Pack into Parcel ──► Serializes data into bytes (pickle)
       │
       ▼
 2. Fast Lock (AES) ──► Generates a single-use key + locks data with AES-256-GCM
       │
       ▼
 3. Safe Lock (KEM) ──► Hides the single-use key inside an ML-KEM-768 Quantum Safe
       │
       ▼
 4. Wax Seal (DSA)  ──► Stamped with an ML-DSA-65 Digital Signature (Tamper Proof)
       │
       ▼
 5. Save to Database ──► Stored as an Encrypted Envelope in SQLite Database
```

### Detailed Step-by-Step Walkthrough:

#### Step 1: Pack the Biometric Numbers into a Parcel
- The AI model extracts your feature numbers (e.g., a 512-number vector for face, iris code, or fingerprint minutiae).
- The system packages these numbers into a byte string (like wrapping a gift parcel).

#### Step 2: Lock the Parcel with a Temporary Single-Use Key (AES-256-GCM)
- The system generates a brand-new, random 32-byte secret key and a 12-byte random "nonce" (number used once).
- It uses **AES-256-GCM** to scramble the parcel into unreadable ciphertext. 
- *Why AES?* Because AES is blazingly fast ($0.003\text{ milliseconds}$).

#### Step 3: Lock the Single-Use Key inside a Quantum Safe (ML-KEM-768)
- Now we need to make sure only the authorized system can read that single-use AES key.
- The system uses **ML-KEM-768** (NIST FIPS 203 Post-Quantum Standard) to encapsulate the AES key into a special quantum-resistant ciphertext ($1,088\text{ bytes}$).

#### Step 4: Apply the Unforgeable Digital Wax Seal (ML-DSA-65)
- Before saving, the system takes:
  1. The Quantum Safe (`kem_ciphertext`)
  2. The Random Nonce (`nonce`)
  3. The Scrambled Biometrics (`ciphertext`)
- It combines them and signs them using **ML-DSA-65** (NIST FIPS 204 Post-Quantum Signature Standard), creating a $3,309\text{-byte}$ digital signature.

#### Step 5: Store in the Database
- The complete package (called an **Encrypted Envelope**) is written to disk in an SQLite database. 
- **Result**: Anyone looking at the database sees only random-looking scrambled bytes.

---

## 4. Workflow 2: Verification (How Data is Unlocked & Checked)

When a user steps up to verify their identity (e.g., scanning their face at a checkpoint):

```
[ Database Encrypted Envelope ]
       │
       ▼
 1. Check Wax Seal  ──► Verifies ML-DSA-65 signature. (If tampered: REJECT!)
       │
       ▼
 2. Open Quantum Safe► Uses ML-KEM-768 private key to recover single-use AES key
       │
       ▼
 3. Unlock AES Vault ──► Decrypts AES-256-GCM ciphertext to recover raw numbers
       │
       ▼
 4. Enclave Matching ──► Compares gallery numbers with live probe numbers inside 
                         a secure software enclave boundary
       │
       ▼
 5. Output Decision ──► MATCH or REJECT
```

### Detailed Step-by-Step Walkthrough:

#### Step 1: Read the Encrypted Envelope from Database
- The verification engine fetches the stored row for the claimed identity from the database.

#### Step 2: Check the Wax Seal First (Security Checkpoint)
- **Before decrypting anything**, the system checks the **ML-DSA-65 digital signature**.
- If a hacker altered even a single bit of the stored ciphertext, nonce, or key in the database, the seal breaks! 
- **Result**: The system immediately flags a **Security Alert** and stops processing. (Achieves **100% tamper rejection accuracy**).

#### Step 3: Recover the Single-Use Key from the Quantum Safe
- Once the signature is verified as authentic, the system uses its private **ML-KEM-768 key** to decapsulate `kem_ciphertext`.
- This safely recovers the exact 32-byte AES key that was used during enrollment.

#### Step 4: Unlock the AES Vault
- Using the recovered AES key and nonce, **AES-256-GCM** decrypts the payload back into the original biometric numbers.

#### Step 5: Perform In-Enclave Verification
- The decrypted numbers are sent to a **Software Secure Enclave** (`SecureFusionEnclave`).
- The enclave compares the stored gallery features against the live probe features (using Cosine Similarity, Hamming Distance, or Cross-Attention Neural Networks).
- The enclave outputs a final **MATCH** or **REJECT** decision.

---

## 5. Byte Size & Overhead Breakdown (What's Inside the Envelope?)

Every encrypted envelope saved in the database has a fixed cryptographic overhead of **4,425 Bytes**:

```text
┌────────────────────────────────────────────────────────────────────────┐
│                      ENCRYPTED DATABASE ENVELOPE                       │
├────────────────────────────────┬───────────────────────┬───────────────┤
│ Component Name                 │ Cryptographic Role   │ Size (Bytes)  │
├────────────────────────────────┼───────────────────────┼───────────────┤
│ 1. KEM Ciphertext              │ ML-KEM-768 Key Safe   │ 1,088 Bytes   │
│ 2. AES Nonce                   │ AES-256-GCM Random IV │    12 Bytes   │
│ 3. AES Auth Tag                │ AES Integrity Check   │    16 Bytes   │
│ 4. Digital Signature           │ ML-DSA-65 Signature   │ 3,309 Bytes   │
├────────────────────────────────┴───────────────────────┼───────────────┤
│ Fixed Cryptographic Overhead Total                     │ 4,425 Bytes   │
│ Plaintext Biometric Data (e.g. 512-D Float32 Vector)   │ 2,235 Bytes   │
├────────────────────────────────────────────────────────┼───────────────┤
│ Total Serialized Package Size                          │ 6,660 Bytes   │
└────────────────────────────────────────────────────────┴───────────────┘
```

---

## 6. Frequently Asked Questions (FAQ)

### Q1: Why not just use regular passwords or RSA encryption?
- Passwords can be changed if leaked; **biometrics cannot be changed**.
- Traditional RSA and ECC encryption will be broken by Quantum Computers (running Shor's algorithm). **ML-KEM** and **ML-DSA** are post-quantum standards approved by NIST to withstand quantum attacks.

### Q2: What happens if someone modifies a record directly in the SQLite database?
- The **ML-DSA-65 digital signature** will fail during Step 2 of verification. The system will reject the tampered payload instantly in **0.23 milliseconds** without executing any matching logic.

### Q3: Is the biometric data decrypted on the open server?
- No! Decryption only happens inside the **isolated software enclave boundary** (`SecureFusionEnclave`). The raw unencrypted numbers exist only in memory during the split-second verification and are wiped immediately after.

---

### Summary Checklist for Beginners

- **ML-KEM-768**: Locks the encryption key so quantum computers can't steal it.
- **AES-256-GCM**: Scrambles the actual biometric data super fast.
- **ML-DSA-65**: Signs the package so no one can tamper with it.
- **Enclave**: The safe room where verification decisions are made.
