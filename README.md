# Post-Quantum Secure Multi-Biometric Fusion System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Post-Quantum Cryptography](https://img.shields.io/badge/PQC-ML--KEM--768%20%7C%20ML--DSA--65-green.svg)](https://csrc.nist.gov/projects/post-quantum-cryptography)
[![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)](LICENSE)

An enterprise-grade, post-quantum secure multi-biometric verification and identification framework integrating **Face (ArcFace)**, **Iris (OpenIris / ArcIris)**, and **Fingerprint (SourceAFIS / DeepPrint)** modalities.

This repository features two distinct, complementary biometric fusion architectures:
1. **Adaptive Score-Level Fusion Engine:** Statistical logistic calibration, multi-sensor quality-weighted score aggregation, and probability floor constraints.
2. **Deep Cross-Transformer Fusion Engine:** Feature-level cross-attention Transformer neural network with modality dropout, quality-weighted sequence pooling, and dynamic sensor fault-tolerance.

Both fusion paradigms operate inside a simulated **Secure Cryptographic Enclave (TEE)** protected by **NIST-standardized Post-Quantum Cryptography (PQC)** and **Cancelable Biometric Transforms**.

---

## 📌 Table of Contents
- [✨ Key Features](#-key-features)
- [🏗️ System Architecture](#️-system-architecture)
- [🔬 Fusion Paradigms Deep-Dive](#-fusion-paradigms-deep-dive)
  - [1. Adaptive Score-Level Fusion Engine](#1-adaptive-score-level-fusion-engine)
  - [2. Deep Cross-Transformer Fusion Engine](#2-deep-cross-transformer-fusion-engine)
- [🔐 Post-Quantum Security & Template Protection](#-post-quantum-security--template-protection)
- [📊 Benchmark & Forensic Evaluation Results](#-benchmark--forensic-evaluation-results)
  - [Cross-Transformer Fusion Performance](#cross-transformer-fusion-performance)
  - [Score-Level Fusion Performance](#score-level-fusion-performance)
  - [Cryptographic Latency & Storage Benchmarks](#cryptographic-latency--storage-benchmarks)
- [📁 Repository Structure](#-repository-structure)
- [⚙️ Usage Guide](#️-usage-guide)
- [📄 License](#-license)

---

## ✨ Key Features

- **Dual Fusion Paradigms:** Supports both statistical score-level fusion and deep feature-level cross-attention Transformer fusion.
- **Deep Cross-Transformer Attention:** 2-layer, 4-head Transformer Encoder mapping 512-D modality representations to a shared 128-D latent subspace, capturing inter-modality dependencies and non-linear interactions.
- **Multi-Sensor Matcher Logistic Calibration:** Normalizes heterogeneous matcher outputs (Cosine Similarity, Masked Fractional Hamming Distance, Minutiae Score) into unified posterior match probabilities $P(\text{Match} \mid s)$.
- **Advanced Quality Assessment:**
  - *Fingerprint:* Gradient Structure Tensor orientation coherence over $16\times 16$ blocks + Laplacian sharpness + foreground coverage.
  - *Iris:* Segmentation mask coverage ratio + image sharpness + pipeline confidence.
  - *Face:* Bounding box detection confidence + Laplacian sharpness.
- **Modality Fault Tolerance:** Modality Dropout during training (Face 40%, Iris 15%, Fingerprint 15%) allows seamless verification when 1 or 2 sensors are offline or corrupted.
- **Cancelable Biometric Transforms (Template Protection):**
  - *Face BioHash:* Projection onto random orthonormal bases via QR decomposition.
  - *Iris Permutation & XOR:* Keyed code bit-permutation and masking to prevent cross-matching and linkability.
  - *Warm Projection Caching:* Achieves **950x+ latency reduction** (from ~45 ms cold-start to **0.04 ms** warm).
- **NIST Post-Quantum Cryptographic Enclave Wrapping:**
  - **ML-KEM-768 (Kyber):** Quantum-safe key encapsulation for asymmetric envelope protection.
  - **ML-DSA-65 (Dilithium):** Digital signature generation to prevent SQL row swapping, ciphertext modification, and replay attacks.
  - **AES-256-GCM:** Symmetric payload envelope encryption.

---

## 🏗️ System Architecture

```mermaid
graph TD
    %% Enrollment Flow
    subgraph Enrollment & Protection Pipeline
        RawFace[Raw Face Embedding 512D] --> FH[Face BioHash QR Projection]
        RawIris[Raw Iris Code & Mask] --> IT[Iris Permutation & XOR]
        RawFP[Raw Fingerprint Template] --> EncWrap
        
        FH -->|BioHash Template| EncWrap[Envelope Encryption]
        IT -->|Permuted Iris Template| EncWrap
        
        KEM_Pub[ML-KEM-768 Public Key] --> EncWrap
        EncWrap -->|AES-256-GCM Payload| SignPayload[ML-DSA-65 Signature]
        DSA_Priv[ML-DSA-65 Private Key] --> SignPayload
        SignPayload -->|Signed Encrypted Template| SQLite[(SQLite Database: biometrics_encrypted.db)]
    end
    
    %% Verification & Fusion Options
    subgraph Secure Cryptographic Enclave TEE
        SQLite -->|Fetch Record| VerifySig[ML-DSA-65 Signature Verification]
        DSA_Pub[ML-DSA-65 Public Key] --> VerifySig
        
        VerifySig -->|Passed| DecryptPayload[AES-256-GCM Decryption]
        KEM_Priv[ML-KEM-768 Private Key] --> DecryptPayload
        
        DecryptPayload -->|Decrypted Gallery Templates| FusionSelector{Fusion Engine Choice}
        
        %% Path A: Score-Level
        FusionSelector -->|Option A| Matchers[Heterogeneous Matchers]
        Matchers -->|Raw Scores| Calib[Logistic Calibration P Match]
        Calib -->|Match Probabilities| QualWeight[Quality-Weighted Score Fusion]
        QualWeight --> ScoreDecision[Score-Level Verification Decision]

        %% Path B: Cross-Transformer
        FusionSelector -->|Option B| ProjLayers[1024D to 128D Projection Heads]
        ProjLayers -->|Modality Tokens| Xformer[Transformer Encoder 2-Layer 4-Head]
        Xformer -->|Cross-Attended Features| QualPool[Quality-Weighted Sequence Pooling]
        QualPool --> ClassHead[Dense Classification Head]
        ClassHead --> XformerDecision[Cross-Transformer Verification Decision]
    end
```

---

## 🔬 Fusion Paradigms Deep-Dive

### 1. Adaptive Score-Level Fusion Engine
The score-level fusion engine ([multimodal_fusion_pipeline.py](file:///d:/Biometric%20Fusion%20till%20iris%20emb%20-%20Copy/multimodal_fusion_pipeline.py)) processes outputs from three independent matchers:
- **Face:** ArcFace cosine similarity $s_{\text{face}} = \mathbf{e}_1 \cdot \mathbf{e}_2 \in [-1, 1]$.
- **Iris:** OpenIris fractional Hamming distance $HD = \frac{\|(\mathbf{c}_1 \oplus \mathbf{c}_2) \cap \mathbf{m}_1 \cap \mathbf{m}_2\|}{\|\mathbf{m}_1 \cap \mathbf{m}_2\|}$, converted to similarity $s_{\text{iris}} = 1 - HD$.
- **Fingerprint:** SourceAFIS minutiae match count score $s_{\text{fp}} \ge 0$.

#### Phase 1: Logistic Score Calibration
Raw matcher outputs are non-linearly mapped into a unified posterior match probability space $P(\text{Match} \mid s) \in [0, 1]$ via fitted logistic regressions:

$$P(\text{Match} \mid s) = \frac{1}{1 + \exp(-(a \cdot s + b))}$$

#### Phase 2: Multi-Sensor Quality Metrics
Adaptive weights are calculated dynamically from real-time biometric quality scores:
- **Fingerprint Quality ($Q_{\text{fp}}$):**
  $$Q_{\text{fp}} = 0.6 \cdot \text{Coverage} + 0.2 \cdot \text{Orientation Coherence} + 0.2 \cdot \text{Sharpness}$$
  *Orientation Coherence* is computed over $16\times 16$ blocks using the Gradient Structure Tensor:
  $$J = \begin{bmatrix} \sum G_x^2 & \sum G_x G_y \\ \sum G_x G_y & \sum G_y^2 \end{bmatrix}, \quad \text{Coherence} = \frac{\sqrt{(\sum G_x^2 - \sum G_y^2)^2 + 4(\sum G_x G_y)^2}}{\sum G_x^2 + \sum G_y^2}$$
- **Iris Quality ($Q_{\text{iris}}$):**
  $$Q_{\text{iris}} = 0.5 \cdot \text{MaskCoverage} + 0.3 \cdot \text{Sharpness} + 0.2 \cdot \text{SegConfidence}$$
- **Face Quality ($Q_{\text{face}}$):**
  $$Q_{\text{face}} = 0.8 \cdot \text{DetScore} + 0.2 \cdot \text{SharpnessNorm}$$

#### Phase 3: Adaptive Weight Redistribution & Floor Constraints
Active modality weights $w_m$ are dynamically scaled proportional to quality:

$$w_m = \frac{Q_m}{\sum_{k \in \text{active}} Q_k}$$

Scores falling below the $0.15$ match probability floor are invalidated. If fewer than 2 modalities remain valid, the transaction is rejected automatically (`REJECT_COMPROMISED`). Dynamic operating thresholds for combinations (`face_iris_fp`, `face_iris`, `face_fp`, `iris_fp`) are optimized on calibration subjects to target $\text{FAR} = 0.1\%$.

#### Visualizations & Performance Metrics:
<p align="center">
  <img src="docs/images/score_level_roc_comparison.png" alt="Score-Level ROC Curve Comparison" width="48%">
  <img src="docs/images/score_level_distributions.png" alt="Score-Level Fused Score Probability Distributions" width="48%">
</p>
<p align="center">
  <em>Figure 1: (Left) ROC Curves for individual fused modality combinations in Score-Level Fusion. (Right) Overlapping Genuine vs. Impostor probability score distributions in posterior match space.</em>
</p>

<p align="center">
  <img src="docs/images/score_level_similarity_heatmap.png" alt="Score-Level Similarity Matrix Heatmap" width="70%">
</p>
<p align="center">
  <em>Figure 2: Score-Level Multimodal Similarity Matrix Heatmap across subjects.</em>
</p>

---

### 2. Deep Cross-Transformer Fusion Engine
The Cross-Transformer fusion engine ([transformer_fusion_pipeline.py](file:///d:/Biometric%20Fusion%20till%20iris%20emb%20-%20Copy/transformer_fusion_pipeline.py)) executes feature-level fusion via self-attention:

1. **Concatenation & Feature Projection:**
   Gallery embedding $\mathbf{g}_m$ and probe embedding $\mathbf{p}_m$ ($512$-D each) are concatenated into a $1024$-D vector $[\mathbf{g}_m \odot \mathbf{p}_m \,\|\, |\mathbf{g}_m - \mathbf{p}_m|]$, then projected to a shared $D_{\text{model}} = 128$ subspace via modality-specific linear layers.
2. **Modality Embedding Tokens:**
   Learnable positional tokens $\mathbf{E}_{\text{modality}} \in \mathbb{R}^{3 \times 128}$ are added to denote Face ($0$), Iris ($1$), and Fingerprint ($2$) identities.
3. **Transformer Encoder Block:**
   A 2-layer, 4-head PyTorch `TransformerEncoder` ($D_{\text{feedforward}} = 256$) extracts non-linear cross-correlations across active modality tokens.
4. **Quality-Weighted Sequence Pooling:**
   Output token vectors $\mathbf{H} \in \mathbb{R}^{K \times 128}$ are pooled using normalized quality weights $\bar{w}_m$:
   $$\mathbf{f}_{\text{fused}} = \sum_{m=1}^{K} \bar{w}_m \mathbf{H}_m$$
5. **Classification Head:**
   A linear classifier maps $\mathbf{f}_{\text{fused}}$ through a sigmoid function to output the final match score $S_{\text{transformer}} \in [0, 1]$.
6. **Modality Dropout Training:**
   During training, modalities are randomly dropped (Face: 40%, Iris: 15%, Fingerprint: 15%), ensuring the model remains accurate even when sensors are unavailable.

#### Visualizations & Performance Metrics:
<p align="center">
  <img src="docs/images/cross_transformer_roc_comparison.png" alt="Cross-Transformer Combination ROC Comparison" width="48%">
  <img src="docs/images/transformer_score_distributions.png" alt="Cross-Transformer Fused Score Distributions" width="48%">
</p>
<p align="center">
  <em>Figure 3: (Left) Comparative ROC Curves for Cross-Transformer across modality combinations (face_iris_fp, face_iris, iris_fp, face_fp). (Right) Extreme separation between genuine (blue) and impostor (red) scores under tri-stream Transformer fusion.</em>
</p>

<p align="center">
  <img src="docs/images/transformer_confusion_matrix.png" alt="Cross-Transformer 1:N Identification Confusion Matrix" width="60%">
</p>
<p align="center">
  <em>Figure 4: Diagonal 1:N Closed-Set Identification Confusion Matrix Heatmap for Tri-Stream Cross-Transformer Fusion (100.00% Rank-1 Accuracy).</em>
</p>

---

## 🔐 Post-Quantum Security & Template Protection

| Cryptographic Primitive | Implementation / Algorithm | Purpose |
|---|---|---|
| **Asymmetric Key Encapsulation** | **ML-KEM-768** (NIST FIPS 203 / Kyber) | Quantum-safe key agreement for asymmetric enclave wrapping |
| **Digital Signature** | **ML-DSA-65** (NIST FIPS 204 / Dilithium) | Authentic signature over payload to prevent SQL tampering |
| **Symmetric Encryption** | **AES-256-GCM** | Authenticated encryption for template payloads |
| **Face Template Protection** | **BioHash (QR Projection)** | Non-invertible, revocable projection onto random orthonormal bases |
| **Iris Template Protection** | **Keyed Permutation & XOR** | Mask-preserving bit-permutation preventing cross-matching |

---

## 📊 Benchmark & Forensic Evaluation Results

Evaluations conducted on **100 chimeric subjects** (60 calibration / 40 testing split):

### Cross-Transformer Fusion Performance

| Active Modality Combination | EER (%) | Area Under ROC (AUC) | Rank-1 Accuracy (1:N) | Calibrated Threshold |
|---|:---:|:---:|:---:|:---:|
| **`face_iris_fp` (Face + Iris + Fingerprint)** | **0.0128%** | **0.999952** | **100.00%** | 0.0470 |
| **`face_iris` (Face + Iris)** | **0.0256%** | **0.999941** | **100.00%** | 0.0482 |
| **`iris_fp` (Iris + Fingerprint)** | **1.0000%** | **0.999593** | **99.00%** | 0.4485 |
| **`face_fp` (Face + Fingerprint)** | **3.8141%** | **0.993247** | **97.19%** | 0.4690 |

### Score-Level Fusion Performance

| Metric | System Value |
|---|:---:|
| **Fused System Equal Error Rate (EER)** | **0.3846%** |
| **Target FAR Operating Point** | $0.1000\%$ |
| **True Acceptance Rate (TAR) at target FAR** | **99.6154%** |
| **EER Crossing Threshold** | 0.6500 |

### Cryptographic Latency & Storage Benchmarks

<p align="center">
  <img src="docs/images/pqc_key_generation_latency.png" alt="PQC Key Generation Latency" width="32%">
  <img src="docs/images/biometric_cryptographic_pipeline_latency.png" alt="Biometric & Cryptographic Pipeline Latency Breakdown" width="32%">
  <img src="docs/images/storage_expansion_ratio.png" alt="Storage Footprint Expansion Ratio" width="32%">
</p>
<p align="center">
  <em>Figure 5: (Left) Asymmetric PQC Key Pair Generation Latencies (ML-KEM-768 & ML-DSA-65). (Center) End-to-End Ingestion Pipeline Latency breakdown showing warm BioHash projection cache speedup. (Right) Cryptographic Storage Expansion Ratios per modality.</em>
</p>

- **PQC Key Generation:** ML-KEM-768 ~0.22 ms | ML-DSA-65 ~0.20 ms.
- **Cancelable BioHash Transform:** Cold-start ~45.2 ms $\to$ **Warm-cached 0.04 ms** (**950x+ speedup**).
- **Enclave Cryptography Envelope Wrap:** ~1.0 ms (KEM encapsulation + DSA signing).
- **SQLite Storage Expansion Ratio:**
  - Face Embedding: 2.2 KB raw $\to$ **6.6 KB encrypted** (2.98x).
  - Iris Code & Mask: 33.0 KB raw $\to$ **37.5 KB encrypted** (1.13x).
  - Fingerprint Template: 0.6 KB raw $\to$ **5.0 KB encrypted** (7.83x).

---

## 📁 Repository Structure

```
├── docs/images/                             # Tracked Performance Visualizations & Diagrams
├── multimodal_fusion_pipeline.py            # Adaptive Score-Level Fusion Pipeline & Calibrator
├── transformer_fusion_pipeline.py           # Deep Cross-Transformer Fusion Model & Pipeline
├── run_cross_transformer_combination_audits.py # Forensic Audit Suite & PDF Generator for Cross-Transformer
├── run_transformer_forensic_audits.py       # Single-run Transformer Forensic Audit Generator
├── verify_subject.py                        # Score-Level Fusion Subject Verification Engine
├── verify_subject_transformer.py            # Cross-Transformer Subject Verification Engine
├── verify_transformer_sqlite_e2e.py         # End-to-End SQLite PQC Enclave Verification Demo
├── enroll_transformer_templates_sqlite.py   # Transformer Template SQLite DB Ingestion
├── benchmark_pqc_performance.py             # Latency & Cryptographic Performance Profiler
├── create_encryption_visualizations.py      # Encryption & Latency Visualization Suite
├── pqc_helper.py                            # NIST ML-KEM-768 & ML-DSA-65 Cryptographic Wrapper
├── cancelable_transforms.py                 # BioHash & Keyed Permutation Transform Functions
├── database_wrapper.py                      # SQLite Biometric Database & Security Verification Interface
├── config.yaml                              # System Configuration Parameters
├── extractors/                              # SourceAFIS Java Bridge & Feature Extractors
├── matchers/                                # Matcher Implementations
└── Third fusion pipeline/                   # Experimental Pipeline Variants
```

---

## ⚙️ Usage Guide

### Prerequisites
- Python 3.10+
- PyTorch 2.0+
- OpenCV (`opencv-python`)
- ONNX Runtime (`onnxruntime`)
- ReportLab (`reportlab`)
- Java Runtime Environment (JRE 17+) for JPype / SourceAFIS

### 1. Run Adaptive Score-Level Fusion Pipeline
Extract biometric templates, fit logistic score calibration models, optimize combination thresholds, and compute EER performance:
```bash
python multimodal_fusion_pipeline.py --dataset_dir Chimeric_Dataset_Noisy
```

### 2. Train & Evaluate Cross-Transformer Fusion Engine
Train the PyTorch Cross-Transformer model with Modality Dropout and evaluate feature-level fusion performance:
```bash
python transformer_fusion_pipeline.py
```

### 3. Generate Complete Forensic Audits & PDF Reports
Run the comprehensive combination audit suite to evaluate all modality subsets (`face_iris_fp`, `face_iris`, `face_fp`, `iris_fp`) and generate audit PDF reports:
```bash
python run_cross_transformer_combination_audits.py
```

### 4. Run End-to-End PQC Enclave Verification
Verify a subject using SQLite-stored, post-quantum encrypted, signed templates inside the simulated TEE:
```bash
python verify_transformer_sqlite_e2e.py
```

---

## 📄 License
This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
