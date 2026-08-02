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
- [📁 Comprehensive Repository & Directory Architecture](#-comprehensive-repository--directory-architecture)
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
The score-level fusion engine ([src/pipelines/multimodal_fusion_pipeline.py](file:///d:/Biometric%20Fusion%20till%20iris%20emb%20-%20Copy/src/pipelines/multimodal_fusion_pipeline.py)) processes outputs from three independent matchers:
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
  <img src="reports_and_docs/metrics_and_plots/roc_curve.png" alt="Score-Level ROC Curve Comparison" width="48%">
  <img src="reports_and_docs/metrics_and_plots/cmc_curve.png" alt="Score-Level CMC Curve" width="48%">
</p>
<p align="center">
  <em>Figure 1: (Left) ROC Curves for individual fused modality combinations in Score-Level Fusion. (Right) CMC Curve across subjects.</em>
</p>

---

### 2. Deep Cross-Transformer Fusion Engine
The Cross-Transformer fusion engine ([src/pipelines/transformer_fusion_pipeline.py](file:///d:/Biometric%20Fusion%20till%20iris%20emb%20-%20Copy/src/pipelines/transformer_fusion_pipeline.py)) executes feature-level fusion via self-attention:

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

---

## 📁 Comprehensive Repository & Directory Architecture

The repository is organized into a modular, clean, and professional directory hierarchy:

```
d:/Biometric Fusion till iris emb - Copy/
├── config.yaml                       # Root configuration file for parameters & paths
├── README.md                         # Main repository documentation & guide
├── database_schema.sql               # Primary SQLite database schema definition
├── database_schema_pg.sql            # PostgreSQL schema variant
├── information.md                    # System architecture notes & technical references
├── project_structure.md              # Detailed project directory tree reference
│
├── src/                              # Modular Core Source Code
│   ├── pipelines/                    # Multimodal, Transformer, Score-to-Feature & Iris fusion pipelines
│   │   ├── multimodal_fusion_pipeline.py    # Adaptive Score-Level Fusion Engine & Calibrator
│   │   ├── transformer_fusion_pipeline.py   # Deep Cross-Transformer Feature Fusion Engine
│   │   ├── score2feature_fusion_pipeline.py # Hybrid score-to-feature level fusion engine
│   │   └── open_iris_pipeline.py            # Open-Iris pipeline interface wrapper
│   ├── extractors/                   # Modality-specific feature extraction engines
│   │   ├── resnet_extractor.py              # ResNet deep feature extractor
│   │   └── sourceafis_client.py             # Python-Java bridge client for SourceAFIS minutiae
│   ├── matchers/                     # Matcher engines & score normalizers
│   │   ├── score_normalizer.py              # Score normalizers (MinMax, Z-score, Tanh)
│   │   └── sourceafis_matcher.py            # Minutiae match score calculator
│   ├── security/                     # Encryption, PQC, TEE Enclave & Cancelable Biometrics
│   │   ├── cancelable_transforms.py         # Face BioHash (QR projection) & Iris permutation
│   │   ├── pqc_helper.py                    # NIST ML-KEM-768 & ML-DSA-65 wrapper
│   │   ├── database_wrapper.py              # Secure SQLite DB wrapper with signature checks
│   │   └── enroll_transformer_templates_sqlite.py # SQLite DB template enrollment & encryption
│   ├── data_processing/              # Feature extraction, quality ranking & dataset building
│   │   ├── extract_chimeric_face_onnx_embeddings.py # ONNX ArcFace feature extractor
│   │   ├── extract_chimeric_fingerprint_embeddings.py # DeepPrint fingerprint feature extractor
│   │   ├── extract_chimeric_iris_embeddings.py # ArcIris polar normalized iris extractor
│   │   ├── extract_transformer_embeddings.py   # Multi-modality embedding extractor
│   │   ├── process_biometrics.py               # Quality ranking & chimeric dataset builder
│   │   ├── generate_mappings.py                # Cross-dataset mapping generator
│   │   └── fix_data_leakage.py                 # Split verification to prevent data leakage
│   ├── third_fusion_pipeline/        # Third fusion engine sub-package (eval, fusion, metrics)
│   ├── java_libs/                    # Java .jar dependencies for SourceAFIS minutiae bridge
│   └── open-iris/                    # Open-Iris framework implementation
│
├── scripts/                          # Execution, Audit, Benchmark & Reporting Scripts
│   ├── audits/                       # Forensic evaluation audit runners across modalities
│   │   ├── run_comprehensive_audit.py          # Master audit runner across all models
│   │   ├── run_cross_transformer_combination_audits.py # Cross-Transformer audit suite
│   │   ├── run_transformer_forensic_audits.py  # Single-run Transformer audit suite
│   │   ├── run_arcface_forensic_audit.py       # Face modality forensic audit
│   │   ├── run_arciris_forensic_audit.py       # Iris modality forensic audit
│   │   ├── run_deepprint_forensic_audit.py     # Fingerprint modality forensic audit
│   │   ├── audit_face_recognition.py           # Face recognition evaluation pipeline audit
│   │   └── audit_iris_recognition.py           # Iris recognition evaluation pipeline audit
│   ├── benchmarks/                   # System performance & PQC cryptographic profilers
│   │   ├── benchmark_pqc_performance.py        # Latency & throughput profiler for PQC
│   │   ├── benchmark_encryption_evaluation.py   # Template encryption latency profiler
│   │   └── benchmark_stages.py                 # Pipeline stage execution timer
│   ├── reporting/                    # Heatmap, plot engines & master PDF report generators
│   │   ├── generate_30page_master_pdf.py       # 30-page master PDF audit report generator
│   │   ├── generate_authentic_master_pdf.py    # Authentic master PDF generator
│   │   ├── generate_biometric_excel.py         # Multi-tab evaluation Excel builder
│   │   ├── generate_face_heatmap.py            # Face score similarity heatmap generator
│   │   ├── generate_fingerprint_heatmap.py     # Fingerprint score similarity heatmap generator
│   │   ├── generate_iris_heatmap.py            # Iris score similarity heatmap generator
│   │   └── create_encryption_visualizations.py # Cryptographic latency bar chart plotter
│   ├── verification/                 # System verification & single-pair demo runners
│   │   ├── verify_subject.py                   # Score-Level subject verification tool
│   │   ├── verify_subject_transformer.py       # Cross-Transformer subject verification tool
│   │   ├── verify_transformer_sqlite_e2e.py    # End-to-End SQLite TEE verification test
│   │   └── run_arciris_single_pair_demo.py     # Single-pair demo runner
│   └── downloads/                    # Weight and raw dataset download automation
│       ├── download_arciris_weights.py         # ArcIris segmentation weights downloader
│       ├── download_dependencies.py            # System dependencies downloader
│       └── download_fvc2002.py                 # FVC2002 database archive downloader
│
├── tests/                            # Automated Testing Suite
│   ├── test_cancelable_transforms.py # BioHash & Iris permutation tests
│   ├── test_fingerprint_cache_determinism.py # Template cache determinism test
│   ├── test_iris.py                  # Iris feature extraction test
│   ├── test_pqc_helper.py             # ML-KEM-768 & ML-DSA-65 unit tests
│   └── test_fingerprint/             # Fingerprint unit test package
│
├── data/                             # Data Assets, Datasets, Embeddings & Database Caches
│   ├── raw/                          # Raw source biometric datasets (Face, Fingerprint, Iris, FVC2002, SOCOFing)
│   ├── chimeric/                     # Clean & noisy chimeric datasets (Used_Faces, Used_Fingerprints, Used_Irises)
│   ├── embeddings/                   # Extracted 512-D embeddings (.npy files & casia_iris_embeddings.npz)
│   └── databases_and_cache/          # Enclave SQLite DBs (.db), template caches (.pkl, .bin) & Excel logs
│
├── models/                           # Neural Network Checkpoints & Weights
│   ├── DeepPrint_Tex_512/            # DeepPrint model weights directory
│   └── transformer_model.pt          # PyTorch Cross-Transformer fusion model checkpoint
│
├── reports_and_docs/                 # Comprehensive Reports, Documentation & PDF Guides
│   ├── pdf_guides/                   # Comprehensive PDF technical guides & master reports
│   ├── audit_reports/                # Modality audit subfolders & detailed markdown audit reports
│   ├── mappings/                     # Face, Fingerprint, and Iris mapping documentation files
│   ├── metrics_and_plots/            # Score CSVs, JSON evaluation summaries & PNG performance figures
│   └── docs/                         # System architecture documentation images & diagrams
│
└── archive/                          # Archive Folder for Temporary & Unnecessary Files
    ├── logs/                         # Execution logs & JVM crash logs (hs_err_pid*.log, *.log)
    ├── temp_dbs/                     # Intermediate & benchmark temporary SQLite databases
    ├── deprecated/                   # Downloaded HTML pages (gdrive_page.html) & duplicate PDFs
    └── scratch_scripts/              # Historical diagnostic and experimental scratch scripts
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
python src/pipelines/multimodal_fusion_pipeline.py --dataset_dir data/chimeric/Chimeric_Dataset_Noisy
```

### 2. Train & Evaluate Cross-Transformer Fusion Engine
Train the PyTorch Cross-Transformer model with Modality Dropout and evaluate feature-level fusion performance:
```bash
python src/pipelines/transformer_fusion_pipeline.py
```

### 3. Generate Complete Forensic Audits & PDF Reports
Run the comprehensive combination audit suite to evaluate all modality subsets (`face_iris_fp`, `face_iris`, `face_fp`, `iris_fp`) and generate audit PDF reports:
```bash
python scripts/audits/run_cross_transformer_combination_audits.py
```

### 4. Run End-to-End PQC Enclave Verification
Verify a subject using SQLite-stored, post-quantum encrypted, signed templates inside the simulated TEE:
```bash
python scripts/verification/verify_transformer_sqlite_e2e.py
```

---

## 📄 License
This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
