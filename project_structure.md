# Biometric Fusion Project Structure

This document describes the high-level organized directory hierarchy for the **Biometric Fusion** repository.

```
d:/Biometric Fusion till iris emb - Copy/
├── config.yaml                       # Root configuration file
├── README.md                         # Main repository README
├── database_schema.sql               # Primary SQLite database schema definition
├── database_schema_pg.sql            # PostgreSQL schema variant
├── information.md                    # System architecture notes & pipeline guides
├── project_structure.md              # This directory structure reference document
│
├── src/                              # Core Source Code & Modular Components
│   ├── pipelines/                    # Multimodal, Transformer, Score-to-Feature & Iris fusion pipelines
│   ├── extractors/                   # Feature extraction logic (ResNet, SourceAFIS, ArcFace, DeepPrint)
│   ├── matchers/                     # SourceAFIS matcher & Score normalization modules
│   ├── security/                     # Encryption, PQC, TEE, Cancelable Biometrics & DB wrappers
│   ├── data_processing/              # Dataset quality selection, feature extraction & mapping utilities
│   ├── third_fusion_pipeline/        # Third fusion pipeline engine and evaluation scripts
│   ├── java_libs/                    # Java library dependencies (.jar files for SourceAFIS)
│   └── open-iris/                    # Open-Iris framework implementation
│
├── scripts/                          # Execution, Audit & Maintenance Scripts
│   ├── audits/                       # Forensic audit runners across modalities (Face, Iris, Fingerprint, BioHash)
│   ├── benchmarks/                   # PQC and encryption performance benchmarking scripts
│   ├── reporting/                    # Heatmap, PDF master report generators & visualization utilities
│   ├── verification/                 # E2E system verification, dataset checkers & single-pair demo runners
│   └── downloads/                    # Weight and raw dataset downloading scripts
│
├── tests/                            # Automated Testing Suite & Test Harnesses
│   ├── test_cancelable_transforms.py
│   ├── test_fingerprint_cache_determinism.py
│   ├── test_iris.py
│   ├── test_pqc_helper.py
│   └── test_fingerprint/             # Fingerprint unit tests directory
│
├── data/                             # Data Assets, Datasets, Embeddings & Databases
│   ├── raw/                          # Source raw datasets (Face dataset, Fingerprint dataset, CASIA-Iris, FVC2002, SOCOFing)
│   ├── chimeric/                     # Clean & noisy chimeric datasets (Used_Faces, Used_Fingerprints, Used_Irises)
│   ├── embeddings/                   # Extracted 512d biometric embeddings (.npy, .npz)
│   └── databases_and_cache/          # Active SQLite databases (.db), template caches (.pkl, .bin) & Excel logs
│
├── models/                           # Machine Learning Model Checkpoints
│   ├── DeepPrint_Tex_512/            # DeepPrint model weights directory
│   └── transformer_model.pt          # PyTorch Transformer fusion checkpoint
│
├── reports_and_docs/                 # Reports, Documentation & PDF Guides
│   ├── pdf_guides/                   # Comprehensive PDF system guides & master reports
│   ├── audit_reports/                # Audit results directories & detailed markdown audit reports
│   ├── mappings/                     # Face, Fingerprint, and Iris mapping documentation tables
│   ├── metrics_and_plots/            # Score CSVs, JSON evaluation summaries & PNG performance plots
│   └── docs/                         # General project documentation & images
│
└── archive/                          # Archive for Logs, Temporary & Unnecessary Files
    ├── logs/                         # Execution logs & JVM crash logs
    ├── temp_dbs/                     # Intermediate & benchmark temporary SQLite databases
    ├── deprecated/                   # Legacy HTML downloads & duplicate PDF guides
    └── scratch_scripts/              # Over 100+ experimental & diagnostic scratch scripts
```
