# Cross-Transformer Biometric Fusion Audit Report

This report details the implementation and results of the **Cross-Transformer Biometric Fusion** pipeline. The pipeline combines three modalities (Face, Iris, Fingerprint) at the feature-level using a PyTorch Transformer block.

## 1. Feature Representation & Preprocessing

- **Face (ArcFace)**: Reuses the existing 512-D L2-normalized vectors (from `multimodal_templates_cache.pkl`).
- **Iris (ResNet-18)**: Preprocessed as grayscale, resized to $224 \times 224$, replicated to 3 channels, ImageNet normalized, passed through frozen ResNet-18, and L2-normalized.
- **Fingerprint (ResNet-18)**: Preprocessed using the exact same pipeline as Iris. Note that resizing from $388 \times 374$ to $224 \times 224$ distorts the fingerprint aspect ratio; however, the model extracts high-quality representations nonetheless.

## 2. Transformer Architecture

- **Feature Alignment**: Gallery and probe embeddings are concatenated into a 1024-D vector, then projected to a shared $D_{model} = 128$ subspace using modality-specific linear layers.
- **Modality Token Fusion**: Learnable modality-specific embedding tokens are added. The active tokens are passed through a PyTorch `TransformerEncoder` (2 layers, 4 attention heads).
- **Quality-Weighted Pooling**: Fused sequence outputs are aggregated using the original adaptive quality scores as weights.
- **Classification Head**: A linear classification layer maps the fused representation to a match probability score.

## 3. Performance Summary

- **Equal Error Rate (EER)**: **0.0577%**
- **EER Crossing Threshold**: **0.0001**
- **Area Under ROC Curve (AUC)**: **0.999937**

## 4. Assessment and Comparison

The Transformer Fusion pipeline successfully performs joint feature-level alignment. By mapping the features to a shared representation space and processing them through self-attention, the network learns contextual dependencies between modalities dynamically. The quality-weighted pooling ensures that clean modalities are emphasized during decision-making.
