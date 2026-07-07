# Biometric Fusion Project Structure

This file provides a directory tree and a one-line summary description of each key component and script in the project.

```
d:/Biometric Fusion till iris emb - Copy/
├── Chimeric_Dataset/               # Main dataset housing the generated training (clean) and testing (noisy) images.
├── Face dataset/                   # Folder containing the original raw source face images.
├── Fingerprint dataset/            # Folder containing raw fingerprint source files.
├── iris dataset/                   # Folder containing the CASIA-Iris-Thousand original eye database.
├── FVC2002/                        # Folder containing the FVC2002 fingerprint database (Db1_a) with 8 variations per subject.
├── Used_Faces/                     # Directory containing face images selected and copied from the raw face database.
├── Used_Irises/                    # Directory containing iris images selected and copied from CASIA-Iris-Thousand.
├── Used_Fingerprints/              # Directory containing fingerprint images selected, converted, and copied from FVC2002.
├── OpenSourceIrisRecognition/      # Submodule/repository containing the ArcIris implementation for iris recognition.
├── face_onnx_embeddings/           # Output directory for the extracted 512-dimensional face feature vectors (.npy files).
├── iris_embeddings/                # Output directory for the extracted 512-dimensional polar normalized iris feature vectors (.npy).
├── fingerprint_embeddings/         # Output directory for DeepPrint fingerprint features split into gallery/ and probes/.
├── audit_results/                  # Directory containing face audit report and visualization plots.
├── all images/                     # Directory containing a combined pool of biometric images.
├── best_model.pyt                  # Pre-trained DeepPrint_TexMinu model checkpoint weights (trained on 8,000 subjects).
├── audit_face_recognition.py       # Script performing face recognition evaluation pipeline audit.
├── casia_iris_embeddings.npz       # NumPy archive storing benchmark iris embeddings.
├── download_arciris_weights.py     # Script to automate downloading weights for the ArcIris segmentation/extraction networks.
├── download_fingerprints.py        # Script to automate downloading fingerprint source files.
├── download_fvc2002.py             # Script to download and configure the FVC2002 fingerprint database archives.
├── extract_chimeric_face_embeddings.py  # Alternative script to extract face embeddings.
├── extract_chimeric_face_onnx_embeddings.py # ONNX runtime script using ArcFace w600k_r50 to align and extract 512d face embeddings.
├── extract_chimeric_fingerprint_embeddings.py # DeepPrint pipeline script to extract L2-normalized 512d fingerprint embeddings.
├── extract_chimeric_iris_embeddings.py   # ArcIris feature extraction script to extract L2-normalized iris embeddings.
├── extract_datasets.py             # Helper utility script to unzip/extract original biometric datasets.
├── extract_iris_embeddings.py      # Legacy script to extract iris feature vectors.
├── face_mappings.md                # Markdown file mapping chimeric subject face filenames to their original face dataset filenames.
├── fingerprint_mappings.md         # Markdown file mapping chimeric subject fingerprint filenames to FVC2002 source files.
├── iris_mappings.md                # Markdown file mapping chimeric subject iris filenames to CASIA-Iris-Thousand database IDs.
├── generate_mappings.py            # Script that generates the face, fingerprint, and iris markdown mapping files.
├── model_shapes.txt                # Text file describing the layer parameter shapes of the pre-trained DeepPrint model.
├── process_biometrics.py           # Quality ranking and selection script that constructs the clean chimeric dataset folders.
├── verify_chimeric_dataset.py      # Dataset verification script asserting constraints on JPEG image shapes, types, and ranges.
├── verify_fingerprint_embeddings.py # Automated verification check asserting structural and shape invariants on DeepPrint embeddings.
└── gdrive_page.html                # Saved Google Drive web view indicating model weight file provenance.
```
