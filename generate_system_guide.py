#!/usr/bin/env python3
"""
Generates the Secure Multi-Biometric Fusion Architecture Guide PDF.
This documents the entire system end-to-end for research interns and advisors,
covering cancelable transforms, post-quantum envelope encryption, TEE isolation,
database schema, and quality-weighted score fusion.
"""

import os
import sys
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    """Two-pass ReportLab canvas to render running headers/footers with 'Page X of Y'."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#1A365D"))
        
        # Draw top header on pages > 1
        if self._pageNumber > 1:
            self.drawString(54, 750, "SECURE MULTI-BIOMETRIC FUSION SYSTEM SPECIFICATION")
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#718096"))
            self.drawRightString(558, 750, "Technical Reference Manual")
            self.setStrokeColor(colors.HexColor("#E2E8F0"))
            self.setLineWidth(0.5)
            self.line(54, 742, 558, 742)
            
        # Draw bottom footer on all pages
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))
        self.drawString(54, 40, "CONFIDENTIAL - INTERNAL RESEARCH DOCUMENT")
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 40, page_text)
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(54, 52, 558, 52)
        
        self.restoreState()

def create_guide_pdf(output_path="secure_multibiometric_system_guide.pdf"):
    # Target letter size with 0.75-inch (54 pt) margins
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )
    
    styles = getSampleStyleSheet()
    
    # Custom styles matching rich modern aesthetics
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=colors.HexColor("#1A365D"),
        spaceAfter=8
    )
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=20
    )
    h1_style = ParagraphStyle(
        'HeadingLevel1',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#2B6CB0"),
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True
    )
    h2_style = ParagraphStyle(
        'HeadingLevel2',
        parent=styles['Heading3'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#2C5282"),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )
    body_style = ParagraphStyle(
        'BodyLightText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13.5,
        textColor=colors.HexColor("#2D3748"),
        spaceAfter=6
    )
    code_style = ParagraphStyle(
        'CodeStyleText',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#1A202C"),
        backColor=colors.HexColor("#EDF2F7"),
        borderColor=colors.HexColor("#CBD5E0"),
        borderWidth=0.5,
        borderPadding=6,
        spaceAfter=8
    )
    table_hdr = ParagraphStyle(
        'TableHdrText',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.white
    )
    table_cell = ParagraphStyle(
        'TableCellText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#2D3748")
    )
    
    story = []
    
    # ----------------------------------------------------
    # COVER / HEADER SECTION
    # ----------------------------------------------------
    story.append(Paragraph("Secure Multi-Biometric Fusion Architecture", title_style))
    story.append(Paragraph("<b>End-to-End Technical System Overview & Data Flow Guide</b>", subtitle_style))
    story.append(Spacer(1, 10))
    
    # Metadata block
    meta_data = [
        [Paragraph("<b>Target Audience:</b>", table_cell), Paragraph("Research Intern / Advisor Review", table_cell)],
        [Paragraph("<b>Subject Scope:</b>", table_cell), Paragraph("Face, Iris, and Fingerprint Tri-Modal Cryptographic Protection", table_cell)],
        [Paragraph("<b>Primary Modules:</b>", table_cell), Paragraph("Cancelable transforms, ML-KEM-768 / AES-256-GCM, ML-DSA-65, TEE Enclave", table_cell)],
        [Paragraph("<b>Implementation Reference:</b>", table_cell), Paragraph("Python 3.x / OpenIris (C++) / SourceAFIS (Java via JPype) / SQLite", table_cell)]
    ]
    t_meta = Table(meta_data, colWidths=[120, 384])
    t_meta.setStyle(TableStyle([
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
        ('BACKGROUND', (0,0), (0,-1), colors.HexColor("#F7FAFC")),
        ('PADDING', (0,0), (-1,-1), 4),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(t_meta)
    story.append(Spacer(1, 15))
    
    # ----------------------------------------------------
    # SECTION 1: ARCHITECTURAL OVERVIEW
    # ----------------------------------------------------
    story.append(Paragraph("1. System Architecture & Secure Boundaries", h1_style))
    story.append(Paragraph(
        "This specification documents a highly secure multi-biometric fusion verification system. "
        "The architecture is designed to defend against key biometric threats: database leakages, "
        "template theft/correlation across different platforms (cross-linkability), post-quantum intercept "
        "of network transmissions, and credential bypass attacks (e.g., spoofing a single modality).",
        body_style
    ))
    story.append(Paragraph(
        "The system enforces a strict <b>Trusted Execution Environment (TEE)</b> model. Raw features, "
        "private decryption keys, and matching algorithms operate strictly inside an isolated secure enclave scope "
        "(modeled by the <code>SecureFusionEnclave</code>). Only fully encrypted, signed ciphertexts are persisted "
        "on disk, and raw templates are decrypted dynamically in volatile, isolated memory during matching sessions.",
        body_style
    ))
    
    # ----------------------------------------------------
    # SECTION 2: END-TO-END DATA LIFECYCLE (ENROLLMENT FLOW)
    # ----------------------------------------------------
    story.append(Paragraph("2. Enrollment Data Lifecycle (Step-by-Step)", h1_style))
    story.append(Paragraph(
        "During user enrollment, the system ingests raw biological signatures, extracts invariant templates, "
        "applies mathematical cancelable transformations, envelopes them using post-quantum cryptography, "
        "and commits the cipher components to the database. The exact step-by-step flow is detailed below:",
        body_style
    ))
    
    step_data = [
        [
            Paragraph("<b>Step</b>", table_hdr),
            Paragraph("<b>Component & Action</b>", table_hdr),
            Paragraph("<b>Technical Description</b>", table_hdr)
        ],
        [
            Paragraph("Step 2.1", table_cell),
            Paragraph("<b>Modality Ingestion & Feature Extraction</b>", table_cell),
            Paragraph("<b>Face:</b> Ingests frontal faces. SCRFD detects the face and 5 landmarks, aligns the crop via affine transforms to 112x112, normalizes pixels to [-1.0, 1.0], and passes it to ArcFace to extract a 512-D embedding.<br/>"
                      "<b>Iris:</b> Ingests iris images. Segmenter extracts pupil/iris boundaries. Rubber-sheet normalizes the region to 16x256x2. Daugman filter extracts the binary iris code and noise mask.<br/>"
                      "<b>Fingerprint:</b> Ingests thumb scans. Normalizes DPI to 500 and uses SourceAFIS minutiae extractor to generate minutiae coordinates.", table_cell)
        ],
        [
            Paragraph("Step 2.2", table_cell),
            Paragraph("<b>Cancelable Biometric Transformation</b>", table_cell),
            Paragraph("To prevent template cross-matching if databases leak, templates are mathematically morphed using a user token:<br/>"
                      "• <b>Face:</b> Generates a user-specific pseudorandom orthonormal projection matrix Q. Biohashes the embedding by calculating <i>flat_emb @ Q</i>, and binarizes it to bipolar values (+1.0 / -1.0) normalized to unit length.<br/>"
                      "• <b>Iris:</b> Generates user-specific column-invariant XOR mask and row/channel permutation mappings. This scrambles the binary arrays while keeping column shifts matching-compatible.<br/>"
                      "• <b>Fingerprint:</b> Kept in raw minutiae format but fully enveloped (Layer 3).", table_cell)
        ],
        [
            Paragraph("Step 2.3", table_cell),
            Paragraph("<b>PQC Envelope Encryption</b>", table_cell),
            Paragraph("Each transformed template is serialized and encrypted:<br/>"
                      "1. An <b>ML-KEM-768</b> public key encapsulates a 32-byte shared secret key.<br/>"
                      "2. The shared secret is used in <b>AES-256-GCM</b> to encrypt the template data (providing confidentiality & integrity).<br/>"
                      "3. The AES nonce and cipher block are packaged alongside the encapsulated KEM ciphertext.", table_cell)
        ],
        [
            Paragraph("Step 2.4", table_cell),
            Paragraph("<b>ML-DSA Digital Signature</b>", table_cell),
            Paragraph("To prevent database records from being tampered with or swapped, the private key of an <b>ML-DSA-65</b> keypair signs the concatenated envelope payload (<code>kem_ciphertext + nonce + ciphertext</code>).", table_cell)
        ],
        [
            Paragraph("Step 2.5", table_cell),
            Paragraph("<b>SQLite Database Enrollment</b>", table_cell),
            Paragraph("Registers the user in the <code>users</code> table, and inserts the encrypted records into the <code>biometric_templates</code> table with columns for the KEM block, nonce, GCM cipher, signature, and quality score.", table_cell)
        ]
    ]
    t_step = Table(step_data, colWidths=[54, 130, 320])
    t_step.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1A365D")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('PADDING', (0,0), (-1,-1), 5),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F7FAFC")]),
    ]))
    story.append(t_step)
    
    story.append(PageBreak())
    
    # ----------------------------------------------------
    # SECTION 3: CANCELABLE BIOMETRIC TRANSFORM LAYER
    # ----------------------------------------------------
    story.append(Paragraph("3. Cancelable Biometric Transform Layer", h1_style))
    story.append(Paragraph(
        "Cancelable biometrics (also known as template protection) map biometric templates into new "
        "representations using a user-specific secret key or token. The transformations are designed to satisfy "
        "three primary security criteria: "
        "<b>(1) Non-invertibility:</b> Reconstructing the original biometric from the transformed state is computationally impossible. "
        "<b>(2) Revocability/Cancelability:</b> If a template is compromised, the user-specific token is revoked and a new template "
        "is generated, immediately rendering the stolen template useless. "
        "<b>(3) Unlinkability:</b> Generating templates for the same user on different systems using different tokens yields "
        "orthogonal arrays, preventing cross-system tracking.",
        body_style
    ))
    
    story.append(Paragraph("Face BioHashing Formula", h2_style))
    story.append(Paragraph(
        "For a 512-D ArcFace embedding vector <i>E</i> and a user token <i>T</i>, a stable seed is derived via <code>hash(T)</code>. "
        "This seed initializes a pseudorandom number generator to construct a matrix <i>R</i> (512x512). "
        "The matrix is orthonormalized using QR decomposition to yield a random projection matrix <i>Q</i>. "
        "The BioHash vector <i>B</i> is computed as:",
        body_style
    ))
    story.append(Paragraph(
        "<i>P = E · Q</i><br/>"
        "<i>B_raw = sign(P)</i>  (where +1.0 if P > 0 else -1.0)<br/>"
        "<i>B = B_raw / ||B_raw||</i>",
        code_style
    ))
    story.append(Paragraph(
        "Normalizing the bipolar vector to unit length allows the TEE to compute the genuine cosine similarity "
        "directly using a single, fast dot product (<i>B_gallery · B_probe</i>) without exposing the original vectors.",
        body_style
    ))
    
    story.append(Paragraph("Iris Keyed Permutation & XOR", h2_style))
    story.append(Paragraph(
        "Standard iris matching uses 2D Daugman templates matching with fractional Hamming Distance. "
        "To preserve distance metrics and horizontal shift resilience (axial head tilt adjustments), "
        "the transformation must be column-invariant. The iris code <i>C</i> and mask <i>M</i> (16x256x2) are transformed via: "
        "<br/>1. A column-invariant XOR key is generated based on token <i>T</i>, shape (16, 1, 2). "
        "<br/>2. A row permutation sequence (axis 0) and channel permutation sequence (axis 2) are derived from token <i>T</i>. "
        "<br/>3. The code is XORed and both arrays are shuffled. Because the XOR key broadcasts identically across all columns "
        "and columns are not shuffled relative to one another, the horizontal bit-shift matching (via <code>np.roll</code>) remains fully compatible.",
        body_style
    ))
    
    # ----------------------------------------------------
    # SECTION 4: POST-QUANTUM CRYPTOGRAPHIC ENVELOPE LAYER
    # ----------------------------------------------------
    story.append(Paragraph("4. Post-Quantum Cryptographic Envelope Layer", h1_style))
    story.append(Paragraph(
        "Even with template protection, the templates must remain encrypted at rest. To secure the database "
        "against future quantum computing decryption attacks, the system utilizes a Post-Quantum Cryptography (PQC) hybrid envelope:",
        body_style
    ))
    story.append(Paragraph(
        "<b>ML-KEM-768 (Key Encapsulation Mechanism):</b> Enclave generates an ML-KEM-768 keypair. The public key "
        "is used to encapsulate a 32-byte shared secret, yielding a KEM ciphertext. The private key remains locked inside the TEE.",
        body_style
    ))
    story.append(Paragraph(
        "<b>AES-256-GCM (Symmetric Encryption):</b> The 32-byte shared secret is extracted and used as an AES-256 key. "
        "The serialized template is encrypted with a unique 12-byte random initialization vector (nonce). "
        "The GCM tag provides authenticated decryption, guaranteeing data integrity.",
        body_style
    ))
    story.append(Paragraph(
        "<b>ML-DSA-65 (Digital Signatures):</b> The private key of a quantum-resistant ML-DSA-65 keypair signs "
        "the combined byte block (<code>kem_ciphertext + nonce + ciphertext</code>). The public signing key is loaded "
        "into the enclave to verify the signatures of fetched database records prior to decapsulation.",
        body_style
    ))
    
    story.append(Spacer(1, 10))
    story.append(PageBreak())
    
    # ----------------------------------------------------
    # SECTION 5: VERIFICATION AND ADAPTIVE FUSION FLOW
    # ----------------------------------------------------
    story.append(Paragraph("5. Enclave Verification & Fusion Engine", h1_style))
    story.append(Paragraph(
        "The authentication pipeline is executed entirely inside the secure enclave when a user claims an identity "
        "and presents probe biometrics. The verification logic is structured into the following operational stages:",
        body_style
    ))
    
    story.append(Paragraph("Stage 5.1: Decryption & Tamper Checking", h2_style))
    story.append(Paragraph(
        "The enclave retrieves the encrypted records for the claimed user ID from SQLite. Before decapsulating, "
        "it validates the ML-DSA-65 digital signature against the public signing key. If the signature does not verify "
        "(indicating database modifications, record swapping, or SQL injection), the enclave immediately aborts "
        "and triggers a security alarm. If valid, the enclave decapsulates the KEM ciphertext to recover the AES key "
        "and decrypts the templates into secure memory.",
        body_style
    ))
    
    story.append(Paragraph("Stage 5.2: Logistic Score Calibration", h2_style))
    story.append(Paragraph(
        "Comparison scores of face (cosine similarity), iris (Hamming similarity), and fingerprint (SourceAFIS score) "
        "use completely different scales. To combine them, the raw scores are calibrated into unified match probabilities "
        "using pre-fitted logistic regression models:",
        body_style
    ))
    story.append(Paragraph(
        "<i>P_modality = 1 / (1 + exp(-(a * Score_raw + b)))</i>",
        code_style
    ))
    
    story.append(Paragraph("Stage 5.3: Floor Constraints & active Modality Selection", h2_style))
    story.append(Paragraph(
        "To prevent spoofing or single-credential bypass, the enclave evaluates the calibrated match probabilities "
        "against a strict <b>matching probability floor of 0.15</b>. If a modality's probability falls below 0.15, "
        "it is flagged as inactive. If the total number of active modalities is <b>less than 2</b>, the enclave "
        "instantly rejects the login attempt (system compromise/attack mitigation).",
        body_style
    ))
    
    story.append(Paragraph("Stage 5.4: Dynamic Quality-Weighted Fusion", h2_style))
    story.append(Paragraph(
        "The final fused score is a weighted combination of active modality match probabilities. "
        "The weights are dynamically calculated and redistributed based on pre-computed quality scores (<i>Q_face, Q_iris, Q_fp</i>):",
        body_style
    ))
    story.append(Paragraph(
        "<i>W_i = Q_i / sum(Q_j for j in active_modalities)</i><br/>"
        "<i>Score_fused = sum(W_i * P_i for i in active_modalities)</i>",
        code_style
    ))
    story.append(Paragraph(
        "This fused score is compared against the secure enclave's dynamic FAR-optimized threshold (e.g., 0.65) "
        "for that specific active combination key (e.g., <code>face_iris_fp</code> or <code>face_fp</code>) to make the final MATCH / REJECT decision.",
        body_style
    ))
    
    story.append(PageBreak())
    
    # ----------------------------------------------------
    # SECTION 6: DATABASE STORAGE SCHEMA
    # ----------------------------------------------------
    story.append(Paragraph("6. Database Storage Schema", h1_style))
    story.append(Paragraph(
        "The database contains two primary relational tables. The schema details below match the SQLite "
        "implementation in [database_wrapper.py](file:///d:/Biometric%20Fusion%20till%20iris%20emb%20-%20Copy/database_wrapper.py):",
        body_style
    ))
    
    sql_code = """-- Users table: Holds unique registered identities
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Biometric Templates table: Holds signed PQC-enveloped biometric templates
CREATE TABLE IF NOT EXISTS biometric_templates (
    template_id TEXT PRIMARY KEY,
    user_id TEXT REFERENCES users(user_id) ON DELETE CASCADE,
    modality TEXT CHECK (modality IN ('face', 'iris', 'fingerprint')),
    kem_ciphertext BLOB NOT NULL, -- Encapsulated key (ML-KEM-768)
    nonce BLOB NOT NULL,          -- AES-256-GCM IV (12 bytes)
    ciphertext BLOB NOT NULL,     -- AES-256-GCM Ciphertext (serialized template)
    signature BLOB NOT NULL,      -- Integrity verification signature (ML-DSA-65)
    quality_score REAL NOT NULL,  -- Pre-computed ingestion quality score
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);"""
    story.append(Paragraph(sql_code.replace("\n", "<br/>").replace(" ", "&nbsp;"), code_style))
    
    # ----------------------------------------------------
    # SECTION 7: VALIDATION AND SECURITY VERIFICATION
    # ----------------------------------------------------
    story.append(Paragraph("7. Forensic Validation & Verification Tests", h1_style))
    story.append(Paragraph(
        "To verify that the encryption and cancelable transforms operate correctly and securely, "
        "two dedicated test runners are included in the repository. They should be run to validate any changes:",
        body_style
    ))
    
    story.append(Paragraph("Cryptographic Flow Validation", h2_style))
    story.append(Paragraph(
        "Run <code>python test_pqc_helper.py</code> to test KEM encapsulation, GCM encryption/decryption, "
        "and digital signature validation. The runner simulates database tampering (e.g. flipping a bit in the "
        "ciphertext or nonce) and asserts that the TEE signature verification immediately rejects the payload, "
        "and that AES-GCM raises decryption integrity errors.",
        body_style
    ))
    
    story.append(Paragraph("Cancelability & Unlinkability Validation", h2_style))
    story.append(Paragraph(
        "Run <code>python test_cancelable_transforms.py</code> to test template protection. "
        "It asserts that: (1) genuine matching similarity is preserved when using the same token, "
        "(2) cross-token comparison scores fall back to the impostor distribution range (cancelability/unlinkability), "
        "and (3) the in-memory projection matrix cache is securely indexed via SHA-256 hashes of user tokens.",
        body_style
    ))
    
    story.append(Spacer(1, 20))
    story.append(Paragraph("<b>End of Specification Document.</b>", body_style))
    
    # Build Document
    doc.build(story, canvasmaker=NumberedCanvas)

if __name__ == "__main__":
    create_guide_pdf()
    print("Successfully generated secure_multibiometric_system_guide.pdf")
