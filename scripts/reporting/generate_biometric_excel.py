import pickle
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

def main():
    print("Loading transformer_templates_cache.pkl...")
    with open("transformer_templates_cache.pkl", "rb") as f:
        cache_data = pickle.load(f)
        
    gallery = cache_data.get("gallery", {})
    probes = cache_data.get("probes", {})

    print("Creating Excel Workbook...")
    wb = openpyxl.Workbook()
    # Remove default sheet
    wb.remove(wb.active)

    # Styling Palette
    font_family = "Segoe UI"
    
    # Styles
    title_font = Font(name=font_family, size=16, bold=True, color="FFFFFF")
    section_font = Font(name=font_family, size=12, bold=True, color="1F497D")
    sub_header_font = Font(name=font_family, size=11, bold=True, color="202124")
    tbl_header_font = Font(name=font_family, size=11, bold=True, color="FFFFFF")
    bold_font = Font(name=font_family, size=10, bold=True, color="202124")
    regular_font = Font(name=font_family, size=10, color="202124")
    italic_font = Font(name=font_family, size=9, italic=True, color="5F6368")

    # Fills
    title_fill_overview = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid") # Deep Navy
    hdr_fill_overview = PatternFill(start_color="2C4D75", end_color="2C4D75", fill_type="solid")
    
    title_fill_face = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")     # Royal Navy
    hdr_fill_face = PatternFill(start_color="2E6B9E", end_color="2E6B9E", fill_type="solid")
    
    title_fill_iris = PatternFill(start_color="005B60", end_color="005B60", fill_type="solid")     # Deep Teal
    hdr_fill_iris = PatternFill(start_color="00838F", end_color="00838F", fill_type="solid")
    
    title_fill_fp = PatternFill(start_color="4A154B", end_color="4A154B", fill_type="solid")       # Dark Purple
    hdr_fill_fp = PatternFill(start_color="6B2D6C", end_color="6B2D6C", fill_type="solid")

    zebra_fill_1 = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
    zebra_fill_2 = PatternFill(start_color="F8F9FA", end_color="F8F9FA", fill_type="solid")
    summary_fill = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")

    # Borders
    thin_border = Border(
        left=Side(style='thin', color='D9D9D9'),
        right=Side(style='thin', color='D9D9D9'),
        top=Side(style='thin', color='D9D9D9'),
        bottom=Side(style='thin', color='D9D9D9')
    )
    header_border = Border(
        left=Side(style='thin', color='FFFFFF'),
        right=Side(style='thin', color='FFFFFF'),
        top=Side(style='medium', color='1B365D'),
        bottom=Side(style='medium', color='1B365D')
    )
    double_bottom_border = Border(
        left=Side(style='thin', color='D9D9D9'),
        right=Side(style='thin', color='D9D9D9'),
        top=Side(style='thin', color='D9D9D9'),
        bottom=Side(style='double', color='1B365D')
    )

    align_center = Alignment(horizontal='center', vertical='center')
    align_left = Alignment(horizontal='left', vertical='center')
    align_right = Alignment(horizontal='right', vertical='center')

    # ==========================================
    # 1. OVERVIEW & SUMMARY SHEET
    # ==========================================
    ws_ov = wb.create_sheet(title="Overview & Summary")
    ws_ov.views.sheetView[0].showGridLines = True

    # Title Block
    ws_ov.merge_cells("A1:I2")
    title_cell = ws_ov["A1"]
    title_cell.value = "BIOMETRIC MULTIMODAL EMBEDDINGS DATABASE (PERSONS 1 TO 100)"
    title_cell.font = title_font
    title_cell.fill = title_fill_overview
    title_cell.alignment = Alignment(horizontal='left', vertical='center', indent=1)

    ws_ov.merge_cells("A3:I3")
    sub_cell = ws_ov["A3"]
    sub_cell.value = "Master Inventory, Quality Metrics, and Per-Modality Embedding Summary for Persons 001 - 100"
    sub_cell.font = italic_font
    sub_cell.alignment = Alignment(horizontal='left', vertical='center', indent=1)

    # Key Metrics KPI Cards (Rows 5-8)
    ws_ov.cell(row=5, column=1, value="DATABASE KEY PERFORMANCE INDICATORS").font = section_font
    
    kpis = [
        ("Total Subjects", "=100", "Persons 1 to 100", 2),
        ("Total Face Embeddings", "=COUNTA('Part 1 - Face Embeddings'!A6:A1405)", "14 images / person", 4),
        ("Total Iris Embeddings", "=COUNTA('Part 2 - Iris Embeddings'!A6:A505)", "5 right irises / person", 6),
        ("Total Fingerprint Embeddings", "=COUNTA('Part 3 - Fingerprint Embeddings'!A6:A805)", "8 fingerprints / person", 8),
    ]

    for label, formula, note, col in kpis:
        c1 = ws_ov.cell(row=6, column=col, value=label)
        c1.font = italic_font
        c1.alignment = align_center
        c1.fill = summary_fill
        
        c2 = ws_ov.cell(row=7, column=col, value=formula)
        c2.font = Font(name=font_family, size=18, bold=True, color="1B365D")
        c2.alignment = align_center
        c2.fill = summary_fill
        if col > 2:
            c2.number_format = "#,##0"

        c3 = ws_ov.cell(row=8, column=col, value=note)
        c3.font = italic_font
        c3.alignment = align_center
        c3.fill = summary_fill

        for r in range(6, 9):
            ws_ov.cell(row=r, column=col).border = thin_border

    # Grand Total Embeddings KPI
    ws_ov.cell(row=6, column=9, value="Grand Total Embeddings").font = italic_font
    ws_ov.cell(row=6, column=9).fill = summary_fill
    ws_ov.cell(row=6, column=9).alignment = align_center
    c_gt = ws_ov.cell(row=7, column=9, value="=SUM(D7,F7,H7)")
    c_gt.font = Font(name=font_family, size=18, bold=True, color="005B60")
    c_gt.alignment = align_center
    c_gt.fill = summary_fill
    c_gt.number_format = "#,##0"
    ws_ov.cell(row=8, column=9, value="Full Multimodal Dataset").font = italic_font
    ws_ov.cell(row=8, column=9).fill = summary_fill
    ws_ov.cell(row=8, column=9).alignment = align_center
    for r in range(6, 9):
        ws_ov.cell(row=r, column=9).border = thin_border

    # Modality Summary Table (Rows 10-15)
    ws_ov.cell(row=10, column=1, value="MODALITY EMBEDDINGS SUMMARY & QUALITY STATISTICS").font = section_font

    mod_headers = ["Modality Part", "Modality Name", "Total Samples", "Samples/Person", "Embedding Dim", "Average Quality", "Min Quality", "Max Quality", "Average L2 Norm"]
    for c_idx, h in enumerate(mod_headers, start=1):
        cell = ws_ov.cell(row=11, column=c_idx, value=h)
        cell.font = tbl_header_font
        cell.fill = hdr_fill_overview
        cell.alignment = align_center
        cell.border = header_border

    mod_table_data = [
        ("Part 1", "Face Embeddings", "=COUNTA('Part 1 - Face Embeddings'!A6:A1405)", 14, 512,
         "=AVERAGE('Part 1 - Face Embeddings'!I6:I1405)", "=MIN('Part 1 - Face Embeddings'!I6:I1405)", "=MAX('Part 1 - Face Embeddings'!I6:I1405)", "=AVERAGE('Part 1 - Face Embeddings'!H6:H1405)"),
        ("Part 2", "Iris Embeddings", "=COUNTA('Part 2 - Iris Embeddings'!A6:A505)", 5, 512,
         "=AVERAGE('Part 2 - Iris Embeddings'!I6:I505)", "=MIN('Part 2 - Iris Embeddings'!I6:I505)", "=MAX('Part 2 - Iris Embeddings'!I6:I505)", "=AVERAGE('Part 2 - Iris Embeddings'!H6:H505)"),
        ("Part 3", "Fingerprint Embeddings", "=COUNTA('Part 3 - Fingerprint Embeddings'!A6:A805)", 8, 512,
         "=AVERAGE('Part 3 - Fingerprint Embeddings'!I6:I805)", "=MIN('Part 3 - Fingerprint Embeddings'!I6:I805)", "=MAX('Part 3 - Fingerprint Embeddings'!I6:I805)", "=AVERAGE('Part 3 - Fingerprint Embeddings'!H6:H805)"),
    ]

    for row_idx, r_data in enumerate(mod_table_data, start=12):
        for col_idx, val in enumerate(r_data, start=1):
            cell = ws_ov.cell(row=row_idx, column=col_idx, value=val)
            cell.font = regular_font
            cell.border = thin_border
            if col_idx in [1, 2]:
                cell.alignment = align_left
            elif col_idx in [3, 4, 5]:
                cell.alignment = align_center
                if col_idx in [3, 4, 5] and isinstance(val, int):
                    cell.number_format = "#,##0"
            else:
                cell.alignment = align_right
                cell.number_format = "0.0000"

    # Summary Total Row
    tot_row = 15
    ws_ov.cell(row=tot_row, column=1, value="TOTAL / SUMMARY").font = bold_font
    ws_ov.cell(row=tot_row, column=2, value="All Modalities Combined").font = bold_font
    ws_ov.cell(row=tot_row, column=3, value="=SUM(C12:C14)").font = bold_font
    ws_ov.cell(row=tot_row, column=4, value="=SUM(D12:D14)").font = bold_font
    ws_ov.cell(row=tot_row, column=5, value="512").font = bold_font
    ws_ov.cell(row=tot_row, column=6, value="=AVERAGE(F12:F14)").font = bold_font
    ws_ov.cell(row=tot_row, column=7, value="=MIN(G12:G14)").font = bold_font
    ws_ov.cell(row=tot_row, column=8, value="=MAX(H12:H14)").font = bold_font
    ws_ov.cell(row=tot_row, column=9, value="=AVERAGE(I12:I14)").font = bold_font

    for col_idx in range(1, 10):
        cell = ws_ov.cell(row=tot_row, column=col_idx)
        cell.fill = summary_fill
        cell.border = double_bottom_border
        if col_idx in [3, 4, 5]:
            cell.alignment = align_center
            cell.number_format = "#,##0"
        elif col_idx >= 6:
            cell.alignment = align_right
            cell.number_format = "0.0000"

    # Per-Person Subject Inventory Master Table (Rows 17 to 118)
    ws_ov.cell(row=17, column=1, value="PER-PERSON EMBEDDING INVENTORY MASTER LIST (PERSON 1 TO 100)").font = section_font

    subj_headers = ["Subject ID", "Person Index", "Face Samples (14)", "Iris Samples (5)", "Fingerprint Samples (8)", "Total Embeddings", "Avg Face Quality", "Avg Iris Quality", "Avg FP Quality"]
    for c_idx, h in enumerate(subj_headers, start=1):
        cell = ws_ov.cell(row=18, column=c_idx, value=h)
        cell.font = tbl_header_font
        cell.fill = hdr_fill_overview
        cell.alignment = align_center
        cell.border = header_border

    start_p_row = 19
    for p_num in range(1, 101):
        cur_row = start_p_row + (p_num - 1)
        subj_id = f"Person_{p_num:03d}"
        
        ws_ov.cell(row=cur_row, column=1, value=subj_id).alignment = align_left
        ws_ov.cell(row=cur_row, column=2, value=p_num).alignment = align_center
        
        # Formulas using COUNTIF and AVERAGEIFS referencing data tabs
        c_face = ws_ov.cell(row=cur_row, column=3, value=f"=COUNTIF('Part 1 - Face Embeddings'!B:B, \"{subj_id}\")")
        c_iris = ws_ov.cell(row=cur_row, column=4, value=f"=COUNTIF('Part 2 - Iris Embeddings'!B:B, \"{subj_id}\")")
        c_fp   = ws_ov.cell(row=cur_row, column=5, value=f"=COUNTIF('Part 3 - Fingerprint Embeddings'!B:B, \"{subj_id}\")")
        c_tot  = ws_ov.cell(row=cur_row, column=6, value=f"=SUM(C{cur_row}:E{cur_row})")
        
        q_face = ws_ov.cell(row=cur_row, column=7, value=f"=AVERAGEIFS('Part 1 - Face Embeddings'!I:I, 'Part 1 - Face Embeddings'!B:B, \"{subj_id}\")")
        q_iris = ws_ov.cell(row=cur_row, column=8, value=f"=AVERAGEIFS('Part 2 - Iris Embeddings'!I:I, 'Part 2 - Iris Embeddings'!B:B, \"{subj_id}\")")
        q_fp   = ws_ov.cell(row=cur_row, column=9, value=f"=AVERAGEIFS('Part 3 - Fingerprint Embeddings'!I:I, 'Part 3 - Fingerprint Embeddings'!B:B, \"{subj_id}\")")

        fill = zebra_fill_2 if p_num % 2 == 0 else zebra_fill_1
        for col_idx in range(1, 10):
            cell = ws_ov.cell(row=cur_row, column=col_idx)
            cell.font = regular_font
            cell.fill = fill
            cell.border = thin_border
            if col_idx in [3, 4, 5, 6]:
                cell.alignment = align_center
                cell.number_format = "#,##0"
            elif col_idx >= 7:
                cell.alignment = align_right
                cell.number_format = "0.0000"

    # ==========================================
    # HELPER TO BUILD MODALITY TABS
    # ==========================================
    def build_modality_sheet(sheet_title, main_fill, hdr_fill, modality_key, expected_samples_per_person):
        ws = wb.create_sheet(title=sheet_title)
        ws.views.sheetView[0].showGridLines = True

        # Sheet Title Header
        ws.merge_cells("A1:Z2")
        t_cell = ws["A1"]
        t_cell.value = f"BIOMETRIC EMBEDDINGS DATASET - {sheet_title.upper()}"
        t_cell.font = title_font
        t_cell.fill = main_fill
        t_cell.alignment = Alignment(horizontal='left', vertical='center', indent=1)

        ws.merge_cells("A3:Z3")
        s_cell = ws["A3"]
        s_cell.value = f"Sequential 512-Dimensional Vector Embeddings for Person_001 to Person_100 ({expected_samples_per_person} samples per person)"
        s_cell.font = italic_font
        s_cell.alignment = Alignment(horizontal='left', vertical='center', indent=1)

        # Table Header Row (Row 5)
        headers = [
            "Record ID", "Subject ID", "Person Number", "Sample Index", "Image Category", "Filename",
            "Embedding Dim", "L2 Vector Norm", "Quality Score", "Vector Preview (First 5 Values)"
        ]
        # Add Dim_1 to Dim_16 preview columns
        for d in range(1, 17):
            headers.append(f"Dim_{d:03d}")
        headers.append("Full 512-D Embedding Vector (JSON Array)")

        for c_idx, h in enumerate(headers, start=1):
            cell = ws.cell(row=5, column=c_idx, value=h)
            cell.font = tbl_header_font
            cell.fill = hdr_fill
            cell.alignment = align_center
            cell.border = header_border

        # Populate Rows
        current_row = 6
        rec_counter = 1

        for subj_id in range(1, 101):
            subj_str = f"Person_{subj_id:03d}"
            
            # Gather samples for this person
            samples_list = []
            
            if modality_key == "face":
                # Gallery face sample first
                if subj_id in gallery and "face" in gallery[subj_id]:
                    gal_face = gallery[subj_id]["face"]
                    samples_list.append({
                        "category": "Gallery",
                        "filename": gal_face.get("filename", "face_06.jpg"),
                        "embedding": gal_face.get("embedding"),
                        "quality": gal_face.get("quality", 0.8)
                    })
                # Probe face samples (13)
                if subj_id in probes and "face" in probes[subj_id]:
                    for item in probes[subj_id]["face"]:
                        samples_list.append({
                            "category": "Probe",
                            "filename": item.get("filename", "face_probe.jpg"),
                            "embedding": item.get("embedding"),
                            "quality": item.get("quality", 0.75)
                        })
            
            elif modality_key == "iris":
                # Probes iris samples (5)
                if subj_id in probes and "iris" in probes[subj_id]:
                    for item in probes[subj_id]["iris"]:
                        samples_list.append({
                            "category": "Right Iris Probe",
                            "filename": item.get("filename", "iris_R.jpg"),
                            "embedding": item.get("embedding"),
                            "quality": item.get("quality", 0.70)
                        })

            elif modality_key == "fingerprint":
                # Probes fingerprint samples (8)
                if subj_id in probes and "fingerprint" in probes[subj_id]:
                    for item in probes[subj_id]["fingerprint"]:
                        samples_list.append({
                            "category": "Fingerprint Probe",
                            "filename": item.get("filename", "fingerprint.tif"),
                            "embedding": item.get("embedding"),
                            "quality": item.get("quality", 0.65)
                        })

            # Write samples
            for s_idx, sample in enumerate(samples_list, start=1):
                rec_prefix = "FACE" if modality_key == "face" else ("IRIS" if modality_key == "iris" else "FP")
                rec_id = f"{rec_prefix}_{rec_counter:04d}"
                
                emb_arr = sample["embedding"]
                if emb_arr is None or not isinstance(emb_arr, np.ndarray):
                    emb_arr = np.zeros(512, dtype=np.float32)

                # Format vector preview string
                preview_vals = [f"{v:.4f}" for v in emb_arr[:5]]
                preview_str = "[" + ", ".join(preview_vals) + ", ...]"
                
                full_vector_str = "[" + ", ".join([f"{v:.6f}" for v in emb_arr]) + "]"

                # Row values
                # Note column H (col 8) is L2 Vector Norm computed using Excel formula =SQRT(SUMSQ(K6:Z6)) over preview dims or full sum
                row_vals = [
                    rec_id,
                    subj_str,
                    subj_id,
                    s_idx,
                    sample["category"],
                    sample["filename"],
                    512,
                    f"=SQRT(SUMSQ(K{current_row}:Z{current_row}))", # Excel formula for norm
                    float(sample["quality"]),
                    preview_str
                ]
                
                # Append first 16 vector dimension values as numbers
                for d_val in emb_arr[:16]:
                    row_vals.append(float(d_val))
                    
                # Append full JSON vector string
                row_vals.append(full_vector_str)

                # Fill row in sheet
                fill = zebra_fill_2 if rec_counter % 2 == 0 else zebra_fill_1

                for col_idx, val in enumerate(row_vals, start=1):
                    cell = ws.cell(row=current_row, column=col_idx, value=val)
                    cell.font = regular_font
                    cell.fill = fill
                    cell.border = thin_border
                    
                    if col_idx in [1, 2, 5, 6]:
                        cell.alignment = align_left
                    elif col_idx in [3, 4, 7]:
                        cell.alignment = align_center
                        cell.number_format = "#,##0"
                    elif col_idx == 8:
                        cell.alignment = align_right
                        cell.number_format = "0.0000"
                    elif col_idx == 9:
                        cell.alignment = align_right
                        cell.number_format = "0.0000"
                    elif col_idx == 10:
                        cell.alignment = align_center
                        cell.font = Font(name="Consolas", size=9, color="333333")
                    elif 11 <= col_idx <= 26:
                        cell.alignment = align_right
                        cell.number_format = "0.0000"
                    elif col_idx == 27:
                        cell.alignment = align_left
                        cell.font = Font(name="Consolas", size=8, color="555555")

                current_row += 1
                rec_counter += 1

        # Freeze headers row 5
        ws.freeze_panes = "A6"
        return ws

    # ==========================================
    # 2. BUILD PART 1 - FACE EMBEDDINGS SHEET
    # ==========================================
    print("Building Part 1 - Face Embeddings (14 images x 100 persons)...")
    build_modality_sheet("Part 1 - Face Embeddings", title_fill_face, hdr_fill_face, "face", 14)

    # ==========================================
    # 3. BUILD PART 2 - IRIS EMBEDDINGS SHEET
    # ==========================================
    print("Building Part 2 - Iris Embeddings (5 right irises x 100 persons)...")
    build_modality_sheet("Part 2 - Iris Embeddings", title_fill_iris, hdr_fill_iris, "iris", 5)

    # ==========================================
    # 4. BUILD PART 3 - FINGERPRINT EMBEDDINGS SHEET
    # ==========================================
    print("Building Part 3 - Fingerprint Embeddings (8 fingerprints x 100 persons)...")
    build_modality_sheet("Part 3 - Fingerprint Embeddings", title_fill_fp, hdr_fill_fp, "fingerprint", 8)

    # ==========================================
    # AUTO-FIT COLUMN WIDTHS & FREEZE PANES
    # ==========================================
    print("Auto-formatting column widths across all sheets...")
    ws_ov.freeze_panes = "A19"

    for sheet in wb.worksheets:
        for col in sheet.columns:
            max_len = 0
            col_letter = get_column_letter(col[0].column)
            
            # Check length of first 30 rows for performance
            for cell in list(col)[:35]:
                val_str = str(cell.value or '')
                if val_str.startswith("="):
                    max_len = max(max_len, 10)
                else:
                    max_len = max(max_len, min(len(val_str), 35))
            
            adjusted_width = max(max_len + 4, 12)
            sheet.column_dimensions[col_letter].width = min(adjusted_width, 45)

    output_filename = "Biometric_Embeddings_Persons_1_to_100.xlsx"
    print(f"Saving workbook to {output_filename}...")
    wb.save(output_filename)
    print(f"SUCCESSFULLY CREATED {output_filename}!")

if __name__ == "__main__":
    main()
