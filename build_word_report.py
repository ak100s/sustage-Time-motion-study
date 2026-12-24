"""Build a clean, well-formatted Word (.docx) project report from measured results and charts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from generate_report_charts import collect_variability_data


def set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    hdr_cells = table.rows[0].cells
    for idx, text in enumerate(headers):
        hdr_cells[idx].text = ""
        p = hdr_cells[idx].paragraphs[0]
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(255, 255, 255)
        set_cell_bg(hdr_cells[idx], "1E4E79")
        set_cell_margins(hdr_cells[idx])

    for r_idx, row_vals in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        bg = "F4F7FA" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            row_cells[c_idx].text = ""
            p = row_cells[c_idx].paragraphs[0]
            run = p.add_run(str(val))
            run.font.size = Pt(9)
            set_cell_bg(row_cells[c_idx], bg)
            set_cell_margins(row_cells[c_idx])


def add_heading(doc: Document, text: str, level: int) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(30, 78, 121) if level == 1 else RGBColor(43, 108, 176)


def add_bullet(doc: Document, bold_prefix: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    r1 = p.add_run(bold_prefix)
    r1.bold = True
    r1.font.size = Pt(10)
    r2 = p.add_run(body)
    r2.font.size = Pt(10)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.3) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(img_path), width=Inches(width_in))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(90, 90, 90)


def main() -> None:
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    # Title block
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_after = Pt(2)
    t_run = title_p.add_run("Car Door Assembly Operation Timing — Project Report")
    t_run.bold = True
    t_run.font.size = Pt(18)
    t_run.font.color.rgb = RGBColor(30, 78, 121)

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_p.paragraph_format.space_after = Pt(12)
    s_run = sub_p.add_run(
        "Automated operation start/end detection and elapsed-time measurement across Stations 10, 20, and 30"
    )
    s_run.font.size = Pt(10.5)
    s_run.font.color.rgb = RGBColor(90, 90, 90)

    # 1. Overview & How Everything Was Done
    add_heading(doc, "1. Project Goal & How Each Step Was Done", level=1)
    intro = doc.add_paragraph(
        "The goal of this project is to automatically measure how long each assembly operation takes "
        "and the total time required to finish a car door assembly from factory video. "
        "Because the car door moves along a conveyor belt, coworkers walk past in the background, "
        "and operators briefly walk away to fetch parts or tools, the pipeline isolates the main operator, "
        "tracks body movement plus visual tool context, and turns frame predictions into clean operation timelines."
    )
    intro.paragraph_format.space_after = Pt(6)

    add_bullet(
        doc,
        "Step 1 — Turn Excel Annotations into Frame Labels (step1_build_labels.py): ",
        "Videos run at 30 FPS, so we sampled every 6th frame (5 FPS, 0.2 s per frame) to keep even 1-second actions "
        "covered by 5 frames. Because different stations wrote Excel timestamps differently (MM.SS, M:SS, or whole seconds), "
        "the loader tests candidate formats against each row's total time (Tt) and picks the matching format. "
        "Merged operation cells were forward-filled, overlapping rows gave shared frames to the later row, "
        "short gaps kept the previous label, long gaps (> 20 s, such as WS10's 52 s pause) became an explicit 'idle' class, "
        "and frames outside the cycle became 'before' and 'after'.",
    )
    add_bullet(
        doc,
        "Step 2 — Find and Follow the Right Operator (step2_track_operator.py): ",
        "Other workers appear in the background, so we ran YOLO11s-Pose with BoT-SORT tracking at native 30 FPS "
        "and ranked tracks by frames_present x median_box_area. This automatically selected the larger foreground operator "
        "and ignored smaller background passers-by. When door occlusion split an operator's track into sequential IDs, "
        "compatible foreground tracks were stitched together. Missing frames were flagged and forward-filled.",
    )
    add_bullet(
        doc,
        "Step 3 — Build Conveyor-Invariant Features (step3_build_features.py & step3b_extract_videomae.py): ",
        "Because the cart moves on a conveyor belt, raw pixel (x, y) coordinates were avoided so the model would not "
        "memorize cart location. Each frame's 17 body keypoints were centered at the hips, scaled by stable body size "
        "(combining shoulder width and torso length so side-view frames never blow up), and paired with joint velocities, "
        "relative walking speed, posture angles, and >1 s missing flags (100 features total, trimmed to 60 upper-body + hip "
        "features to drop noisy legs behind the cart). To separate operations with similar posture but different tools/parts, "
        "we also extracted 768-D Kinetics VideoMAE embeddings from 3.2 s (16-frame) expanded crops around the operator.",
    )
    add_bullet(
        doc,
        "Step 4 — Sequence Models & Regime Choice (step4a, step4b, train_final_models.py): ",
        "Feature and label arrays were trimmed to the shorter length to prevent 1-frame video/Excel mismatches. "
        "Because each station had only 2 to 4 annotated cycles (< 5 cycles regime), we evaluated both Dynamic Time Warping (DTW) "
        "and a 2-stage MS-TCN (8 dilated layers -> 102.2 s receptive field at 5 FPS, dropout 0.55, speed-warping 0.75x-1.30x "
        "and Gaussian noise augmentation, and leak-free 16-D VideoMAE PCA fitted only on training folds).",
    )
    add_bullet(
        doc,
        "Steps 5, 6 & 7 — Clean Predictions, Read Times & Verify (step5, step6, step7, predict_video.py): ",
        "Raw frame predictions were cleaned with a 1 s (5-frame) median filter, a station-order Viterbi decoder "
        "(allowing skipped steps and idle detours without jumping arbitrarily backward), and short-segment merging "
        "(< 0.5x shortest duration seen in Excel) so brief trips away from the trolley are not mistaken for the end of an operation. "
        "Each operation's start, end, and elapsed time are read at label changes, total assembly time runs from the first active "
        "operation to the start of 'after', and missing operations or low-confidence segments (< 0.60) are flagged for review.",
    )

    # 2. Elapsed Time Variability Across Training Sets
    add_heading(doc, "2. Variability of Elapsed Time Across Training Sets", level=1)
    doc.add_paragraph(
        "Across all 11 annotated sessions, assembly speed varies strongly across workers and shifts. "
        "A static timer or fixed-window rule cannot measure operations reliably:"
    ).paragraph_format.space_after = Pt(4)

    var_df = collect_variability_data()
    cyc_df = var_df[["station", "short_cycle", "active_sec", "idle_sec", "total_asm_sec"]].drop_duplicates()
    cyc_rows = [
        [r.station, r.short_cycle, f"{r.active_sec:.0f} s", f"{r.idle_sec:.0f} s", f"{r.total_asm_sec:.0f} s"]
        for r in cyc_df.itertuples(index=False)
    ]
    add_styled_table(
        doc,
        ["Station", "Session", "Active Work Time", "Idle / Gap Time", "Total Assembly Time"],
        cyc_rows,
    )

    doc.add_paragraph(
        "Key variability observed: WS10 cycles range from 195 s to 282 s (1.45x spread, plus a 52 s idle pause in U123 afternoon). "
        "Within WS10, individual operations vary up to 4.75x (Op 50: 4-19 s, Op 70: 13-59 s, Op 40: 41-74 s). "
        "WS20 spans 147 s to 395 s (2.7x spread), and WS30 spans 138 s to 208 s (1.51x spread)."
    ).paragraph_format.space_before = Pt(6)

    add_figure(
        doc,
        Path("reports/fig1_elapsed_variability.png"),
        "Figure 1. Total assembly time variability across all 11 sessions (left) and WS10 per-operation duration spread (right).",
    )

    # 3. Model Selection & Test-Set Errors
    add_heading(doc, "3. Model Selection & Test-Set Errors (Leave-One-Cycle-Out)", level=1)
    doc.add_paragraph(
        "Each station model was evaluated by holding out one full cycle at a time (training only on the remaining cycles "
        "of that station) and measuring held-out frame accuracy, total assembly time error, and mean operation duration error (MAE)."
    ).paragraph_format.space_after = Pt(4)

    rep = json.loads(Path("models/training_report.json").read_text(encoding="utf-8"))
    st_rows = []
    for st in ("ws10", "ws20", "ws30"):
        info = rep[st]
        st_rows.append(
            [
                st.upper(),
                str(len(info["cycles"])),
                info["selected_mode"],
                f"{info['loco_mean_dtw_vmae']:.1f}%",
                f"{info['loco_mean_pose_only']:.1f}%",
                f"{info['loco_mean_pose_vmae']:.1f}%",
                f"{info['final_train_acc']:.1f}%",
            ]
        )
    add_styled_table(
        doc,
        ["Station", "Cycles", "Selected Final Mode", "DTW + VMAE", "MS-TCN Pose", "MS-TCN Pose+VMAE", "Final Train Acc"],
        st_rows,
    )

    doc.add_paragraph("").paragraph_format.space_after = Pt(2)
    fold_rows = []
    for st in ("ws10", "ws20", "ws30"):
        info = rep[st]
        sel_key = "pose_vmae" if info["selected_mode"] == "pose+videomae" else "pose_only"
        for f in info["folds"][sel_key]:
            fold_rows.append(
                [
                    st.upper(),
                    f["held_out"].replace(f"{st}_", ""),
                    f["worker"],
                    f"{f['clean_acc']:.1f}%",
                    f"{f['total_time_err_s']:+.1f} s",
                    f"{f['op_mae_s']:.2f} s",
                ]
            )
    add_styled_table(
        doc,
        ["Station", "Held-Out Test Cycle", "Worker", "Test Frame Acc", "Total-Time Error (Pred-GT)", "Mean Op Duration Error"],
        fold_rows,
    )

    add_figure(
        doc,
        Path("reports/fig2_model_comparison.png"),
        "Figure 2. Held-out accuracy comparing DTW, Pose-only MS-TCN, and Pose+VideoMAE MS-TCN across stations and WS10 cycles.",
    )
    add_figure(
        doc,
        Path("reports/fig3_test_errors.png"),
        "Figure 3. Held-out test-set total assembly time error (left) and mean operation duration error (right) for every test cycle.",
    )
    add_figure(
        doc,
        Path("reports/fig4_ws10_confusion_and_timeline.png"),
        "Figure 4. WS10 held-out confusion matrix across 4 cycles (left) and predicted vs. Excel timeline on U124 morning (right).",
    )

    add_heading(doc, "What the Test-Set Errors Show", level=2)
    add_bullet(
        doc,
        "Total assembly time is accurate on WS10 and WS30: ",
        "Even on unseen cycles, total-cycle time error stays between -1.6 s and +3.4 s on WS10 and +0.2 s to -4.6 s on WS30 "
        "(very close to the 1 s Excel rounding tolerance on most sessions).",
    )
    add_bullet(
        doc,
        "Adding VideoMAE reduced tool/part confusion on WS10: ",
        "Pose-only MS-TCN often confused operations with similar standing posture (such as Op 50 outer panel vs. Op 40/60 gaskets). "
        "Adding 16-D VideoMAE embeddings lifted WS10 mean test accuracy from 67.8% to 74.0% (reaching 93.4% and 2.97 s op MAE on U124 morning).",
    )
    add_bullet(
        doc,
        "Why WS20 accuracy is lower (33.1%): ",
        "On WS20's outer camera, the car door sits between the camera and the worker, blocking 58%-89% of pose detections. "
        "In addition, U127's Excels used different operation codes than U124, leaving only 2 consistent cycles (1 training cycle per test fold).",
    )
    add_bullet(
        doc,
        "Single-cycle classes in LOCO: ",
        "In WS10, Op 10 (7 s) and idle (52 s) appear only in U123 afternoon, so they never exist in the training split when U123 afternoon is held out. "
        "Collecting 5+ consistent cycles per station will resolve both single-cycle classes and inner-camera WS20 coverage.",
    )

    # 4. Deliverables & Usage
    add_heading(doc, "4. Final Trained Models & How to Run", level=1)
    add_bullet(
        doc,
        "Final Checkpoints (models/): ",
        "ws10_final_model.pt (trained on 4 WS10 cycles), ws20_final_model.pt (trained on 2 consistent WS20 U124 cycles), "
        "and ws30_final_model.pt (trained on 3 WS30 cycles).",
    )
    add_bullet(
        doc,
        "Run on a New Video (predict_video.py): ",
        "Run C:\\venvs\\sustage\\Scripts\\python.exe predict_video.py --video \"<path_to_video.avi>\" "
        "--checkpoint models\\ws10_final_model.pt --render-overlay to generate per-frame labels, operation start/end/elapsed CSVs, "
        "total assembly time JSON with review flags, and an annotated MP4 video.",
    )

    out_docx = Path("REPORT.docx")
    doc.save(out_docx)
    print(f"Saved Word report to {out_docx.resolve()}")


if __name__ == "__main__":
    main()
