"""Step 7: Excel sanity check (single cycle) and annotated video overlay rendering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from step2_track_operator import COCO_SKELETON
from step6_read_timings import extract_timings_and_flags
from step5_cleanup_predictions import get_station_order_and_min_durations


def build_excel_sanity_table(
    clean_df: pd.DataFrame,
    expected_ops: list[str],
    tol_sec: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    """Compare predicted operation timings against Excel GT (sanity check only for 1 cycle)."""
    _, gt_totals, gt_sum = extract_timings_and_flags(clean_df, expected_ops, pred_col="operation")
    _, pred_totals, pred_sum = extract_timings_and_flags(clean_df, expected_ops, pred_col="pred_clean")

    merged = gt_totals.merge(pred_totals, on="operation", how="outer", suffixes=("_gt", "_pred"))
    for col in ("start_sec_gt", "end_sec_gt", "elapsed_sec_gt", "start_sec_pred", "end_sec_pred", "elapsed_sec_pred"):
        merged[col] = merged[col].fillna(0.0)
    merged["start_err_sec"] = (merged["start_sec_pred"] - merged["start_sec_gt"]).round(2)
    merged["end_err_sec"] = (merged["end_sec_pred"] - merged["end_sec_gt"]).round(2)
    merged["elapsed_err_sec"] = (merged["elapsed_sec_pred"] - merged["elapsed_sec_gt"]).round(2)
    merged["within_1s_tol"] = merged["elapsed_err_sec"].abs() <= tol_sec

    cycle_cmp = {
        "gt_total_assembly_sec": gt_sum["total_assembly_sec"],
        "pred_total_assembly_sec": pred_sum["total_assembly_sec"],
        "total_time_err_sec": round(pred_sum["total_assembly_sec"] - gt_sum["total_assembly_sec"], 2),
        "gt_active_work_sec": gt_sum["active_work_sec"],
        "pred_active_work_sec": pred_sum["active_work_sec"],
    }
    return merged, cycle_cmp


def render_overlay_video(
    video_path: Path,
    clean_df: pd.DataFrame,
    operator_df: pd.DataFrame,
    summary_json: dict,
    out_video: Path,
    out_preview: Path,
    show_gt: bool = True,
    sample_fps: float = 5.0,
) -> None:
    """Render an MP4 overlay video and a 6-frame JPG preview with predicted operations & timers."""
    merged = clean_df.merge(
        operator_df[
            ["frame_idx", "track_id", "pose_missing", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
            + [f"kp_{k}_{ax}" for k in range(17) for ax in ("x", "y", "conf")]
        ],
        on="frame_idx",
        how="left",
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), sample_fps, (w, h))

    min_frame = int(merged["frame_idx"].min())
    max_frame = int(merged["frame_idx"].max())
    row_by_fidx = merged.set_index("frame_idx")

    asm_start = float(summary_json.get("assembly_start_sec", 0.0))
    asm_end = float(summary_json.get("assembly_end_sec", 0.0))
    needs_review = bool(summary_json.get("needs_review", False))

    preview_targets = set(merged["frame_idx"].iloc[np.linspace(0, len(merged) - 1, 6, dtype=int)].astype(int).tolist())
    preview_tiles: list[np.ndarray] = []

    cur_op_label: str | None = None
    cur_op_start: float = 0.0

    cap.set(cv2.CAP_PROP_POS_FRAMES, min_frame)
    for fidx in range(min_frame, max_frame + 1):
        ret, frame = cap.read()
        if not ret:
            break
        if fidx not in row_by_fidx.index:
            continue

        row = row_by_fidx.loc[fidx]
        t = float(row["timestamp_sec"])
        pred_op = str(row["pred_clean"])
        conf = float(row["pred_conf"])
        gt_op = str(row["operation"])

        if pred_op != cur_op_label:
            cur_op_label = pred_op
            cur_op_start = t
        op_elapsed = max(0.0, t - cur_op_start)

        if pred_op == "before":
            asm_elapsed = 0.0
        elif pred_op == "after":
            asm_elapsed = max(0.0, asm_end - asm_start)
        else:
            asm_elapsed = max(0.0, t - asm_start)

        # Draw operator box & skeleton if detected
        missing = bool(row["pose_missing"])
        if not missing:
            x1, y1, x2, y2 = [int(round(row[c])) for c in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for i, j in COCO_SKELETON:
                if row[f"kp_{i}_conf"] > 0.3 and row[f"kp_{j}_conf"] > 0.3:
                    p1 = (int(round(row[f"kp_{i}_x"])), int(round(row[f"kp_{i}_y"])))
                    p2 = (int(round(row[f"kp_{j}_x"])), int(round(row[f"kp_{j}_y"])))
                    cv2.line(frame, p1, p2, (255, 255, 0), 2)

        # Top HUD banner
        cv2.rectangle(frame, (0, 0), (w, 72), (15, 15, 15), -1)
        line1 = f"t={t:6.1f}s | PRED OP: {pred_op} (conf={conf:.2f}) | Op Timer: {op_elapsed:4.1f}s | Assembly: {asm_elapsed:5.1f}s"
        cv2.putText(frame, line1, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2)

        gt_str = f"Excel GT: {gt_op}" if show_gt else "Unannotated Cycle (Inference)"
        status_color = (0, 165, 255) if needs_review else (220, 220, 220)
        line2 = f"{gt_str} | Pose: {'MISSING' if missing else 'OK'} | Review: {'FLAGGED' if needs_review else 'OK'}"
        cv2.putText(frame, line2, (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_color, 2)

        writer.write(frame)
        if fidx in preview_targets:
            preview_tiles.append(cv2.resize(frame, (640, 360)))

    cap.release()
    writer.release()

    if preview_tiles:
        while len(preview_tiles) % 2 != 0:
            preview_tiles.append(np.zeros_like(preview_tiles[0]))
        grid = np.vstack([np.hstack(preview_tiles[i : i + 2]) for i in range(0, len(preview_tiles), 2)])
        cv2.imwrite(str(out_preview), grid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 7: Excel sanity check + overlay video renderer.")
    parser.add_argument(
        "--video",
        type=Path,
        default=Path(
            r"C:\Code Files\Video_Analytics\sustAGE Actions+Postures videos"
            r"\sustAGE_Station10_User123\1.May24_User_123_WS10_afternoon_cycles_L_view.avi"
        ),
    )
    parser.add_argument("--clean-csv", type=Path, default=Path("outputs/step5_cleaned_preds.csv"))
    parser.add_argument("--operator-csv", type=Path, default=Path("outputs/step2_ws10_u123_afternoon_operator_5fps.csv"))
    parser.add_argument("--summary-json", type=Path, default=Path("outputs/step6_summary.json"))
    parser.add_argument("--ref-labels", type=Path, default=Path("outputs/step1_ws10_u123_afternoon_labels_5fps.csv"))
    parser.add_argument("--no-gt", action="store_true", help="Skip Excel comparison when running on unannotated cycle")
    parser.add_argument("--out-sanity", type=Path, default=Path("outputs/step7_excel_sanity.csv"))
    parser.add_argument("--out-video", type=Path, default=Path("outputs/step7_overlay.mp4"))
    parser.add_argument("--out-preview", type=Path, default=Path("outputs/step7_overlay_preview.jpg"))
    args = parser.parse_args()

    clean_df = pd.read_csv(args.clean_csv)
    operator_df = pd.read_csv(args.operator_csv)
    summary = json.loads(args.summary_json.read_text(encoding="utf-8"))

    if not args.no_gt:
        expected_ops, _ = get_station_order_and_min_durations(args.ref_labels)
        sanity_df, cycle_cmp = build_excel_sanity_table(clean_df, expected_ops)
        args.out_sanity.parent.mkdir(parents=True, exist_ok=True)
        sanity_df.to_csv(args.out_sanity, index=False)
        print("NOTE: Single annotated cycle — Excel timing comparison is a sanity check only (no accuracy claim).")
        print(sanity_df.to_string(index=False))
        print("Cycle comparison:", cycle_cmp)
        print(f"Saved sanity check table to {args.out_sanity}")

    render_overlay_video(
        video_path=args.video,
        clean_df=clean_df,
        operator_df=operator_df,
        summary_json=summary,
        out_video=args.out_video,
        out_preview=args.out_preview,
        show_gt=not args.no_gt,
    )
    print(f"Saved overlay video to {args.out_video}")
    print(f"Saved preview grid to {args.out_preview}")


if __name__ == "__main__":
    main()
