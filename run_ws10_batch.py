"""Batch Steps 1-3 runner for all 4 Station 10 (WS10) L_view annotated cycles."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from step1_build_labels import build_frame_label_table
from step2_track_operator import (
    extract_operator_table,
    run_tracking,
    save_verification_grid,
    select_operator_tracks,
    summarize_tracks,
)
from step3_build_features import build_pose_features

WS10_CYCLES = [
    (
        "ws10_u123_afternoon",
        "U123",
        Path(r"sustAGE_Station10_User123\1.May24_User_123_WS10_afternoon_cycles_L_view.avi"),
        Path(r"sustAGE_Station10_User123\1.MURI_SustAGE_WS10_User123_afternoon_Eng.xlsx"),
    ),
    (
        "ws10_u123_morning",
        "U123",
        Path(r"sustAGE_Station10_User123\2.May24_User_123_WS10_morning_cycles_L_view.avi"),
        Path(r"sustAGE_Station10_User123\2.MURI_SustAGE_WS10_User123_morning_Eng.xlsx"),
    ),
    (
        "ws10_u124_afternoon",
        "U124",
        Path(r"sustAGE_Station10_User124\1.User_124_May19_WS10_afternoon_cycle_L_view.avi"),
        Path(r"sustAGE_Station10_User124\1.MURI_SustAGE_WS10_User124_afternoon_Eng.xlsx"),
    ),
    (
        "ws10_u124_morning",
        "U124",
        Path(r"sustAGE_Station10_User124\2.User_124_May19_WS10_morning_cycle_L_view.avi"),
        Path(r"sustAGE_Station10_User124\2.MURI_SustAGE_WS10_User124_morning_Eng.xlsx"),
    ),
]


def main(step1_only: bool = False) -> None:
    out_dir = Path("outputs/ws10")
    out_dir.mkdir(parents=True, exist_ok=True)

    for tag, worker, vid_path, xlsx_path in WS10_CYCLES:
        lbl_csv = out_dir / f"{tag}_step1_labels.csv"
        df_lbl = build_frame_label_table(
            vid_path, xlsx_path, sample_fps=5.0, buffer_sec=10.0, idle_gap_sec=20.0
        )
        df_lbl.to_csv(lbl_csv, index=False)
        t0, t1 = df_lbl["timestamp_sec"].min(), df_lbl["timestamp_sec"].max()
        counts = dict(df_lbl["operation"].value_counts().sort_index())
        print(f"[Step 1] {tag} ({worker}): {len(df_lbl)} frames ({t0:.1f}->{t1:.1f}s) | {counts}")

        if step1_only:
            continue

        op_csv = out_dir / f"{tag}_step2_operator.csv"
        feat_csv = out_dir / f"{tag}_step3_features.csv"

        if tag == "ws10_u123_afternoon" and Path("outputs/step2_ws10_u123_afternoon_operator_5fps.csv").exists():
            shutil.copy("outputs/step2_ws10_u123_afternoon_operator_5fps.csv", op_csv)
            shutil.copy("outputs/step2_verify_grid.jpg", out_dir / f"{tag}_verify_grid.jpg")
            shutil.copy("outputs/step3_ws10_u123_afternoon_features_5fps.csv", feat_csv)
            print(f"[Step 2-3] {tag}: copied existing verified operator & features.")
            continue

        if not feat_csv.exists():
            frame_dets, saved_frames = run_tracking(
                video_path=vid_path,
                labels_df=df_lbl,
                model_path="yolo11s-pose.pt",
                tracker_cfg=Path("botsort_operator.yaml"),
                track_stride=1,
                conf=0.35,
                imgsz=640,
            )
            summary_df = summarize_tracks(frame_dets, len(df_lbl))
            summary_df.to_csv(out_dir / f"{tag}_track_summary.csv", index=False)
            selected_ids = select_operator_tracks(summary_df, frame_dets)
            op_df = extract_operator_table(df_lbl, frame_dets, selected_ids)
            op_df.to_csv(op_csv, index=False)
            save_verification_grid(
                df_lbl, frame_dets, saved_frames, selected_ids, out_dir / f"{tag}_verify_grid.jpg"
            )
            miss_pct = 100.0 * op_df["pose_missing"].mean()
            print(f"[Step 2] {tag}: selected IDs={sorted(selected_ids)}, missing={miss_pct:.1f}%")

            feat_df = build_pose_features(op_df)
            feat_df.to_csv(feat_csv, index=False)
            print(f"[Step 3] {tag}: saved {len(feat_df)} feature rows -> {feat_csv}")


if __name__ == "__main__":
    import sys
    main(step1_only="--step1-only" in sys.argv)
