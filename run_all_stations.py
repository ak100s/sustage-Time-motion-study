"""Batch Steps 1-3B runner across all stations (WS10, WS20, WS30) and users."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoImageProcessor, VideoMAEModel

from step1_build_labels import build_frame_label_table
from step2_track_operator import (
    extract_operator_table,
    run_tracking,
    save_verification_grid,
    select_operator_tracks,
    summarize_tracks,
)
from step3_build_features import build_pose_features
from step3b_extract_videomae import extract_for_cycle

STATION_SESSIONS = {
    "ws20": [
        (
            "ws20_u124_afternoon",
            "U124",
            Path(r"sustAGE_Station20_User124\1.SN24760-HD720_26_05_2021_15_22_05_L_view.avi"),
            Path(r"sustAGE_Station20_User124\1.MURI_SustAGE_Station20_124 AFTERNOON.xlsx"),
        ),
        (
            "ws20_u124_morning",
            "U124",
            Path(r"sustAGE_Station20_User124\2.SN24760-HD720_26_05_2021_09_49_44_L_view.avi"),
            Path(r"sustAGE_Station20_User124\2.MURI_SustAGE_Station20_124 MORNING.xlsx"),
        ),
        (
            "ws20_u127_afternoon",
            "U127",
            Path(r"sustAGE_Station20_User127\1.User_127_May14_WS20_afternoon_cycle_2_outer_camera_L_view.avi"),
            Path(r"sustAGE_Station20_User127\1.MURI_SustAGE_Station20_127 AFTERNOON.xlsx"),
        ),
        (
            "ws20_u127_morning",
            "U127",
            Path(r"sustAGE_Station20_User127\2.User_127_May14_WS20_morning_cycle_outer_camera_L_view.avi"),
            Path(r"sustAGE_Station20_User127\2.MURI_SustAGE_Station20_127 MORNING.xlsx"),
        ),
    ],
    "ws30": [
        (
            "ws30_u124_afternoon",
            "U124",
            Path(r"sustAGE_Station30_User124\1.May21_User_124_WS30_afternoon_cycles_L_view.avi"),
            Path(r"sustAGE_Station30_User124\1.MURI_SustAGE_Stazione30_CRF_U_124_afternoon_en.xlsx"),
        ),
        (
            "ws30_u124_morning",
            "U124",
            Path(r"sustAGE_Station30_User124\2.May21_User_124_WS30_morning_cycles_L_view.avi"),
            Path(r"sustAGE_Station30_User124\2.MURI_SustAGE_Stazione30_CRF_U_124_morning.xlsx"),
        ),
        (
            "ws30_u127_afternoon",
            "U127",
            Path(r"sustAGE_Station30_User127\1.User_127_May17_WS30_afternoon_cycles_L_view.avi"),
            Path(r"sustAGE_Station30_User127\1.MURI_SustAGE_Stazione30_CRF_user127_afternoon.xlsx"),
        ),
    ],
}


def main(step1_only: bool = False, with_videomae: bool = True) -> None:
    for station, items in STATION_SESSIONS.items():
        out_dir = Path(f"outputs/{station}")
        out_dir.mkdir(parents=True, exist_ok=True)
        for tag, worker, vid_path, xlsx_path in items:
            lbl_csv = out_dir / f"{tag}_step1_labels.csv"
            df_lbl = build_frame_label_table(
                vid_path,
                xlsx_path,
                sample_fps=5.0,
                buffer_sec=10.0,
                idle_gap_sec=20.0,
                map_op80_to_after=False,
            )
            df_lbl.to_csv(lbl_csv, index=False)
            t0, t1 = df_lbl["timestamp_sec"].min(), df_lbl["timestamp_sec"].max()
            counts = dict(df_lbl["operation"].value_counts().sort_index())
            print(f"[{station.upper()} Step 1] {tag} ({worker}): {len(df_lbl)} frames ({t0:.1f}->{t1:.1f}s) | {counts}")

            if step1_only:
                continue

            op_csv = out_dir / f"{tag}_step2_operator.csv"
            feat_csv = out_dir / f"{tag}_step3_features.csv"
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
                print(f"[{station.upper()} Step 2] {tag}: IDs={sorted(selected_ids)}, missing={miss_pct:.1f}%")

                feat_df = build_pose_features(op_df)
                feat_df.to_csv(feat_csv, index=False)
                print(f"[{station.upper()} Step 3] {tag}: saved {len(feat_df)} rows -> {feat_csv}")

    if not step1_only and with_videomae:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_id = "MCG-NJU/videomae-base-finetuned-kinetics"
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = VideoMAEModel.from_pretrained(model_id).to(device)
        for station, items in STATION_SESSIONS.items():
            out_dir = Path(f"outputs/{station}")
            for tag, _, vid_path, _ in items:
                op_csv = out_dir / f"{tag}_step2_operator.csv"
                out_npy = out_dir / f"{tag}_videomae_768.npy"
                if out_npy.exists():
                    continue
                extract_for_cycle(
                    tag=tag,
                    vid_path=vid_path,
                    op_csv=op_csv,
                    out_npy=out_npy,
                    processor=processor,
                    model=model,
                    device=device,
                    clip_stride=5,
                    batch_size=8,
                )


if __name__ == "__main__":
    main(step1_only="--step1-only" in sys.argv, with_videomae="--no-vmae" not in sys.argv)
