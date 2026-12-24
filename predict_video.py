"""End-to-end inference on a new video using a trained station checkpoint (Steps 2 -> 7)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoImageProcessor, VideoMAEModel

from step2_track_operator import (
    extract_operator_table,
    run_tracking,
    select_operator_tracks,
    summarize_tracks,
)
from step1_build_labels import get_video_metadata
from step3_build_features import build_pose_features
from step3b_extract_videomae import extract_for_cycle
from step4a_mstcn_pipeline import MultiStageModel
from step4b_dtw import run_dtw_prediction
from step5_cleanup_predictions import median_filter_probs, merge_short_segments, viterbi_station_order
from step6_read_timings import extract_timings_and_flags
from step7_check_and_overlay import render_overlay_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trained station model on any video.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="e.g. models/ws10_final_model.pt")
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--end-sec", type=float, default=None)
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--method", choices=["mstcn", "dtw"], default="mstcn")
    parser.add_argument("--ref-csv", type=Path, default=None, help="Optional reference CSV if --method dtw")
    parser.add_argument("--track-ids", type=int, nargs="*", default=None)
    parser.add_argument("--reuse-cached", action="store_true", help="Reuse cached operator CSV & VideoMAE npy in out-dir")
    parser.add_argument("--render-overlay", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/inference"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    tag = args.video.stem
    op_csv = args.out_dir / f"{tag}_operator.csv"

    if args.reuse_cached and op_csv.exists():
        op_df = pd.read_csv(op_csv)
    else:
        fps, total_frames = get_video_metadata(args.video)
        dur = total_frames / fps
        t0 = max(0.0, args.start_sec)
        t1 = dur if args.end_sec is None else min(dur, args.end_sec)
        stride = max(1, round(fps / args.sample_fps))
        f0 = int(round(t0 * fps))
        f1 = min(total_frames - 1, int(round(t1 * fps)))
        frames = list(range(f0, f1 + 1, stride))

        dummy_labels = pd.DataFrame(
            {
                "frame_idx": frames,
                "timestamp_sec": [round(f / fps, 3) for f in frames],
                "operation": "unknown",
                "activity_id": "unknown",
                "activity": "unknown",
                "excel_row": None,
                "is_gap": False,
            }
        )

        frame_dets, _ = run_tracking(
            video_path=args.video,
            labels_df=dummy_labels,
            model_path="yolo11s-pose.pt",
            tracker_cfg=Path("botsort_operator.yaml"),
            track_stride=1,
            conf=0.35,
            imgsz=640,
        )
        summary_df = summarize_tracks(frame_dets, len(dummy_labels))
        selected_ids = set(args.track_ids) if args.track_ids else select_operator_tracks(summary_df, frame_dets)
        op_df = extract_operator_table(dummy_labels, frame_dets, selected_ids)
        op_df.to_csv(op_csv, index=False)

    feat_df = build_pose_features(op_df)
    X = feat_df[ckpt["pose_cols"]].to_numpy(dtype=np.float32)

    if ckpt["use_videomae"]:
        v_npy = args.out_dir / f"{tag}_videomae_768.npy"
        if not (args.reuse_cached and v_npy.exists()):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            processor = AutoImageProcessor.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics")
            vmae_model = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics").to(device)
            extract_for_cycle(tag, args.video, op_csv, v_npy, processor, vmae_model, device)
        v_raw = np.load(v_npy).astype(np.float32)[: len(X)]
        vb = ckpt["vmae_bundle"]
        v_proj = (((v_raw - vb["v_mean"]) / vb["v_std"]) @ vb["proj"]).astype(np.float32)
        X = np.concatenate([X, v_proj], axis=1)

    classes = ckpt["classes"]
    if args.method == "dtw":
        if args.ref_csv is None:
            raise ValueError("--ref-csv is required when using --method dtw")
        ref_df = pd.read_csv(args.ref_csv)
        _, probs = run_dtw_prediction(ref_df, feat_df, ckpt["pose_cols"], classes)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = MultiStageModel(
            num_stages=ckpt["num_stages"],
            num_layers=ckpt["num_layers"],
            num_f_maps=ckpt["num_f_maps"],
            dim=len(ckpt["feat_cols"]),
            num_classes=len(classes),
            dropout=ckpt["dropout"],
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        X_norm = (X - ckpt["mean"]) / ckpt["std"]
        xt = torch.tensor(X_norm.T, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            logits = model(xt)[-1].squeeze(0).cpu().numpy().T
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs = (probs / probs.sum(axis=1, keepdims=True)).astype(np.float32)

    probs_med = median_filter_probs(probs, kernel=5)
    vit = viterbi_station_order(
        probs_med,
        classes=classes,
        ordered_active=ckpt["ordered_active"],
        allow_skip=True,
        allow_repeat=ckpt["allow_repeat"],
    )
    clean_pred, _ = merge_short_segments(
        vit, probs=probs_med, classes=classes, min_frames_by_op=ckpt["min_frames_by_op"], ratio=0.5
    )

    cls_to_idx = {c: i for i, c in enumerate(classes)}
    clean_df = feat_df[["frame_idx", "timestamp_sec", "operation", "activity_id"]].copy()
    clean_df["pred_clean"] = clean_pred
    clean_df["pred_conf"] = [round(float(probs[t, cls_to_idx[str(clean_pred[t])]]), 4) for t in range(len(clean_df))]
    clean_df.to_csv(args.out_dir / f"{tag}_preds.csv", index=False)

    seg_df, tot_df, summary = extract_timings_and_flags(clean_df, ckpt["ordered_active"])
    seg_df.to_csv(args.out_dir / f"{tag}_segments.csv", index=False)
    tot_df.to_csv(args.out_dir / f"{tag}_op_totals.csv", index=False)
    (args.out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Operation Totals ===")
    print(tot_df.to_string(index=False))
    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))

    if args.render_overlay:
        render_overlay_video(
            args.video,
            clean_df,
            op_df,
            summary,
            args.out_dir / f"{tag}_overlay.mp4",
            args.out_dir / f"{tag}_preview.jpg",
            show_gt=False,
        )


if __name__ == "__main__":
    main()
