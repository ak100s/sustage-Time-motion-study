"""Step 2: Track all people with YOLO-Pose + BoT-SORT, isolate the main operator, and verify visually."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def draw_pose_overlay(
    frame: np.ndarray,
    detections: list[dict],
    selected_ids: set[int],
    header_text: str,
) -> np.ndarray:
    """Draw tracked boxes/IDs and highlight selected operator skeleton."""
    vis = frame.copy()
    for det in detections:
        tid = det["track_id"]
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        is_sel = tid in selected_ids
        color = (0, 255, 0) if is_sel else (0, 200, 255)
        thickness = 3 if is_sel else 1
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(
            vis,
            f"ID {tid}" + (" [OP]" if is_sel else ""),
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7 if is_sel else 0.55,
            color,
            2,
        )
        if is_sel:
            kps = det["kps"]
            for i, j in COCO_SKELETON:
                if kps[i, 2] > 0.3 and kps[j, 2] > 0.3:
                    p1 = (int(round(kps[i, 0])), int(round(kps[i, 1])))
                    p2 = (int(round(kps[j, 0])), int(round(kps[j, 1])))
                    cv2.line(vis, p1, p2, (255, 255, 0), 2)
            for idx in range(len(kps)):
                if kps[idx, 2] > 0.3:
                    pt = (int(round(kps[idx, 0])), int(round(kps[idx, 1])))
                    cv2.circle(vis, pt, 3, (0, 0, 255), -1)

    cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (20, 20, 20), -1)
    cv2.putText(vis, header_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return vis


def run_tracking(
    video_path: Path,
    labels_df: pd.DataFrame,
    model_path: str,
    tracker_cfg: Path,
    track_stride: int,
    conf: float,
    imgsz: int,
) -> tuple[dict[int, list[dict]], dict[int, np.ndarray]]:
    """Run YOLO-Pose tracking over the annotated frame window and collect detections on sampled frames."""
    target_frames = set(labels_df["frame_idx"].astype(int).tolist())
    min_frame = int(labels_df["frame_idx"].min())
    max_frame = int(labels_df["frame_idx"].max())

    sample_step = int(np.gcd.reduce(np.diff(sorted(target_frames)))) if len(target_frames) > 1 else 1
    if sample_step % track_stride != 0:
        raise ValueError(f"track_stride ({track_stride}) must divide label frame step ({sample_step}).")

    model = YOLO(model_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, min_frame)

    frame_detections: dict[int, list[dict]] = {}
    vis_indices = set(
        labels_df["frame_idx"].iloc[np.linspace(0, len(labels_df) - 1, 6, dtype=int)].astype(int).tolist()
    )
    saved_frames: dict[int, np.ndarray] = {}

    total_to_read = max_frame - min_frame + 1
    for offset in range(total_to_read):
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx = min_frame + offset
        if offset % track_stride != 0:
            continue

        results = model.track(
            frame,
            persist=True,
            tracker=str(tracker_cfg),
            classes=[0],
            conf=conf,
            imgsz=imgsz,
            verbose=False,
        )

        if frame_idx not in target_frames:
            continue

        dets: list[dict] = []
        r0 = results[0]
        if r0.boxes is not None and r0.boxes.id is not None and r0.keypoints is not None:
            ids = r0.boxes.id.int().cpu().tolist()
            boxes = r0.boxes.xyxy.cpu().numpy()
            confs = r0.boxes.conf.cpu().numpy()
            kps_all = r0.keypoints.data.cpu().numpy()  # (N, 17, 3) -> x, y, conf
            for tid, box, bconf, kps in zip(ids, boxes, confs, kps_all):
                dets.append(
                    {
                        "track_id": int(tid),
                        "bbox": box.astype(float),
                        "conf": float(bconf),
                        "kps": kps.astype(float),
                    }
                )
        frame_detections[frame_idx] = dets
        if frame_idx in vis_indices:
            saved_frames[frame_idx] = frame.copy()

    cap.release()
    return frame_detections, saved_frames


def summarize_tracks(frame_detections: dict[int, list[dict]], total_target_frames: int) -> pd.DataFrame:
    """Rank candidate track IDs by persistence weighted by median bounding-box area."""
    per_track: dict[int, list[tuple[int, float, float, float]]] = {}
    for frame_idx, dets in frame_detections.items():
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            h = max(0.0, y2 - y1)
            area = max(0.0, (x2 - x1) * h)
            yc = 0.5 * (y1 + y2)
            per_track.setdefault(d["track_id"], []).append((frame_idx, h, area, yc))

    rows = []
    for tid, items in per_track.items():
        frames = [x[0] for x in items]
        heights = [x[1] for x in items]
        areas = [x[2] for x in items]
        ycs = [x[3] for x in items]
        n_frames = len(frames)
        med_area = float(np.median(areas))
        rows.append(
            {
                "track_id": tid,
                "frames_present": n_frames,
                "coverage_pct": round(100.0 * n_frames / max(1, total_target_frames), 2),
                "median_height_px": round(float(np.median(heights)), 1),
                "median_area_px": round(med_area, 1),
                "median_y_center": round(float(np.median(ycs)), 1),
                "first_frame": min(frames),
                "last_frame": max(frames),
                "score": round(n_frames * med_area, 1),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "track_id", "frames_present", "coverage_pct", "median_height_px",
                "median_area_px", "median_y_center", "first_frame", "last_frame", "score",
            ]
        )
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def select_operator_tracks(
    summary_df: pd.DataFrame,
    frame_detections: dict[int, list[dict]],
    min_frames: int = 10,
    area_ratio: float = 0.5,
    height_ratio: float = 0.65,
    max_overlap_ratio: float = 0.15,
) -> set[int]:
    """Auto-select the anchor foreground track plus sequential ID-switch continuations."""
    anchor = summary_df.iloc[0]
    anchor_area = float(anchor["median_area_px"])
    anchor_height = float(anchor["median_height_px"])

    track_frames: dict[int, set[int]] = {}
    for fidx, dets in frame_detections.items():
        for d in dets:
            track_frames.setdefault(d["track_id"], set()).add(fidx)

    selected = {int(anchor["track_id"])}
    occupied_frames = set(track_frames.get(int(anchor["track_id"]), set()))

    for row in summary_df.iloc[1:].itertuples(index=False):
        tid = int(row.track_id)
        if row.frames_present < min_frames:
            continue
        if row.median_area_px < area_ratio * anchor_area:
            continue
        if row.median_height_px < height_ratio * anchor_height:
            continue
        frames = track_frames.get(tid, set())
        overlap = len(frames & occupied_frames) / max(1, len(frames))
        if overlap <= max_overlap_ratio:
            selected.add(tid)
            occupied_frames |= frames

    return selected


def extract_operator_table(
    labels_df: pd.DataFrame,
    frame_detections: dict[int, list[dict]],
    selected_ids: set[int],
) -> pd.DataFrame:
    """Build per-frame operator bbox + 17-keypoint table, forward-filling missing poses."""
    records = []
    last_bbox: np.ndarray | None = None
    last_conf: float = 0.0
    last_kps: np.ndarray | None = None

    for row in labels_df.itertuples(index=False):
        fidx = int(row.frame_idx)
        cands = [d for d in frame_detections.get(fidx, []) if d["track_id"] in selected_ids]
        if cands:
            chosen = max(
                cands,
                key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]),
            )
            tid = chosen["track_id"]
            bbox = chosen["bbox"]
            bconf = chosen["conf"]
            kps = chosen["kps"]
            pose_missing = False
            last_bbox, last_conf, last_kps = bbox, bconf, kps
        else:
            tid = -1
            pose_missing = True
            if last_bbox is not None and last_kps is not None:
                bbox, bconf, kps = last_bbox, last_conf, last_kps
            else:
                bbox = np.zeros(4, dtype=float)
                bconf = 0.0
                kps = np.zeros((17, 3), dtype=float)

        rec = {
            "frame_idx": fidx,
            "timestamp_sec": row.timestamp_sec,
            "operation": row.operation,
            "activity_id": row.activity_id,
            "activity": row.activity,
            "is_gap": row.is_gap,
            "track_id": tid,
            "pose_missing": pose_missing,
            "bbox_x1": round(float(bbox[0]), 2),
            "bbox_y1": round(float(bbox[1]), 2),
            "bbox_x2": round(float(bbox[2]), 2),
            "bbox_y2": round(float(bbox[3]), 2),
            "bbox_conf": round(float(bconf), 4),
        }
        for k in range(17):
            rec[f"kp_{k}_x"] = round(float(kps[k, 0]), 2)
            rec[f"kp_{k}_y"] = round(float(kps[k, 1]), 2)
            rec[f"kp_{k}_conf"] = round(float(kps[k, 2]), 4)
        records.append(rec)

    return pd.DataFrame(records)


def save_verification_grid(
    labels_df: pd.DataFrame,
    frame_detections: dict[int, list[dict]],
    saved_frames: dict[int, np.ndarray],
    selected_ids: set[int],
    out_img: Path,
) -> None:
    """Save a 2x3 contact sheet overlaying all tracks and the selected operator pose."""
    tiles = []
    label_lookup = labels_df.set_index("frame_idx")
    for fidx in sorted(saved_frames.keys()):
        row = label_lookup.loc[fidx]
        dets = frame_detections.get(fidx, [])
        sel_in_frame = [d["track_id"] for d in dets if d["track_id"] in selected_ids]
        header = (
            f"t={row['timestamp_sec']:.1f}s | op={row['operation']} act={row['activity_id']} "
            f"| sel={sel_in_frame if sel_in_frame else 'MISSING'}"
        )
        vis = draw_pose_overlay(saved_frames[fidx], dets, selected_ids, header)
        tiles.append(cv2.resize(vis, (640, 360)))

    while len(tiles) % 2 != 0:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    grid = np.vstack(rows)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), grid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Track operator with YOLO-Pose + BoT-SORT.")
    parser.add_argument(
        "--video",
        type=Path,
        default=Path(
            r"C:\Code Files\Video_Analytics\sustAGE Actions+Postures videos"
            r"\sustAGE_Station10_User123\1.May24_User_123_WS10_afternoon_cycles_L_view.avi"
        ),
    )
    parser.add_argument("--labels", type=Path, default=Path("outputs/step1_ws10_u123_afternoon_labels_5fps.csv"))
    parser.add_argument("--model", type=str, default="yolo11s-pose.pt")
    parser.add_argument("--tracker", type=Path, default=Path("botsort_operator.yaml"))
    parser.add_argument("--track-stride", type=int, default=1, help="1=30FPS tracking, 2=15FPS tracking")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--track-ids", type=int, nargs="*", default=None, help="Manual override track ID(s)")
    parser.add_argument("--no-stitch", action="store_true", help="Disable auto-stitching sequential foreground IDs")
    parser.add_argument("--reuse-cache", action="store_true", help="Load cached detections instead of re-running YOLO")
    parser.add_argument("--cache-path", type=Path, default=Path("outputs/step2_raw_detections.pkl"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/step2_ws10_u123_afternoon_operator_5fps.csv"))
    parser.add_argument("--out-summary", type=Path, default=Path("outputs/step2_track_summary.csv"))
    parser.add_argument("--out-grid", type=Path, default=Path("outputs/step2_verify_grid.jpg"))
    args = parser.parse_args()

    labels_df = pd.read_csv(args.labels)
    if args.reuse_cache and args.cache_path.exists():
        with open(args.cache_path, "rb") as f:
            cached = pickle.load(f)
        frame_detections = cached["frame_detections"]
        saved_frames = cached["saved_frames"]
    else:
        frame_detections, saved_frames = run_tracking(
            video_path=args.video,
            labels_df=labels_df,
            model_path=args.model,
            tracker_cfg=args.tracker,
            track_stride=args.track_stride,
            conf=args.conf,
            imgsz=args.imgsz,
        )
        args.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(args.cache_path, "wb") as f:
            pickle.dump({"frame_detections": frame_detections, "saved_frames": saved_frames}, f)

    summary_df = summarize_tracks(frame_detections, len(labels_df))
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.out_summary, index=False)

    if summary_df.empty:
        raise RuntimeError("No person tracks detected in the target window.")

    if args.track_ids:
        selected_ids = set(args.track_ids)
        selection_mode = "manual"
    elif args.no_stitch:
        selected_ids = {int(summary_df.iloc[0]["track_id"])}
        selection_mode = "auto-single (top frames * median_area)"
    else:
        selected_ids = select_operator_tracks(summary_df, frame_detections)
        selection_mode = "auto-stitched (foreground sequential tracks)"

    op_df = extract_operator_table(labels_df, frame_detections, selected_ids)
    op_df.to_csv(args.out_csv, index=False)
    save_verification_grid(labels_df, frame_detections, saved_frames, selected_ids, args.out_grid)

    missing_cnt = int(op_df["pose_missing"].sum())
    print(f"Selected track ID(s) [{selection_mode}]: {sorted(selected_ids)}")
    print(f"Saved operator table ({len(op_df)} frames) to {args.out_csv}")
    print(f"Missing/forward-filled pose frames: {missing_cnt} ({100*missing_cnt/len(op_df):.1f}%)")
    print(f"Saved track summary to {args.out_summary}")
    print(f"Saved visual verification grid to {args.out_grid}")
    print("\nTop 10 candidate tracks:")
    print(summary_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
