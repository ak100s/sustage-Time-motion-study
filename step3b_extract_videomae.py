"""Step 3B: Extract 768-D Kinetics VideoMAE embeddings around the tracked operator box."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from transformers import AutoImageProcessor, VideoMAEModel

from run_ws10_batch import WS10_CYCLES


def compute_expanded_square_crop(
    bboxes: np.ndarray,
    missing: np.ndarray,
    img_w: int,
    img_h: int,
    fallback_box: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Compute a stable expanded square crop around the operator across a 16-frame window."""
    valid = bboxes[~missing]
    valid = valid[(valid[:, 2] > valid[:, 0]) & (valid[:, 3] > valid[:, 1])]
    if len(valid) == 0:
        return fallback_box

    x1 = float(np.percentile(valid[:, 0], 10))
    y1 = float(np.percentile(valid[:, 1], 10))
    x2 = float(np.percentile(valid[:, 2], 90))
    y2 = float(np.percentile(valid[:, 3], 90))
    bw = x2 - x1
    bh = y2 - y1
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    # Expand generously so the door panel and tool in front of the operator remain visible
    side = max(bw * 1.65, bh * 1.15, 224.0)
    half = 0.5 * side
    nx1 = int(round(max(0.0, min(img_w - side, cx - half))))
    ny1 = int(round(max(0.0, min(img_h - side, cy - half))))
    nx2 = int(round(min(float(img_w), nx1 + side)))
    ny2 = int(round(min(float(img_h), ny1 + side)))
    return (nx1, ny1, nx2, ny2)


def read_sampled_frames(video_path: Path, frame_indices: list[int]) -> tuple[list[np.ndarray], int, int]:
    """Read exact sampled frames in a single forward pass."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    target_set = set(frame_indices)
    min_f = min(frame_indices)
    max_f = max(frame_indices)
    cap.set(cv2.CAP_PROP_POS_FRAMES, min_f)

    frames_by_idx: dict[int, np.ndarray] = {}
    for fidx in range(min_f, max_f + 1):
        ret, frame = cap.read()
        if not ret:
            break
        if fidx in target_set:
            frames_by_idx[fidx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()

    last_valid = np.zeros((h, w, 3), dtype=np.uint8)
    out = []
    for fidx in frame_indices:
        if fidx in frames_by_idx:
            last_valid = frames_by_idx[fidx]
        out.append(last_valid)
    return out, w, h


def extract_for_cycle(
    tag: str,
    vid_path: Path,
    op_csv: Path,
    out_npy: Path,
    processor: AutoImageProcessor,
    model: VideoMAEModel,
    device: torch.device,
    clip_stride: int = 5,
    batch_size: int = 8,
) -> None:
    df = pd.read_csv(op_csv)
    frame_indices = df["frame_idx"].astype(int).tolist()
    bboxes = df[["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(dtype=float)
    missing = df["pose_missing"].to_numpy(dtype=bool)

    frames, w, h = read_sampled_frames(vid_path, frame_indices)
    t_len = len(frames)

    # Center square fallback when operator is absent
    side0 = min(w, h)
    fallback_box = ((w - side0) // 2, (h - side0) // 2, (w + side0) // 2, (h + side0) // 2)

    centers = list(range(0, t_len, clip_stride))
    if centers[-1] != t_len - 1:
        centers.append(t_len - 1)

    clips: list[list[np.ndarray]] = []
    last_box = fallback_box
    for c in centers:
        idxs = [int(np.clip(c + off, 0, t_len - 1)) for off in range(-8, 8)]
        win_boxes = bboxes[idxs]
        win_miss = missing[idxs]
        crop = compute_expanded_square_crop(win_boxes, win_miss, w, h, last_box)
        last_box = crop
        x1, y1, x2, y2 = crop
        clip_imgs = [cv2.resize(frames[i][y1:y2, x1:x2], (224, 224)) for i in idxs]
        clips.append(clip_imgs)

    center_embs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(clips), batch_size):
            batch_clips = clips[i : i + batch_size]
            inputs = processor(batch_clips, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(pixel_values=pixel_values)
                emb = outputs.last_hidden_state.mean(dim=1)  # (B, 768)
            center_embs.append(emb.float().cpu().numpy())

    center_mat = np.concatenate(center_embs, axis=0)  # (len(centers), 768)
    # Linearly interpolate back to every 5 FPS frame
    full_embs = np.empty((t_len, center_mat.shape[1]), dtype=np.float32)
    c_arr = np.array(centers, dtype=float)
    t_arr = np.arange(t_len, dtype=float)
    for d in range(center_mat.shape[1]):
        full_embs[:, d] = np.interp(t_arr, c_arr, center_mat[:, d])

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, full_embs)
    print(f"[VideoMAE] {tag}: extracted {len(centers)} clips -> {full_embs.shape} saved to {out_npy}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 768-D VideoMAE embeddings for WS10 cycles.")
    parser.add_argument("--model-id", type=str, default="MCG-NJU/videomae-base-finetuned-kinetics")
    parser.add_argument("--clip-stride", type=int, default=5, help="Extract 16-frame clip every N 5-FPS frames (5=1.0s)")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model_id} on {device}...")
    processor = AutoImageProcessor.from_pretrained(args.model_id)
    model = VideoMAEModel.from_pretrained(args.model_id).to(device)

    for tag, _, vid_path, _ in WS10_CYCLES:
        op_csv = Path(f"outputs/ws10/{tag}_step2_operator.csv")
        out_npy = Path(f"outputs/ws10/{tag}_videomae_768.npy")
        if out_npy.exists():
            print(f"[VideoMAE] {tag}: already exists ({out_npy}), skipping.")
            continue
        extract_for_cycle(
            tag=tag,
            vid_path=vid_path,
            op_csv=op_csv,
            out_npy=out_npy,
            processor=processor,
            model=model,
            device=device,
            clip_stride=args.clip_stride,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
