"""Step 3: Build conveyor-invariant pose, velocity, ergonomic, and reliability features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COCO_KP_NAMES = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_hip", "r_hip",
    "l_knee", "r_knee", "l_ankle", "r_ankle",
]


def find_missing_streaks(missing_mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start_idx, end_idx_exclusive) for contiguous True runs."""
    streaks: list[tuple[int, int]] = []
    n = len(missing_mask)
    i = 0
    while i < n:
        if missing_mask[i]:
            j = i
            while j < n and missing_mask[j]:
                j += 1
            streaks.append((i, j))
            i = j
        else:
            i += 1
    return streaks


def cosine_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Cosine of angle ABC from 2D points a, b, c."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))


def build_pose_features(
    df: pd.DataFrame,
    conf_thresh: float = 0.3,
    max_short_missing_frames: int = 5,
    vel_clip: float = 3.0,
) -> pd.DataFrame:
    """Convert raw operator bboxes and 17 COCO keypoints into normalized pose features."""
    n = len(df)
    kps = np.zeros((n, 17, 3), dtype=float)
    for k in range(17):
        kps[:, k, 0] = df[f"kp_{k}_x"].to_numpy(dtype=float)
        kps[:, k, 1] = df[f"kp_{k}_y"].to_numpy(dtype=float)
        kps[:, k, 2] = df[f"kp_{k}_conf"].to_numpy(dtype=float)

    bboxes = df[["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(dtype=float)
    raw_missing = df["pose_missing"].to_numpy(dtype=bool)
    long_missing = np.zeros(n, dtype=bool)

    # Interpolate short <=1s missing streaks; mark >1s streaks as long_missing.
    for s, e in find_missing_streaks(raw_missing):
        if (e - s) <= max_short_missing_frames and s > 0 and e < n:
            for t in range(s, e):
                alpha = (t - s + 1) / (e - s + 1)
                kps[t] = (1.0 - alpha) * kps[s - 1] + alpha * kps[e]
                bboxes[t] = (1.0 - alpha) * bboxes[s - 1] + alpha * bboxes[e]
        elif (e - s) > max_short_missing_frames:
            long_missing[s:e] = True

    # Compute hip center, shoulder center, and stable body scale per frame.
    hip_xy = np.zeros((n, 2), dtype=float)
    sh_xy = np.zeros((n, 2), dtype=float)
    raw_scale = np.full(n, np.nan, dtype=float)

    last_hip = np.array([0.0, 0.0], dtype=float)
    last_sh = np.array([0.0, 0.0], dtype=float)
    last_scale = 75.0

    for t in range(n):
        bbox_w = max(0.0, bboxes[t, 2] - bboxes[t, 0])
        bbox_h = max(0.0, bboxes[t, 3] - bboxes[t, 1])

        lh_ok = kps[t, 11, 2] >= conf_thresh
        rh_ok = kps[t, 12, 2] >= conf_thresh
        if lh_ok and rh_ok:
            hx, hy = 0.5 * (kps[t, 11, :2] + kps[t, 12, :2])
            hip_from_kp = True
        elif lh_ok:
            hx, hy = kps[t, 11, :2]
            hip_from_kp = True
        elif rh_ok:
            hx, hy = kps[t, 12, :2]
            hip_from_kp = True
        elif bbox_h > 0 and not long_missing[t]:
            hx = 0.5 * (bboxes[t, 0] + bboxes[t, 2])
            hy = bboxes[t, 1] + 0.55 * bbox_h
            hip_from_kp = False
        else:
            hx, hy = last_hip
            hip_from_kp = False

        ls_ok = kps[t, 5, 2] >= conf_thresh
        rs_ok = kps[t, 6, 2] >= conf_thresh
        if ls_ok and rs_ok:
            sx, sy = 0.5 * (kps[t, 5, :2] + kps[t, 6, :2])
            sh_from_kp = True
        elif ls_ok:
            sx, sy = kps[t, 5, :2]
            sh_from_kp = True
        elif rs_ok:
            sx, sy = kps[t, 6, :2]
            sh_from_kp = True
        elif bbox_h > 0 and not long_missing[t]:
            sx, sy = hx, hy - 0.28 * bbox_h
            sh_from_kp = False
        else:
            sx, sy = last_sh
            sh_from_kp = False

        sh_w = float(np.hypot(kps[t, 5, 0] - kps[t, 6, 0], kps[t, 5, 1] - kps[t, 6, 1])) if (ls_ok and rs_ok) else 0.0
        torso_len = float(np.hypot(sx - hx, sy - hy)) if (hip_from_kp and sh_from_kp) else 0.0

        sc = max(sh_w, 0.5 * torso_len)
        if sc <= 1.0 and bbox_h > 0 and not long_missing[t]:
            sc = 0.22 * bbox_h
        if sc <= 1.0:
            sc = last_scale

        sc = float(np.clip(sc, 25.0, 250.0))
        hip_xy[t] = (hx, hy)
        sh_xy[t] = (sx, sy)
        if not long_missing[t]:
            raw_scale[t] = sc
            last_hip = hip_xy[t]
            last_sh = sh_xy[t]
            last_scale = sc

    # Smooth valid scale values to avoid profile-view scale jitter injecting velocity noise.
    scale_series = pd.Series(raw_scale)
    valid_mask = ~scale_series.isna()
    smoothed_scale = scale_series.copy()
    if valid_mask.any():
        smoothed_scale[valid_mask] = (
            scale_series[valid_mask].rolling(window=5, center=True, min_periods=1).median()
        )
        smoothed_scale = smoothed_scale.ffill().bfill()
    else:
        smoothed_scale[:] = 75.0
    scale = smoothed_scale.to_numpy(dtype=float)

    # Normalize joints relative to hip_xy and scale; reuse previous normalized joint if low confidence.
    norm_xy = np.zeros((n, 17, 2), dtype=float)
    eff_conf = np.zeros((n, 17), dtype=float)
    prev_norm_xy = np.zeros((17, 2), dtype=float)

    for t in range(n):
        if long_missing[t]:
            norm_xy[t] = prev_norm_xy
            eff_conf[t] = 0.0
            continue
        for k in range(17):
            c = float(kps[t, k, 2])
            if c >= conf_thresh:
                nx = (kps[t, k, 0] - hip_xy[t, 0]) / scale[t]
                ny = (kps[t, k, 1] - hip_xy[t, 1]) / scale[t]
                norm_xy[t, k] = (nx, ny)
                eff_conf[t, k] = min(1.0, c)
                prev_norm_xy[k] = norm_xy[t, k]
            else:
                norm_xy[t, k] = prev_norm_xy[k]
                eff_conf[t, k] = 0.0

    # Velocities in normalized body coordinates + conveyor-invariant hip translation speed.
    vel_xy = np.zeros((n, 17, 2), dtype=float)
    hip_vel = np.zeros((n, 3), dtype=float)  # vx, vy, speed
    for t in range(1, n):
        if long_missing[t] or long_missing[t - 1]:
            continue
        v = np.clip(norm_xy[t] - norm_xy[t - 1], -vel_clip, vel_clip)
        vel_xy[t] = v
        hvx = float(np.clip((hip_xy[t, 0] - hip_xy[t - 1, 0]) / scale[t], -vel_clip, vel_clip))
        hvy = float(np.clip((hip_xy[t, 1] - hip_xy[t - 1, 1]) / scale[t], -vel_clip, vel_clip))
        hip_vel[t] = (hvx, hvy, float(np.hypot(hvx, hvy)))

    # Ergonomic angles & relative distances.
    ergo = np.zeros((n, 10), dtype=float)
    for t in range(n):
        mid_sh_n = 0.5 * (norm_xy[t, 5] + norm_xy[t, 6])
        mid_hip_n = 0.5 * (norm_xy[t, 11] + norm_xy[t, 12])
        torso_vec = mid_sh_n - mid_hip_n  # upright points in negative y
        t_norm = float(np.linalg.norm(torso_vec))
        if t_norm > 1e-6:
            torso_sin = float(torso_vec[0] / t_norm)
            torso_cos = float(-torso_vec[1] / t_norm)
        else:
            torso_sin, torso_cos = 0.0, 1.0

        l_wri_elev = float(mid_sh_n[1] - norm_xy[t, 9, 1])
        r_wri_elev = float(mid_sh_n[1] - norm_xy[t, 10, 1])
        l_elb_elev = float(mid_sh_n[1] - norm_xy[t, 7, 1])
        r_elb_elev = float(mid_sh_n[1] - norm_xy[t, 8, 1])
        l_elb_cos = cosine_angle(norm_xy[t, 5], norm_xy[t, 7], norm_xy[t, 9])
        r_elb_cos = cosine_angle(norm_xy[t, 6], norm_xy[t, 8], norm_xy[t, 10])
        wrist_dist = float(np.linalg.norm(norm_xy[t, 9] - norm_xy[t, 10]))
        hand_reach_max = float(
            max(
                np.linalg.norm(norm_xy[t, 9] - norm_xy[t, 5]),
                np.linalg.norm(norm_xy[t, 10] - norm_xy[t, 6]),
            )
        )
        ergo[t] = [
            torso_sin, torso_cos,
            l_wri_elev, r_wri_elev,
            l_elb_elev, r_elb_elev,
            l_elb_cos, r_elb_cos,
            wrist_dist, hand_reach_max,
        ]

    # Assemble clean DataFrame.
    out = df[["frame_idx", "timestamp_sec", "operation", "activity_id", "activity", "is_gap"]].copy()
    feat_cols: dict[str, np.ndarray] = {}

    for k, name in enumerate(COCO_KP_NAMES):
        feat_cols[f"n_{name}_x"] = np.round(norm_xy[:, k, 0], 5)
        feat_cols[f"n_{name}_y"] = np.round(norm_xy[:, k, 1], 5)
    for k, name in enumerate(COCO_KP_NAMES):
        feat_cols[f"conf_{name}"] = np.round(eff_conf[:, k], 4)
    for k, name in enumerate(COCO_KP_NAMES):
        feat_cols[f"v_{name}_x"] = np.round(vel_xy[:, k, 0], 5)
        feat_cols[f"v_{name}_y"] = np.round(vel_xy[:, k, 1], 5)

    feat_cols["hip_vx"] = np.round(hip_vel[:, 0], 5)
    feat_cols["hip_vy"] = np.round(hip_vel[:, 1], 5)
    feat_cols["hip_speed"] = np.round(hip_vel[:, 2], 5)

    ergo_names = [
        "torso_lean_sin", "torso_lean_cos",
        "l_wrist_elev", "r_wrist_elev",
        "l_elbow_elev", "r_elbow_elev",
        "l_elbow_cos", "r_elbow_cos",
        "wrist_dist", "hand_reach_max",
    ]
    for idx, ename in enumerate(ergo_names):
        feat_cols[ename] = np.round(ergo[:, idx], 5)

    feat_cols["pose_missing_flag"] = raw_missing.astype(int)
    feat_cols["long_missing_flag"] = long_missing.astype(int)

    feat_df = pd.DataFrame(feat_cols)
    return pd.concat([out.reset_index(drop=True), feat_df], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Build normalized pose & motion features.")
    parser.add_argument("--in-csv", type=Path, default=Path("outputs/step2_ws10_u123_afternoon_operator_5fps.csv"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/step3_ws10_u123_afternoon_features_5fps.csv"))
    parser.add_argument("--conf-thresh", type=float, default=0.3)
    parser.add_argument("--max-short-gap", type=int, default=5, help="Max missing frames to interpolate (~1s at 5fps)")
    args = parser.parse_args()

    df = pd.read_csv(args.in_csv)
    feat_df = build_pose_features(
        df,
        conf_thresh=args.conf_thresh,
        max_short_missing_frames=args.max_short_gap,
    )
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(args.out_csv, index=False)

    meta_cols = {"frame_idx", "timestamp_sec", "operation", "activity_id", "activity", "is_gap"}
    feature_cols = [c for c in feat_df.columns if c not in meta_cols]
    n_nan = int(feat_df[feature_cols].isna().sum().sum())
    n_inf = int(np.isinf(feat_df[feature_cols].to_numpy(dtype=float)).sum())

    print(f"Saved {len(feat_df)} rows x {len(feature_cols)} features to {args.out_csv}")
    print(f"NaN count: {n_nan}, Inf count: {n_inf}")
    print(f"pose_missing_flag=1: {int(feat_df['pose_missing_flag'].sum())}, long_missing_flag=1: {int(feat_df['long_missing_flag'].sum())}")
    print("\nFrames per operation target class:")
    print(feat_df["operation"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
