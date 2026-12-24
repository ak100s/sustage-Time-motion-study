"""Step 4B: Subsequence DTW (primary method for <5 cycles) + MS-TCN inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from step4a_mstcn_pipeline import (
    CANONICAL_OP_ORDER,
    META_COLS,
    MultiStageModel,
    align_features_and_labels,
)


def subsequence_dtw(ref: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Align reference sequence ref (M, D) as a subsequence inside target (T, D).

    Row 0 has zero start penalty so ref can start at any target index t_start,
    and the minimum of the last row M-1 picks t_end.
    Returns (path_ref_idx, path_tgt_idx, frame_costs) along the optimal warping path.
    """
    m, d = ref.shape
    t_len = target.shape[0]
    # Euclidean distance per pair (M, T) normalized by sqrt(D)
    ref_sq = np.sum(ref * ref, axis=1, keepdims=True)
    tgt_sq = np.sum(target * target, axis=1, keepdims=True).T
    dist = np.sqrt(np.maximum(ref_sq + tgt_sq - 2.0 * (ref @ target.T), 0.0) / max(1, d))

    dp = np.full((m, t_len), np.inf, dtype=np.float64)
    # 0 = diag (i-1, j-1), 1 = jump2_i (i-2, j-1), 2 = horiz (i, j-1)
    bp = np.zeros((m, t_len), dtype=np.int8)

    dp[0, :] = dist[0, :]
    bp[0, :] = -1
    if m > 1:
        dp[1, 0] = dp[0, 0] + dist[1, 0]
        bp[1, 0] = 0
        for j in range(1, t_len):
            c_diag = dp[0, j - 1] + dist[1, j]
            c_horiz = dp[1, j - 1] + dist[1, j]
            if c_diag <= c_horiz:
                dp[1, j] = c_diag
                bp[1, j] = 0
            else:
                dp[1, j] = c_horiz
                bp[1, j] = 2

    for i in range(2, m):
        d_row = dist[i]
        d_prev = dist[i - 1]
        r1 = dp[i - 1]
        r2 = dp[i - 2]
        cur_row = dp[i]
        bp_row = bp[i]
        for j in range(1, t_len):
            c_diag = r1[j - 1] + d_row[j]
            # 2:1 compression must pay for BOTH skipped and current reference frames (plus small penalty)
            c_jump = r2[j - 1] + d_prev[j - 1] + d_row[j] + 0.15
            c_horiz = cur_row[j - 1] + d_row[j] + 0.05
            if c_diag <= c_jump and c_diag <= c_horiz:
                cur_row[j] = c_diag
                bp_row[j] = 0
            elif c_jump <= c_horiz:
                cur_row[j] = c_jump
                bp_row[j] = 1
            else:
                cur_row[j] = c_horiz
                bp_row[j] = 2

    j_end = int(np.argmin(dp[m - 1]))
    i, j = m - 1, j_end
    path_i: list[int] = []
    path_j: list[int] = []
    costs: list[float] = []
    while i >= 0 and j >= 0:
        path_i.append(i)
        path_j.append(j)
        costs.append(float(dist[i, j]))
        step = bp[i, j]
        if i == 0 or step == -1:
            break
        if step == 0:
            i -= 1
            j -= 1
        elif step == 1:
            path_i.append(i - 1)
            path_j.append(j)
            costs.append(float(dist[i - 1, j]))
            i -= 2
            j -= 1
        else:
            j -= 1

    path_i.reverse()
    path_j.reverse()
    costs.reverse()
    return np.array(path_i, dtype=int), np.array(path_j, dtype=int), np.array(costs, dtype=float)


def run_dtw_prediction(
    ref_df: pd.DataFrame,
    tgt_df: pd.DataFrame,
    feat_cols: list[str],
    classes: list[str],
    temperature: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict frame-level operations and soft probabilities on tgt_df via Subsequence DTW."""
    ref_X_all = ref_df[feat_cols].to_numpy(dtype=np.float32)
    ref_ops_all = ref_df["operation"].astype(str).to_numpy()
    mean = ref_X_all.mean(axis=0, keepdims=True)
    std = np.where(ref_X_all.std(axis=0, keepdims=True) < 1e-5, 1.0, ref_X_all.std(axis=0, keepdims=True))

    # Active reference template excludes before/after/idle so a long idle pause doesn't distort warping.
    active_mask = ~np.isin(ref_ops_all, ["before", "after", "idle"])
    ref_X = ((ref_X_all[active_mask] - mean) / std).astype(np.float64)
    ref_ops = ref_ops_all[active_mask]

    tgt_X = ((tgt_df[feat_cols].to_numpy(dtype=np.float32) - mean) / std).astype(np.float64)
    tgt_long_miss = tgt_df["long_missing_flag"].to_numpy(dtype=int) == 1
    t_len = len(tgt_X)

    path_i, path_j, _ = subsequence_dtw(ref_X, tgt_X)
    t_start = int(path_j[0])
    t_end = int(path_j[-1])

    # Map each target frame in [t_start, t_end] to majority/first aligned reference op.
    assigned_ops: list[str] = ["before"] * t_len
    frame_to_ref_indices: dict[int, list[int]] = {}
    for ri, tj in zip(path_i, path_j):
        frame_to_ref_indices.setdefault(int(tj), []).append(int(ri))

    for t in range(t_len):
        if t < t_start:
            assigned_ops[t] = "before"
        elif t > t_end:
            assigned_ops[t] = "after"
        elif tgt_long_miss[t] and "idle" in classes:
            assigned_ops[t] = "idle"
        else:
            r_idxs = frame_to_ref_indices.get(t, [])
            if r_idxs:
                vals, counts = np.unique(ref_ops[r_idxs], return_counts=True)
                assigned_ops[t] = str(vals[int(np.argmax(counts))])
            else:
                assigned_ops[t] = assigned_ops[t - 1] if t > 0 else str(ref_ops[0])

    # Build soft probabilities per class using distance to class centroids/frames for Viterbi & confidence.
    class_to_idx = {c: i for i, c in enumerate(classes)}
    probs = np.full((t_len, len(classes)), 1e-4, dtype=np.float32)

    # Compute mean normalized feature distance from each target frame to reference frames of each class.
    ref_norm_all = ((ref_X_all - mean) / std).astype(np.float64)
    class_dist = np.full((t_len, len(classes)), 5.0, dtype=np.float64)
    for c_idx, cls in enumerate(classes):
        cls_rows = ref_norm_all[ref_ops_all == cls]
        if len(cls_rows) == 0:
            continue
        # Subsample up to 60 frames per class for fast nearest-neighbor distance
        step = max(1, len(cls_rows) // 60)
        sub = cls_rows[::step]
        d_mat = np.sqrt(
            np.maximum(
                np.sum(tgt_X * tgt_X, axis=1, keepdims=True)
                + np.sum(sub * sub, axis=1, keepdims=True).T
                - 2.0 * (tgt_X @ sub.T),
                0.0,
            )
            / max(1, tgt_X.shape[1])
        )
        class_dist[:, c_idx] = d_mat.min(axis=1)

    # Blend DTW path prior with feature similarity so Viterbi has both temporal alignment & local match.
    logits = -class_dist / max(1e-3, temperature)
    for t, op in enumerate(assigned_ops):
        if op in class_to_idx:
            logits[t, class_to_idx[op]] += 2.0
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    return np.array(assigned_ops, dtype=object), probs.astype(np.float32)


def run_mstcn_inference(
    ckpt_path: Path,
    tgt_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run saved Step 4A MS-TCN checkpoint on a target feature table."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    classes: list[str] = ckpt["classes"]
    feat_cols: list[str] = ckpt["feat_cols"]
    mean: np.ndarray = ckpt["mean"]
    std: np.ndarray = ckpt["std"]

    X = tgt_df[feat_cols].to_numpy(dtype=np.float32)
    X_norm = (X - mean) / std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiStageModel(
        num_stages=2,
        num_layers=8,
        num_f_maps=64,
        dim=len(feat_cols),
        num_classes=len(classes),
        dropout=0.35,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    x_tensor = torch.tensor(X_norm.T, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(x_tensor)[-1].squeeze(0).cpu().numpy().T  # (T, C)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    preds = np.array([classes[int(i)] for i in probs.argmax(axis=1)], dtype=object)
    return preds, probs.astype(np.float32), classes


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4B: Run Subsequence DTW and MS-TCN on target cycle.")
    parser.add_argument("--ref-csv", type=Path, default=Path("outputs/step3_ws10_u123_afternoon_features_5fps.csv"))
    parser.add_argument("--target-csv", type=Path, default=Path("outputs/step3_ws10_u123_afternoon_features_5fps.csv"))
    parser.add_argument("--ckpt", type=Path, default=Path("outputs/step4a_mstcn_ws10_u123_afternoon.pt"))
    parser.add_argument("--method", choices=["dtw", "mstcn"], default="dtw")
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/step4b_dtw_preds.csv"))
    args = parser.parse_args()

    ref_df = pd.read_csv(args.ref_csv)
    tgt_df = pd.read_csv(args.target_csv)
    feat_cols = [c for c in ref_df.columns if c not in META_COLS]

    raw_X = tgt_df[feat_cols].to_numpy(dtype=np.float32)
    raw_ops = tgt_df["operation"].astype(str).to_numpy()
    raw_ts = tgt_df["timestamp_sec"].to_numpy(dtype=float)
    _, aligned_ops, aligned_ts = align_features_and_labels(raw_X, raw_ops, raw_ts)
    tgt_df = tgt_df.iloc[: len(aligned_ts)].copy().reset_index(drop=True)

    ref_classes = set(ref_df["operation"].astype(str).unique())
    classes = [c for c in CANONICAL_OP_ORDER if c in ref_classes] + sorted(ref_classes - set(CANONICAL_OP_ORDER))

    if args.method == "dtw":
        preds, probs = run_dtw_prediction(ref_df, tgt_df, feat_cols, classes)
    else:
        preds, probs, classes = run_mstcn_inference(args.ckpt, tgt_df)

    out_df = tgt_df[["frame_idx", "timestamp_sec", "operation", "activity_id"]].copy()
    out_df["raw_pred"] = preds
    for idx, cls in enumerate(classes):
        out_df[f"prob_{cls}"] = np.round(probs[:, idx], 5)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"[{args.method.upper()}] Saved {len(out_df)} frame predictions to {args.out_csv}")
    print("Predicted frame distribution:")
    print(pd.Series(preds).value_counts().to_string())


if __name__ == "__main__":
    main()
