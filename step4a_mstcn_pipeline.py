"""Step 4A: MS-TCN (yabufarha/ms-tcn) pipeline test, length alignment, and operation timing extraction."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

META_COLS = {"frame_idx", "timestamp_sec", "operation", "activity_id", "activity", "is_gap"}
CANONICAL_OP_ORDER = ["before", "10", "20", "30", "40", "50", "60", "70", "idle", "after"]


def align_features_and_labels(
    features: np.ndarray,
    labels: np.ndarray,
    timestamps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure feature, label, and timestamp sequences share the exact shorter length."""
    n_min = min(len(features), len(labels), len(timestamps))
    if len(features) != len(labels) or len(features) != len(timestamps):
        print(
            f"[align] Length mismatch detected (features={len(features)}, "
            f"labels={len(labels)}, timestamps={len(timestamps)}); trimming all to {n_min}."
        )
    return features[:n_min], labels[:n_min], timestamps[:n_min]


class DilatedResidualLayer(nn.Module):
    """MS-TCN dilated 1D residual block (yabufarha/ms-tcn)."""

    def __init__(self, dilation: int, in_channels: int, out_channels: int, dropout: float = 0.35) -> None:
        super().__init__()
        self.conv_dilated = nn.Conv1d(
            in_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation
        )
        self.conv_1x1 = nn.Conv1d(out_channels, out_channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv_dilated(x))
        out = self.conv_1x1(out)
        out = self.dropout(out)
        return x + out


class SingleStageModel(nn.Module):
    """Single stage of MS-TCN; num_layers=8 at 5 FPS gives a 511-frame (102.2 s) receptive field."""

    def __init__(
        self, num_layers: int, num_f_maps: int, dim: int, num_classes: int, dropout: float = 0.35
    ) -> None:
        super().__init__()
        self.conv_1x1 = nn.Conv1d(dim, num_f_maps, kernel_size=1)
        self.layers = nn.ModuleList(
            [DilatedResidualLayer(2**i, num_f_maps, num_f_maps, dropout=dropout) for i in range(num_layers)]
        )
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_1x1(x)
        for layer in self.layers:
            out = layer(out)
        return self.conv_out(out)


class MultiStageModel(nn.Module):
    """Multi-Stage Temporal Convolutional Network (MS-TCN)."""

    def __init__(
        self,
        num_stages: int,
        num_layers: int,
        num_f_maps: int,
        dim: int,
        num_classes: int,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.stage1 = SingleStageModel(num_layers, num_f_maps, dim, num_classes, dropout=dropout)
        self.stages = nn.ModuleList(
            [
                SingleStageModel(num_layers, num_f_maps, num_classes, num_classes, dropout=dropout)
                for _ in range(num_stages - 1)
            ]
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = self.stage1(x)
        outputs = [out]
        for s in self.stages:
            out = s(F.softmax(out, dim=1))
            outputs.append(out)
        return outputs


def smooth_short_segments(preds: np.ndarray, min_len: int = 5) -> np.ndarray:
    """Replace short isolated prediction runs (< min_len frames) with neighboring label."""
    if min_len <= 1 or len(preds) == 0:
        return preds.copy()
    arr = preds.copy()
    changed = True
    while changed:
        changed = False
        i = 0
        n = len(arr)
        while i < n:
            j = i
            while j < n and arr[j] == arr[i]:
                j += 1
            if (j - i) < min_len and (i > 0 or j < n):
                left_lbl = arr[i - 1] if i > 0 else arr[j]
                right_lbl = arr[j] if j < n else arr[i - 1]
                fill_lbl = left_lbl if (i > 0 and (j == n or left_lbl == right_lbl)) else right_lbl
                arr[i:j] = fill_lbl
                changed = True
                break
            i = j
    return arr


def extract_operation_timings(
    labels: list[str],
    timestamps: np.ndarray,
    dt: float = 0.2,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Summarize start/end/elapsed seconds per operation and total assembly cycle metrics."""
    segments: list[tuple[str, float, float, int]] = []
    n = len(labels)
    i = 0
    while i < n:
        j = i
        while j < n and labels[j] == labels[i]:
            j += 1
        t_start = float(timestamps[i])
        t_end = float(timestamps[j - 1] + dt)
        segments.append((labels[i], t_start, t_end, j - i))
        i = j

    op_stats: dict[str, dict[str, float]] = {}
    for op, ts, te, cnt in segments:
        dur = round(cnt * dt, 2)
        if op not in op_stats:
            op_stats[op] = {"start_sec": ts, "end_sec": te, "elapsed_sec": dur, "segments": 1}
        else:
            op_stats[op]["end_sec"] = te
            op_stats[op]["elapsed_sec"] = round(op_stats[op]["elapsed_sec"] + dur, 2)
            op_stats[op]["segments"] += 1

    active_indices = [idx for idx, lbl in enumerate(labels) if lbl not in ("before", "after")]
    if active_indices:
        asm_start = float(timestamps[active_indices[0]])
        asm_end = float(timestamps[active_indices[-1]] + dt)
    else:
        asm_start, asm_end = 0.0, 0.0

    idle_sec = op_stats.get("idle", {}).get("elapsed_sec", 0.0)
    wall_sec = round(max(0.0, asm_end - asm_start), 2)
    summary = {
        "assembly_start_sec": round(asm_start, 2),
        "assembly_end_sec": round(asm_end, 2),
        "wall_cycle_sec": wall_sec,
        "idle_sec": round(idle_sec, 2),
        "active_work_sec": round(max(0.0, wall_sec - idle_sec), 2),
    }

    rows = []
    ordered_ops = [op for op in CANONICAL_OP_ORDER if op in op_stats] + [
        op for op in op_stats if op not in CANONICAL_OP_ORDER
    ]
    for op in ordered_ops:
        st = op_stats[op]
        rows.append(
            {
                "operation": op,
                "start_sec": round(st["start_sec"], 2),
                "end_sec": round(st["end_sec"], 2),
                "elapsed_sec": round(st["elapsed_sec"], 2),
                "segments": int(st["segments"]),
            }
        )
    return pd.DataFrame(rows), summary


def train_mstcn(
    X: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    num_stages: int = 2,
    num_layers: int = 8,
    num_f_maps: int = 64,
    dropout: float = 0.35,
    epochs: int = 120,
    lr: float = 1e-3,
    lambda_smooth: float = 0.15,
    seed: int = 42,
) -> tuple[MultiStageModel, np.ndarray, np.ndarray, float]:
    """Train MS-TCN on sequence X (T, D) and labels y (T,)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mean = X.mean(axis=0, keepdims=True)
    std = np.where(X.std(axis=0, keepdims=True) < 1e-5, 1.0, X.std(axis=0, keepdims=True))
    X_norm = (X - mean) / std

    counts = np.bincount(y, minlength=num_classes).astype(float)
    weights = np.where(counts > 0, len(y) / (num_classes * np.maximum(counts, 1.0)), 0.0)
    weights = np.clip(weights, 0.2, 5.0)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    mse_loss_fn = nn.MSELoss(reduction="none")

    model = MultiStageModel(
        num_stages=num_stages,
        num_layers=num_layers,
        num_f_maps=num_f_maps,
        dim=X.shape[1],
        num_classes=num_classes,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    x_tensor = torch.tensor(X_norm.T, dtype=torch.float32, device=device).unsqueeze(0)  # (1, D, T)
    y_tensor = torch.tensor(y, dtype=torch.long, device=device).unsqueeze(0)  # (1, T)

    rf = 1 + 2 * (2**num_layers - 1)
    print(f"Training MS-TCN on {device} | T={len(y)}, D={X.shape[1]}, stages={num_stages}, layers={num_layers} (RF={rf} frames = {rf*0.2:.1f}s)")

    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        stage_outputs = model(x_tensor)
        loss = torch.tensor(0.0, device=device)
        for p in stage_outputs:
            loss = loss + ce_loss_fn(p, y_tensor)
            log_p = F.log_softmax(p, dim=1)
            smooth_diff = mse_loss_fn(log_p[:, :, 1:], log_p[:, :, :-1].detach())
            loss = loss + lambda_smooth * torch.mean(torch.clamp(smooth_diff, min=0.0, max=16.0))
        loss.backward()
        optimizer.step()
        if epoch in (1, 30, 60, 90, epochs):
            with torch.no_grad():
                preds = stage_outputs[-1].argmax(dim=1).squeeze(0).cpu().numpy()
                acc = float((preds == y).mean())
            print(f"  Epoch {epoch:3d}/{epochs} | loss={loss.item():.4f} | frame_acc={acc*100:.2f}%")

    model.eval()
    return model, mean, std, rf * 0.2


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4A: MS-TCN pipeline test & timing extraction.")
    parser.add_argument("--features-csv", type=Path, default=Path("outputs/step3_ws10_u123_afternoon_features_5fps.csv"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--min-seg-frames", type=int, default=5, help="Smooth isolated runs shorter than N frames (5=1.0s)")
    parser.add_argument("--out-preds", type=Path, default=Path("outputs/step4a_ws10_u123_afternoon_preds.csv"))
    parser.add_argument("--out-timing", type=Path, default=Path("outputs/step4a_timing_comparison.csv"))
    parser.add_argument("--out-ckpt", type=Path, default=Path("outputs/step4a_mstcn_ws10_u123_afternoon.pt"))
    args = parser.parse_args()

    df = pd.read_csv(args.features_csv)
    feat_cols = [c for c in df.columns if c not in META_COLS]

    raw_X = df[feat_cols].to_numpy(dtype=np.float32)
    raw_ops = df["operation"].astype(str).to_numpy()
    raw_ts = df["timestamp_sec"].to_numpy(dtype=float)

    X, ops, ts = align_features_and_labels(raw_X, raw_ops, raw_ts)
    classes = [op for op in CANONICAL_OP_ORDER if op in set(ops)] + sorted(set(ops) - set(CANONICAL_OP_ORDER))
    op_to_idx = {op: i for i, op in enumerate(classes)}
    idx_to_op = {i: op for op, i in op_to_idx.items()}
    y = np.array([op_to_idx[op] for op in ops], dtype=np.int64)

    model, mean, std, _ = train_mstcn(X, y, num_classes=len(classes), epochs=args.epochs)

    device = next(model.parameters()).device
    X_norm = (X - mean) / std
    x_tensor = torch.tensor(X_norm.T, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(x_tensor)[-1].squeeze(0).cpu().numpy()  # (C, T)
        probs = np.exp(logits - logits.max(axis=0, keepdims=True))
        probs = probs / probs.sum(axis=0, keepdims=True)

    raw_pred_idx = probs.argmax(axis=0)
    smooth_pred_idx = smooth_short_segments(raw_pred_idx, min_len=args.min_seg_frames)

    pred_ops_raw = [idx_to_op[int(i)] for i in raw_pred_idx]
    pred_ops_smooth = [idx_to_op[int(i)] for i in smooth_pred_idx]

    dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.2
    gt_timing, gt_summary = extract_operation_timings(ops.tolist(), ts, dt=dt)
    pred_timing, pred_summary = extract_operation_timings(pred_ops_smooth, ts, dt=dt)

    cmp_df = gt_timing.merge(
        pred_timing, on="operation", how="outer", suffixes=("_gt", "_pred")
    ).fillna({"elapsed_sec_gt": 0.0, "elapsed_sec_pred": 0.0, "segments_gt": 0, "segments_pred": 0})
    cmp_df["abs_err_sec"] = (cmp_df["elapsed_sec_pred"] - cmp_df["elapsed_sec_gt"]).abs().round(2)

    args.out_preds.parent.mkdir(parents=True, exist_ok=True)
    pred_out = df.iloc[: len(X)][["frame_idx", "timestamp_sec", "operation", "activity_id"]].copy()
    pred_out["pred_op_raw"] = pred_ops_raw
    pred_out["pred_op_smooth"] = pred_ops_smooth
    pred_out["pred_conf"] = np.round(probs.max(axis=0), 4)
    pred_out.to_csv(args.out_preds, index=False)
    cmp_df.to_csv(args.out_timing, index=False)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": classes,
            "feat_cols": feat_cols,
            "mean": mean,
            "std": std,
        },
        args.out_ckpt,
    )

    raw_acc = float((raw_pred_idx == y).mean())
    smooth_acc = float((smooth_pred_idx == y).mean())
    print(f"\nPipeline sanity check | raw_acc={raw_acc*100:.2f}% | smoothed_acc={smooth_acc*100:.2f}%")
    print("\nOperation Timing Comparison (GT vs Predicted):")
    print(cmp_df.to_string(index=False))
    print("\nCycle Summary:")
    print(f"  GT  : {gt_summary}")
    print(f"  Pred: {pred_summary}")
    print(f"\nSaved predictions to {args.out_preds}")
    print(f"Saved timing table to {args.out_timing}")
    print(f"Saved checkpoint to {args.out_ckpt}")


if __name__ == "__main__":
    main()
