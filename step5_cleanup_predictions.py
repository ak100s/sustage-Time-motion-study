"""Step 5: Clean up frame predictions (median filter -> station-order Viterbi -> short-segment merge)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def get_station_order_and_min_durations(
    ref_labels_csv: Path,
    dt: float = 0.2,
) -> tuple[list[str], dict[str, int]]:
    """
    Read the station's operation appearance order and shortest seen duration (in frames)
    directly from the reference Excel-derived Step 1 table.
    """
    df = pd.read_csv(ref_labels_csv)
    ops = df["operation"].astype(str).tolist()

    ordered_active: list[str] = []
    min_frames: dict[str, int] = {}

    i = 0
    n = len(ops)
    while i < n:
        j = i
        while j < n and ops[j] == ops[i]:
            j += 1
        op = ops[i]
        seg_len = j - i
        if op not in ("before", "after", "idle"):
            if op not in ordered_active:
                ordered_active.append(op)
            if op not in min_frames or seg_len < min_frames[op]:
                min_frames[op] = seg_len
        i = j

    return ordered_active, min_frames


def median_filter_probs(probs: np.ndarray, kernel: int = 5) -> np.ndarray:
    """Apply a centered rolling median over class probabilities to suppress single-frame flicker."""
    if kernel <= 1:
        return probs.copy()
    pad = kernel // 2
    padded = np.pad(probs, ((pad, pad), (0, 0)), mode="edge")
    out = np.empty_like(probs)
    for t in range(len(probs)):
        out[t] = np.median(padded[t : t + kernel], axis=0)
    row_sums = np.maximum(out.sum(axis=1, keepdims=True), 1e-8)
    return out / row_sums


def viterbi_station_order(
    probs: np.ndarray,
    classes: list[str],
    ordered_active: list[str],
    allow_skip: bool = True,
    allow_repeat: bool = False,
) -> np.ndarray:
    """
    Constrained Viterbi decoder enforcing the station's Excel operation order.

    States:
      0: 'before' (if present)
      1..K: active operations in Excel appearance order (ordered_active)
      K+1..2K: per-operation 'idle_k' detour states (so 'idle' returns to op k or moves forward)
      last: 'after' (if present)
    """
    t_len = len(probs)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    has_before = "before" in cls_to_idx
    has_after = "after" in cls_to_idx
    has_idle = "idle" in cls_to_idx

    states: list[tuple[str, str]] = []  # (kind, op_label)
    if has_before:
        states.append(("before", "before"))
    active_state_indices: list[int] = []
    for op in ordered_active:
        if op in cls_to_idx:
            active_state_indices.append(len(states))
            states.append(("active", op))
    idle_state_indices: list[int] = []
    if has_idle:
        for op in ordered_active:
            if op in cls_to_idx:
                idle_state_indices.append(len(states))
                states.append(("idle", "idle"))
    if has_after:
        states.append(("after", "after"))

    s_len = len(states)
    log_emit = np.zeros((t_len, s_len), dtype=np.float64)
    for s_idx, (_, op_lbl) in enumerate(states):
        c_idx = cls_to_idx[op_lbl]
        log_emit[:, s_idx] = np.log(np.clip(probs[:, c_idx], 1e-6, 1.0))

    trans = np.full((s_len, s_len), -np.inf, dtype=np.float64)
    for s_idx, (kind, _) in enumerate(states):
        trans[s_idx, s_idx] = 0.0  # self-loop

    # Transitions from 'before' (only enter early cycle operations pos <= 1)
    if has_before:
        b_idx = 0
        for pos, a_idx in enumerate(active_state_indices):
            if pos == 0:
                trans[b_idx, a_idx] = -2.0
            elif allow_skip and pos <= 1:
                trans[b_idx, a_idx] = -3.5
        if has_after:
            trans[b_idx, s_len - 1] = -8.0

    # Transitions between active ops (allow early-cycle adjacent step-back pos_i<=2 e.g. 20->30, never late-cycle chains)
    k_ops = len(active_state_indices)
    for pos_i, a_i in enumerate(active_state_indices):
        for pos_j, a_j in enumerate(active_state_indices):
            if pos_j == pos_i + 1:
                trans[a_i, a_j] = -2.0
            elif pos_j > pos_i + 1 and allow_skip:
                trans[a_i, a_j] = -5.0 - 3.0 * (pos_j - pos_i - 1)
            elif pos_j == pos_i - 1 and allow_repeat and pos_i <= 2:
                trans[a_i, a_j] = -4.5
        if has_idle:
            id_i = idle_state_indices[pos_i]
            trans[a_i, id_i] = -3.0
            trans[id_i, a_i] = -2.5
            for pos_j in range(pos_i + 1, k_ops):
                if pos_j == pos_i + 1 or allow_skip:
                    trans[id_i, active_state_indices[pos_j]] = -3.5 - 1.0 * (pos_j - pos_i - 1)
            if has_after:
                trans[id_i, s_len - 1] = -4.0
        if has_after:
            trans[a_i, s_len - 1] = -2.0 if pos_i == k_ops - 1 else -4.5

    dp = np.full((t_len, s_len), -np.inf, dtype=np.float64)
    bp = np.zeros((t_len, s_len), dtype=np.int32)

    # Start in 'before' (or first active op if 'before' not present)
    if has_before:
        dp[0, 0] = log_emit[0, 0]
        if k_ops > 0:
            dp[0, active_state_indices[0]] = log_emit[0, active_state_indices[0]] - 2.0
    elif k_ops > 0:
        dp[0, active_state_indices[0]] = log_emit[0, active_state_indices[0]]

    for t in range(1, t_len):
        scores = dp[t - 1][:, None] + trans  # (S, S)
        best_prev = np.argmax(scores, axis=0)
        dp[t] = scores[best_prev, np.arange(s_len)] + log_emit[t]
        bp[t] = best_prev

    cur = int(np.argmax(dp[-1]))
    path = [cur]
    for t in range(t_len - 1, 0, -1):
        cur = int(bp[t, cur])
        path.append(cur)
    path.reverse()

    return np.array([states[s][1] for s in path], dtype=object)


def merge_short_segments(
    labels: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    min_frames_by_op: dict[str, int],
    ratio: float = 0.5,
) -> tuple[np.ndarray, list[str]]:
    """Merge any segment shorter than ratio * shortest_seen(op) into its stronger neighbor."""
    arr = labels.copy()
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    logs: list[str] = []

    while True:
        segments: list[tuple[int, int, str]] = []
        i = 0
        n = len(arr)
        while i < n:
            j = i
            while j < n and arr[j] == arr[i]:
                j += 1
            segments.append((i, j, str(arr[i])))
            i = j

        violators = []
        for idx, (s, e, op) in enumerate(segments):
            if op in ("before", "after"):
                continue
            min_req = max(2, int(round(ratio * min_frames_by_op.get(op, 10))))
            if (e - s) < min_req and len(segments) > 1:
                violators.append((e - s, idx, s, e, op, min_req))

        if not violators:
            break

        # Merge the shortest violating segment first
        _, idx, s, e, op, min_req = min(violators, key=lambda x: x[0])
        left_op = segments[idx - 1][2] if idx > 0 else None
        right_op = segments[idx + 1][2] if idx + 1 < len(segments) else None

        if left_op is None:
            chosen = right_op
        elif right_op is None or left_op == right_op:
            chosen = left_op
        else:
            p_left = float(probs[s:e, cls_to_idx[left_op]].mean())
            p_right = float(probs[s:e, cls_to_idx[right_op]].mean())
            chosen = left_op if p_left >= p_right else right_op

        arr[s:e] = chosen
        logs.append(f"Merged {op} [{s}:{e}] (len={e-s} < {min_req}) -> {chosen}")

    return arr, logs


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5: Clean predictions via median + Viterbi + short-segment merge.")
    parser.add_argument("--in-preds", type=Path, default=Path("outputs/step4b_dtw_preds.csv"))
    parser.add_argument("--ref-labels", type=Path, default=Path("outputs/step1_ws10_u123_afternoon_labels_5fps.csv"))
    parser.add_argument("--median-k", type=int, default=5, help="Median filter window in frames (5=1.0s)")
    parser.add_argument("--short-ratio", type=float, default=0.5, help="Merge segments < ratio * shortest_seen(op)")
    parser.add_argument("--allow-repeat", action="store_true", help="Allow jumping back to earlier operations")
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/step5_cleaned_preds.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.in_preds)
    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    classes = [c.replace("prob_", "", 1) for c in prob_cols]
    probs = df[prob_cols].to_numpy(dtype=np.float64)

    ordered_active, min_frames_by_op = get_station_order_and_min_durations(args.ref_labels)
    # Idle min duration: treat < 3s (15 frames) idle as short unless sustained
    min_frames_by_op["idle"] = 30

    probs_med = median_filter_probs(probs, kernel=args.median_k)
    pred_median = np.array([classes[int(i)] for i in probs_med.argmax(axis=1)], dtype=object)

    pred_viterbi = viterbi_station_order(
        probs_med,
        classes=classes,
        ordered_active=ordered_active,
        allow_skip=True,
        allow_repeat=args.allow_repeat,
    )
    pred_clean, merge_logs = merge_short_segments(
        pred_viterbi,
        probs=probs_med,
        classes=classes,
        min_frames_by_op=min_frames_by_op,
        ratio=args.short_ratio,
    )

    cls_to_idx = {c: i for i, c in enumerate(classes)}
    clean_conf = np.array([probs[t, cls_to_idx[str(pred_clean[t])]] for t in range(len(df))], dtype=float)

    out_df = df[["frame_idx", "timestamp_sec", "operation", "activity_id", "raw_pred"]].copy()
    out_df["pred_median"] = pred_median
    out_df["pred_viterbi"] = pred_viterbi
    out_df["pred_clean"] = pred_clean
    out_df["pred_conf"] = np.round(clean_conf, 4)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)

    print(f"Station Excel order: {ordered_active}")
    print(f"Shortest seen frames per op: {min_frames_by_op}")
    print(f"Merge actions ({len(merge_logs)}):")
    for m in merge_logs:
        print(" ", m)
    print(f"Saved cleaned predictions ({len(out_df)} frames) to {args.out_csv}")


if __name__ == "__main__":
    main()
