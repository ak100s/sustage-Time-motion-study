"""Step 6: Read off operation start/end/elapsed times, total assembly time, and review flags."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from step5_cleanup_predictions import get_station_order_and_min_durations


def extract_timings_and_flags(
    df: pd.DataFrame,
    expected_ops: list[str],
    pred_col: str = "pred_clean",
    conf_thresh: float = 0.60,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compute segment-level timings, per-operation totals, cycle time, and review flags."""
    ts = df["timestamp_sec"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.2
    labels = df[pred_col].astype(str).tolist()
    confs = df["pred_conf"].to_numpy(dtype=float) if "pred_conf" in df.columns else np.ones(len(df))

    seg_rows = []
    i = 0
    n = len(labels)
    while i < n:
        j = i
        while j < n and labels[j] == labels[i]:
            j += 1
        op = labels[i]
        t_start = float(ts[i])
        t_end = float(ts[j - 1] + dt)
        seg_conf = confs[i:j]
        mean_c = float(seg_conf.mean())
        min_c = float(seg_conf.min())
        low_flag = (op not in ("before", "after")) and (mean_c < conf_thresh)
        seg_rows.append(
            {
                "segment_idx": len(seg_rows) + 1,
                "operation": op,
                "start_sec": round(t_start, 2),
                "end_sec": round(t_end, 2),
                "elapsed_sec": round(t_end - t_start, 2),
                "frames": j - i,
                "mean_conf": round(mean_c, 4),
                "min_conf": round(min_c, 4),
                "low_conf_flag": bool(low_flag),
            }
        )
        i = j

    seg_df = pd.DataFrame(seg_rows)

    op_totals_rows = []
    for op in expected_ops + ["idle", "before", "after"]:
        sub = seg_df[seg_df["operation"] == op]
        if sub.empty:
            continue
        op_totals_rows.append(
            {
                "operation": op,
                "start_sec": round(float(sub["start_sec"].min()), 2),
                "end_sec": round(float(sub["end_sec"].max()), 2),
                "elapsed_sec": round(float(sub["elapsed_sec"].sum()), 2),
                "segments": int(len(sub)),
                "mean_conf": round(float((sub["mean_conf"] * sub["frames"]).sum() / sub["frames"].sum()), 4),
                "has_low_conf": bool(sub["low_conf_flag"].any()),
            }
        )
    totals_df = pd.DataFrame(op_totals_rows)

    # Assembly span: first active op start -> start of 'after' (proxy for move-to-next-cart)
    active_segs = seg_df[~seg_df["operation"].isin(["before", "after"])]
    after_segs = seg_df[seg_df["operation"] == "after"]

    if not active_segs.empty:
        asm_start = float(active_segs["start_sec"].iloc[0])
        if not after_segs.empty:
            asm_end = float(after_segs["start_sec"].iloc[0])
        else:
            asm_end = float(active_segs["end_sec"].iloc[-1])
    else:
        asm_start, asm_end = 0.0, 0.0

    idle_sec = float(seg_df.loc[seg_df["operation"] == "idle", "elapsed_sec"].sum())
    total_asm_sec = round(max(0.0, asm_end - asm_start), 2)
    active_work_sec = round(max(0.0, total_asm_sec - idle_sec), 2)

    predicted_active_ops = set(active_segs["operation"].unique()) - {"idle"}
    missing_ops = [op for op in expected_ops if op not in predicted_active_ops]
    low_conf_segs = seg_df[seg_df["low_conf_flag"]]["segment_idx"].tolist()

    review_reasons = []
    if missing_ops:
        review_reasons.append(f"Missing expected operations: {missing_ops}")
    if low_conf_segs:
        review_reasons.append(f"Low-confidence segments (<{conf_thresh:.2f}): {low_conf_segs}")

    summary = {
        "assembly_start_sec": round(asm_start, 2),
        "assembly_end_sec": round(asm_end, 2),
        "total_assembly_sec": total_asm_sec,
        "idle_sec": round(idle_sec, 2),
        "active_work_sec": active_work_sec,
        "missing_operations": missing_ops,
        "low_conf_segments": [int(x) for x in low_conf_segs],
        "needs_review": bool(review_reasons),
        "review_reasons": review_reasons,
    }
    return seg_df, totals_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 6: Extract operation times and review flags.")
    parser.add_argument("--in-csv", type=Path, default=Path("outputs/step5_cleaned_preds.csv"))
    parser.add_argument("--ref-labels", type=Path, default=Path("outputs/step1_ws10_u123_afternoon_labels_5fps.csv"))
    parser.add_argument("--conf-thresh", type=float, default=0.60)
    parser.add_argument("--out-segments", type=Path, default=Path("outputs/step6_segments.csv"))
    parser.add_argument("--out-totals", type=Path, default=Path("outputs/step6_op_totals.csv"))
    parser.add_argument("--out-summary", type=Path, default=Path("outputs/step6_summary.json"))
    args = parser.parse_args()

    df = pd.read_csv(args.in_csv)
    expected_ops, _ = get_station_order_and_min_durations(args.ref_labels)
    seg_df, totals_df, summary = extract_timings_and_flags(
        df, expected_ops=expected_ops, conf_thresh=args.conf_thresh
    )

    args.out_segments.parent.mkdir(parents=True, exist_ok=True)
    seg_df.to_csv(args.out_segments, index=False)
    totals_df.to_csv(args.out_totals, index=False)
    args.out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Segment Timeline ===")
    print(seg_df.to_string(index=False))
    print("\n=== Operation Totals ===")
    print(totals_df.to_string(index=False))
    print("\n=== Cycle Summary & Review Flags ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
