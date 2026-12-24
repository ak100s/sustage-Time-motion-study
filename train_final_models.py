"""Train & evaluate per-station models (WS10, WS20, WS30) and export final station checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from step4a_mstcn_pipeline import CANONICAL_OP_ORDER, META_COLS, align_features_and_labels
from step4b_dtw import run_dtw_prediction
from step5_cleanup_predictions import (
    get_station_order_and_min_durations,
    median_filter_probs,
    merge_short_segments,
    viterbi_station_order,
)
from step6_read_timings import extract_timings_and_flags
from step8_ws10_loco_eval import (
    evaluate_cycle,
    predict_mstcn,
    select_compact_cols,
    train_mstcn_multi,
)

STATION_CONFIGS = {
    "ws10": {
        "cycles": [
            ("ws10_u123_afternoon", "U123"),
            ("ws10_u123_morning", "U123"),
            ("ws10_u124_afternoon", "U124"),
            ("ws10_u124_morning", "U124"),
        ],
        "ordered_active": ["10", "30", "20", "40", "50", "60", "70"],
        "allow_repeat": True,
    },
    "ws20": {
        # Note: U124 sessions share consistent 9-op numbering (10..100).
        # U127 morning/afternoon Excels used different operation codes for the same tasks.
        "cycles": [
            ("ws20_u124_afternoon", "U124"),
            ("ws20_u124_morning", "U124"),
        ],
        "ordered_active": ["10", "20", "30", "50", "60", "70", "80", "90", "100"],
        "allow_repeat": False,
    },
    "ws30": {
        "cycles": [
            ("ws30_u124_afternoon", "U124"),
            ("ws30_u124_morning", "U124"),
            ("ws30_u127_afternoon", "U127"),
        ],
        "ordered_active": ["10", "20", "30", "40", "50", "60", "70", "90", "100", "80"],
        "allow_repeat": True,
    },
}


def load_station_cycle(station: str, tag: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(f"outputs/{station}/{tag}_step3_features.csv")
    feat_cols = select_compact_cols([c for c in df.columns if c not in META_COLS])
    X, ops, ts = align_features_and_labels(
        df[feat_cols].to_numpy(dtype=np.float32),
        df["operation"].astype(str).to_numpy(),
        df["timestamp_sec"].to_numpy(dtype=float),
    )
    df = df.iloc[: len(ts)].copy().reset_index(drop=True)
    return df, X, ops, ts, feat_cols


def fit_vmae_pca(v_list: list[np.ndarray], vmae_dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v_cat = np.concatenate(v_list, axis=0)
    v_mean = v_cat.mean(axis=0, keepdims=True)
    v_std = np.where(v_cat.std(axis=0, keepdims=True) < 1e-5, 1.0, v_cat.std(axis=0, keepdims=True))
    v_norm = (v_cat - v_mean) / v_std
    _, _, vt = np.linalg.svd(v_norm, full_matrices=False)
    proj = vt[:vmae_dim].T.astype(np.float32)
    return v_mean.astype(np.float32), v_std.astype(np.float32), proj


def append_vmae_proj(
    df: pd.DataFrame,
    X: np.ndarray,
    v_raw: np.ndarray,
    v_mean: np.ndarray,
    v_std: np.ndarray,
    proj: np.ndarray,
    feat_cols: list[str],
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    v_proj = (((v_raw[: len(X)] - v_mean) / v_std) @ proj).astype(np.float32)
    X_comb = np.concatenate([X, v_proj], axis=1)
    df_comb = df.copy()
    new_cols = list(feat_cols)
    for i in range(proj.shape[1]):
        cname = f"vmae_{i}"
        df_comb[cname] = v_proj[:, i]
        new_cols.append(cname)
    return df_comb, X_comb, new_cols


def run_station_loco_and_train(
    station: str,
    cfg: dict,
    vmae_dim: int = 16,
    dropout: float = 0.55,
    epochs: int = 150,
) -> dict:
    cycles = cfg["cycles"]
    ordered_active = cfg["ordered_active"]
    allow_repeat = cfg["allow_repeat"]

    loaded = {tag: load_station_cycle(station, tag) for tag, _ in cycles}
    vmae_by_tag = {
        tag: np.load(f"outputs/{station}/{tag}_videomae_768.npy").astype(np.float32) for tag, _ in cycles
    }

    all_ops = set()
    for _, _, ops, _, _ in loaded.values():
        all_ops |= set(ops)
    op_priority = ["before"] + ordered_active + ["idle", "after"]
    classes = [c for c in op_priority if c in all_ops] + sorted(all_ops - set(op_priority))
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    min_frames_by_op: dict[str, int] = {"idle": 30}
    for tag, _ in cycles:
        _, mins = get_station_order_and_min_durations(Path(f"outputs/{station}/{tag}_step1_labels.csv"))
        for k, v in mins.items():
            min_frames_by_op[k] = min(min_frames_by_op.get(k, v), v)

    # Compare Pose-only vs Pose+VideoMAE via LOCO
    eval_summary: dict[str, list[dict]] = {"pose_only": [], "pose_vmae": [], "dtw_vmae": []}
    for use_vmae in (False, True):
        mode_key = "pose_vmae" if use_vmae else "pose_only"
        for hold_tag, worker in cycles:
            train_tags = [t for t, _ in cycles if t != hold_tag]
            fold_data = {t: loaded[t] for t in [hold_tag] + train_tags}
            if use_vmae:
                vm, vs, proj = fit_vmae_pca([vmae_by_tag[t] for t in train_tags], vmae_dim=vmae_dim)
                updated = {}
                for t in [hold_tag] + train_tags:
                    df_t, X_t, ops_t, ts_t, fcols_t = fold_data[t]
                    df_c, X_c, fcols_c = append_vmae_proj(df_t, X_t, vmae_by_tag[t], vm, vs, proj, fcols_t)
                    updated[t] = (df_c, X_c, ops_t, ts_t, fcols_c)
                fold_data = updated

            test_df, test_X, test_ops, test_ts, feat_cols = fold_data[hold_tag]
            expected_ops = [op for op in ordered_active if op in set(test_ops)]

            train_items = [
                (fold_data[t][1], np.array([cls_to_idx[op] for op in fold_data[t][2]], dtype=np.int64))
                for t in train_tags
            ]
            model, mean, std = train_mstcn_multi(
                train_items, num_classes=len(classes), dropout=dropout, epochs=epochs, augment=True
            )
            probs = predict_mstcn(model, mean, std, test_X)
            raw_pred = np.array([classes[int(i)] for i in probs.argmax(axis=1)], dtype=object)
            probs_med = median_filter_probs(probs, kernel=5)
            vit = viterbi_station_order(
                probs_med, classes=classes, ordered_active=ordered_active, allow_skip=True, allow_repeat=allow_repeat
            )
            clean_pred, _ = merge_short_segments(
                vit, probs=probs_med, classes=classes, min_frames_by_op=min_frames_by_op, ratio=0.5
            )
            res = evaluate_cycle(test_ops, raw_pred, clean_pred, probs, classes, test_ts, expected_ops)
            eval_summary[mode_key].append(
                {
                    "held_out": hold_tag,
                    "worker": worker,
                    "clean_acc": round(100 * res["clean_acc"], 2),
                    "total_time_err_s": res["total_time_err_sec"],
                    "op_mae_s": res["mean_op_elapsed_mae"],
                }
            )

            if use_vmae:
                dtw_probs = np.mean(
                    [run_dtw_prediction(fold_data[rt][0], test_df, feat_cols, classes)[1] for rt in train_tags],
                    axis=0,
                )
                dtw_raw = np.array([classes[int(i)] for i in dtw_probs.argmax(axis=1)], dtype=object)
                dtw_med = median_filter_probs(dtw_probs, kernel=5)
                dtw_vit = viterbi_station_order(
                    dtw_med, classes=classes, ordered_active=ordered_active, allow_skip=True, allow_repeat=allow_repeat
                )
                dtw_clean, _ = merge_short_segments(
                    dtw_vit, probs=dtw_med, classes=classes, min_frames_by_op=min_frames_by_op, ratio=0.5
                )
                dtw_res = evaluate_cycle(test_ops, dtw_raw, dtw_clean, dtw_probs, classes, test_ts, expected_ops)
                eval_summary["dtw_vmae"].append(
                    {
                        "held_out": hold_tag,
                        "worker": worker,
                        "clean_acc": round(100 * dtw_res["clean_acc"], 2),
                        "total_time_err_s": dtw_res["total_time_err_sec"],
                        "op_mae_s": dtw_res["mean_op_elapsed_mae"],
                    }
                )

    mean_pose = float(np.mean([r["clean_acc"] for r in eval_summary["pose_only"]]))
    mean_vmae = float(np.mean([r["clean_acc"] for r in eval_summary["pose_vmae"]]))
    mean_dtw = float(np.mean([r["clean_acc"] for r in eval_summary["dtw_vmae"]]))
    best_use_vmae = mean_vmae >= mean_pose

    # Train final production model on ALL clean cycles for this station
    all_tags = [t for t, _ in cycles]
    pose_cols = loaded[all_tags[0]][4]
    final_data = dict(loaded)
    vmae_bundle = None
    if best_use_vmae:
        vm, vs, proj = fit_vmae_pca([vmae_by_tag[t] for t in all_tags], vmae_dim=vmae_dim)
        vmae_bundle = {"v_mean": vm, "v_std": vs, "proj": proj, "vmae_dim": vmae_dim}
        final_data = {}
        for t in all_tags:
            df_t, X_t, ops_t, ts_t, fcols_t = loaded[t]
            df_c, X_c, fcols_c = append_vmae_proj(df_t, X_t, vmae_by_tag[t], vm, vs, proj, fcols_t)
            final_data[t] = (df_c, X_c, ops_t, ts_t, fcols_c)

    final_feat_cols = final_data[all_tags[0]][4]
    train_items = [
        (final_data[t][1], np.array([cls_to_idx[op] for op in final_data[t][2]], dtype=np.int64))
        for t in all_tags
    ]
    final_model, mean, std = train_mstcn_multi(
        train_items, num_classes=len(classes), dropout=dropout, epochs=epochs, augment=True
    )

    train_accs = []
    for t in all_tags:
        p = predict_mstcn(final_model, mean, std, final_data[t][1])
        pr = np.array([classes[int(i)] for i in p.argmax(axis=1)], dtype=object)
        train_accs.append(float((pr == final_data[t][2]).mean()))

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / f"{station}_final_model.pt"
    torch.save(
        {
            "station": station,
            "state_dict": final_model.state_dict(),
            "classes": classes,
            "ordered_active": ordered_active,
            "allow_repeat": allow_repeat,
            "min_frames_by_op": min_frames_by_op,
            "pose_cols": pose_cols,
            "feat_cols": final_feat_cols,
            "mean": mean,
            "std": std,
            "use_videomae": best_use_vmae,
            "vmae_bundle": vmae_bundle,
            "num_stages": 2,
            "num_layers": 8,
            "num_f_maps": 64,
            "dropout": dropout,
            "train_cycles": all_tags,
            "loco_eval": eval_summary,
        },
        ckpt_path,
    )

    report = {
        "station": station,
        "cycles": all_tags,
        "loco_mean_pose_only": round(mean_pose, 2),
        "loco_mean_pose_vmae": round(mean_vmae, 2),
        "loco_mean_dtw_vmae": round(mean_dtw, 2),
        "selected_mode": "pose+videomae" if best_use_vmae else "pose_only",
        "final_train_acc": round(100 * float(np.mean(train_accs)), 2),
        "checkpoint": str(ckpt_path),
        "folds": eval_summary,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="LOCO benchmark & final per-station model training.")
    parser.add_argument("--vmae-dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.55)
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()

    all_reports = {}
    for station, cfg in STATION_CONFIGS.items():
        print(f"\n==================== {station.upper()} ====================")
        rep = run_station_loco_and_train(
            station, cfg, vmae_dim=args.vmae_dim, dropout=args.dropout, epochs=args.epochs
        )
        all_reports[station] = rep
        print(
            f"[{station.upper()}] LOCO Pose={rep['loco_mean_pose_only']:.2f}% | "
            f"Pose+VMAE={rep['loco_mean_pose_vmae']:.2f}% | DTW+VMAE={rep['loco_mean_dtw_vmae']:.2f}% "
            f"-> Final={rep['selected_mode']} (train={rep['final_train_acc']:.2f}%) -> {rep['checkpoint']}"
        )
        for mode in ("pose_only", "pose_vmae", "dtw_vmae"):
            print(f"  {mode}: {rep['folds'][mode]}")

    Path("models/training_report.json").write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    print("\nSaved full multi-station report to models/training_report.json")


if __name__ == "__main__":
    main()
