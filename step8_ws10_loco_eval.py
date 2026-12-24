"""Step 8: 4-cycle Leave-One-Cycle-Out (LOCO) evaluation of DTW and MS-TCN on WS10."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from step4a_mstcn_pipeline import CANONICAL_OP_ORDER, META_COLS, MultiStageModel, align_features_and_labels
from step4b_dtw import run_dtw_prediction
from step5_cleanup_predictions import (
    get_station_order_and_min_durations,
    median_filter_probs,
    merge_short_segments,
    viterbi_station_order,
)
from step6_read_timings import extract_timings_and_flags

CYCLES = [
    ("ws10_u123_afternoon", "U123"),
    ("ws10_u123_morning", "U123"),
    ("ws10_u124_afternoon", "U124"),
    ("ws10_u124_morning", "U124"),
]


def load_cycle(tag: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(f"outputs/ws10/{tag}_step3_features.csv")
    feat_cols = [c for c in df.columns if c not in META_COLS]
    X, ops, ts = align_features_and_labels(
        df[feat_cols].to_numpy(dtype=np.float32),
        df["operation"].astype(str).to_numpy(),
        df["timestamp_sec"].to_numpy(dtype=float),
    )
    df = df.iloc[: len(ts)].copy().reset_index(drop=True)
    return df, X, ops, ts, feat_cols


COMPACT_KEEP_JOINTS = {"nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip"}


def select_compact_cols(feat_cols: list[str]) -> list[str]:
    """Keep upper-body + hip pose, velocities, ergonomics, hip speed, and missing flags (drops noisy face/leg joints)."""
    kept = []
    for c in feat_cols:
        if c.startswith(("n_", "v_", "conf_")):
            joint = c.split("_", 1)[1].rsplit("_", 1)[0] if c.startswith(("n_", "v_")) else c.split("_", 1)[1]
            if joint in COMPACT_KEEP_JOINTS:
                kept.append(c)
        else:
            kept.append(c)
    return kept


def augment_sequence(X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Apply temporal speed warping (0.75x-1.30x) and small pose Gaussian jitter."""
    t_len = len(X)
    rate = float(rng.uniform(0.75, 1.30))
    new_len = max(20, int(round(t_len * rate)))
    grid = np.linspace(0, t_len - 1, new_len)
    idx_nn = np.clip(np.round(grid).astype(int), 0, t_len - 1)
    X_aug = np.empty((new_len, X.shape[1]), dtype=np.float32)
    for d in range(X.shape[1]):
        X_aug[:, d] = np.interp(grid, np.arange(t_len), X[:, d])
    # Recompute binary missing flags cleanly via nearest-neighbor
    X_aug[:, -2:] = X[idx_nn, -2:]
    y_aug = y[idx_nn]
    # Add small Gaussian noise to normalized features (skip last 2 binary flags)
    noise = rng.normal(0.0, 0.05, size=(new_len, X.shape[1] - 2)).astype(np.float32)
    X_aug[:, :-2] += noise
    return X_aug, y_aug


def train_mstcn_multi(
    train_items: list[tuple[np.ndarray, np.ndarray]],
    num_classes: int,
    dropout: float = 0.5,
    epochs: int = 120,
    lr: float = 1e-3,
    lambda_smooth: float = 0.15,
    augment: bool = False,
    seed: int = 42,
) -> tuple[MultiStageModel, np.ndarray, np.ndarray]:
    """Train MS-TCN across multiple variable-length sequences using gradient accumulation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_cat = np.concatenate([x for x, _ in train_items], axis=0)
    y_cat = np.concatenate([y for _, y in train_items], axis=0)
    mean = X_cat.mean(axis=0, keepdims=True)
    std = np.where(X_cat.std(axis=0, keepdims=True) < 1e-5, 1.0, X_cat.std(axis=0, keepdims=True))

    counts = np.bincount(y_cat, minlength=num_classes).astype(float)
    weights = np.where(counts > 0, len(y_cat) / (num_classes * np.maximum(counts, 1.0)), 0.0)
    weights = np.clip(weights, 0.2, 5.0)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    ce_fn = nn.CrossEntropyLoss(weight=class_weights)
    mse_fn = nn.MSELoss(reduction="none")

    model = MultiStageModel(
        num_stages=2, num_layers=8, num_f_maps=64, dim=X_cat.shape[1], num_classes=num_classes, dropout=dropout
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        for x, y in train_items:
            x_cur, y_cur = augment_sequence(x, y, rng) if augment else (x, y)
            xn = (x_cur - mean) / std
            xt = torch.tensor(xn.T, dtype=torch.float32, device=device).unsqueeze(0)
            yt = torch.tensor(y_cur, dtype=torch.long, device=device).unsqueeze(0)
            stages = model(xt)
            seq_loss = torch.tensor(0.0, device=device)
            for p in stages:
                seq_loss = seq_loss + ce_fn(p, yt)
                log_p = F.log_softmax(p, dim=1)
                diff = mse_fn(log_p[:, :, 1:], log_p[:, :, :-1].detach())
                seq_loss = seq_loss + lambda_smooth * torch.mean(torch.clamp(diff, 0.0, 16.0))
            (seq_loss / len(train_items)).backward()
        optimizer.step()

    model.eval()
    return model, mean, std


def predict_mstcn(model: MultiStageModel, mean: np.ndarray, std: np.ndarray, X: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    xt = torch.tensor(((X - mean) / std).T, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(xt)[-1].squeeze(0).cpu().numpy().T
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    return (probs / probs.sum(axis=1, keepdims=True)).astype(np.float32)


def cleanup_preds(
    probs: np.ndarray,
    classes: list[str],
    ordered_active: list[str],
    min_frames_by_op: dict[str, int],
    allow_repeat: bool = True,
) -> np.ndarray:
    probs_med = median_filter_probs(probs, kernel=5)
    vit = viterbi_station_order(
        probs_med, classes=classes, ordered_active=ordered_active, allow_skip=True, allow_repeat=allow_repeat
    )
    clean, _ = merge_short_segments(vit, probs=probs_med, classes=classes, min_frames_by_op=min_frames_by_op, ratio=0.5)
    return clean


def evaluate_cycle(
    gt_ops: np.ndarray,
    pred_raw: np.ndarray,
    pred_clean: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    ts: np.ndarray,
    expected_ops: list[str],
) -> dict:
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    confs = np.array([probs[t, cls_to_idx[str(pred_clean[t])]] for t in range(len(gt_ops))])
    df_tmp = pd.DataFrame(
        {"timestamp_sec": ts, "operation": gt_ops, "pred_clean": pred_clean, "pred_conf": confs}
    )
    _, gt_tot, gt_sum = extract_timings_and_flags(df_tmp, expected_ops, pred_col="operation")
    _, pr_tot, pr_sum = extract_timings_and_flags(df_tmp, expected_ops, pred_col="pred_clean")

    merged = gt_tot.merge(pr_tot, on="operation", how="outer", suffixes=("_gt", "_pr"))
    for col in ("start_sec_gt", "end_sec_gt", "elapsed_sec_gt", "start_sec_pr", "end_sec_pr", "elapsed_sec_pr"):
        merged[col] = merged[col].fillna(0.0)
    merged["abs_elapsed_err"] = (merged["elapsed_sec_pr"] - merged["elapsed_sec_gt"]).abs()
    active_m = merged[~merged["operation"].isin(["before", "after", "idle"])]

    return {
        "raw_acc": float((pred_raw == gt_ops).mean()),
        "clean_acc": float((pred_clean == gt_ops).mean()),
        "gt_total_sec": gt_sum["total_assembly_sec"],
        "pred_total_sec": pr_sum["total_assembly_sec"],
        "total_time_err_sec": round(pr_sum["total_assembly_sec"] - gt_sum["total_assembly_sec"], 2),
        "mean_op_elapsed_mae": round(float(active_m["abs_elapsed_err"].mean()), 2),
        "op_table": merged,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 8: 4-cycle LOCO eval on WS10.")
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--videomae", action="store_true")
    parser.add_argument("--vmae-dim", type=int, default=32, help="PCA projection dim for 768-D VideoMAE (fit per train fold)")
    args = parser.parse_args()

    loaded = {tag: load_cycle(tag) for tag, _ in CYCLES}
    if args.compact:
        new_loaded = {}
        for tag, (df, X, ops, ts, feat_cols) in loaded.items():
            c_cols = select_compact_cols(feat_cols)
            new_loaded[tag] = (df, df[c_cols].to_numpy(dtype=np.float32), ops, ts, c_cols)
        loaded = new_loaded
        print(f"Using compact pose features: D={len(loaded[CYCLES[0][0]][4])} dims")

    vmae_by_tag: dict[str, np.ndarray] = {}
    if args.videomae:
        for tag, _ in CYCLES:
            emb = np.load(f"outputs/ws10/{tag}_videomae_768.npy").astype(np.float32)
            n_min = min(len(emb), len(loaded[tag][1]))
            vmae_by_tag[tag] = emb[:n_min]
        print(f"Loaded VideoMAE 768-D embeddings; projecting to {args.vmae_dim} dims per train fold.")
    all_ops = set()
    for _, _, ops, _, _ in loaded.values():
        all_ops |= set(ops)
    classes = [c for c in CANONICAL_OP_ORDER if c in all_ops] + sorted(all_ops - set(CANONICAL_OP_ORDER))
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    # Combine shortest seen durations & station order from WS10 Excels
    ordered_active = ["10", "30", "20", "40", "50", "60", "70"]
    min_frames_by_op: dict[str, int] = {"idle": 30}
    for tag, _ in CYCLES:
        _, mins = get_station_order_and_min_durations(Path(f"outputs/ws10/{tag}_step1_labels.csv"))
        for k, v in mins.items():
            min_frames_by_op[k] = min(min_frames_by_op.get(k, v), v)

    results_rows = []
    conf_records: list[tuple[str, str, str]] = []  # (method, gt, pred)

    for hold_tag, hold_worker in CYCLES:
        test_df, test_X, test_ops, test_ts, feat_cols = loaded[hold_tag]
        train_tags = [t for t, _ in CYCLES if t != hold_tag]
        expected_ops = [op for op in ordered_active if op in set(test_ops)]

        # Optional leak-free PCA projection of 768-D VideoMAE embeddings fit on the 3 train cycles
        fold_loaded = {t: loaded[t] for t in [hold_tag] + train_tags}
        if args.videomae:
            train_v = np.concatenate([vmae_by_tag[t] for t in train_tags], axis=0)
            v_mean = train_v.mean(axis=0, keepdims=True)
            v_std = np.where(train_v.std(axis=0, keepdims=True) < 1e-5, 1.0, train_v.std(axis=0, keepdims=True))
            train_vn = (train_v - v_mean) / v_std
            _, _, vt = np.linalg.svd(train_vn, full_matrices=False)
            proj = vt[: args.vmae_dim].T  # (768, k)

            updated_fold = {}
            new_feat_cols = list(feat_cols) + [f"vmae_{i}" for i in range(args.vmae_dim)]
            for t in [hold_tag] + train_tags:
                df_t, X_t, ops_t, ts_t, _ = fold_loaded[t]
                v_proj = (((vmae_by_tag[t][: len(X_t)] - v_mean) / v_std) @ proj).astype(np.float32)
                X_comb = np.concatenate([X_t, v_proj], axis=1)
                df_comb = df_t.copy()
                for i in range(args.vmae_dim):
                    df_comb[f"vmae_{i}"] = v_proj[:, i]
                updated_fold[t] = (df_comb, X_comb, ops_t, ts_t, new_feat_cols)
            fold_loaded = updated_fold
            test_df, test_X, test_ops, test_ts, feat_cols = fold_loaded[hold_tag]

        # 1) Multi-reference DTW (<5 cycles primary method): average soft probs over 3 reference cycles
        dtw_probs_list = []
        for ref_tag in train_tags:
            ref_df = fold_loaded[ref_tag][0]
            _, p_ref = run_dtw_prediction(ref_df, test_df, feat_cols, classes)
            dtw_probs_list.append(p_ref)
        dtw_probs = np.mean(dtw_probs_list, axis=0)
        dtw_raw = np.array([classes[int(i)] for i in dtw_probs.argmax(axis=1)], dtype=object)
        dtw_clean = cleanup_preds(dtw_probs, classes, ordered_active, min_frames_by_op, allow_repeat=True)
        dtw_eval = evaluate_cycle(test_ops, dtw_raw, dtw_clean, dtw_probs, classes, test_ts, expected_ops)

        # 2) MS-TCN trained on 3 cycles
        train_items = [
            (fold_loaded[t][1], np.array([cls_to_idx[op] for op in fold_loaded[t][2]], dtype=np.int64))
            for t in train_tags
        ]
        model, mean, std = train_mstcn_multi(
            train_items,
            num_classes=len(classes),
            dropout=args.dropout,
            epochs=args.epochs,
            augment=args.augment,
        )
        train_accs = []
        for t in train_tags:
            p_tr = predict_mstcn(model, mean, std, fold_loaded[t][1])
            pr_tr = np.array([classes[int(i)] for i in p_tr.argmax(axis=1)], dtype=object)
            train_accs.append(float((pr_tr == fold_loaded[t][2]).mean()))

        tcn_probs = predict_mstcn(model, mean, std, test_X)
        tcn_raw = np.array([classes[int(i)] for i in tcn_probs.argmax(axis=1)], dtype=object)
        tcn_clean = cleanup_preds(tcn_probs, classes, ordered_active, min_frames_by_op, allow_repeat=True)
        tcn_eval = evaluate_cycle(test_ops, tcn_raw, tcn_clean, tcn_probs, classes, test_ts, expected_ops)

        for gt, pr in zip(test_ops, dtw_clean):
            conf_records.append(("DTW", str(gt), str(pr)))
        for gt, pr in zip(test_ops, tcn_clean):
            conf_records.append(("MSTCN", str(gt), str(pr)))

        results_rows.append(
            {
                "held_out": hold_tag,
                "worker": hold_worker,
                "dtw_raw_acc": round(100 * dtw_eval["raw_acc"], 2),
                "dtw_clean_acc": round(100 * dtw_eval["clean_acc"], 2),
                "dtw_total_err_s": dtw_eval["total_time_err_sec"],
                "dtw_op_mae_s": dtw_eval["mean_op_elapsed_mae"],
                "tcn_train_acc": round(100 * float(np.mean(train_accs)), 2),
                "tcn_raw_acc": round(100 * tcn_eval["raw_acc"], 2),
                "tcn_clean_acc": round(100 * tcn_eval["clean_acc"], 2),
                "tcn_total_err_s": tcn_eval["total_time_err_sec"],
                "tcn_op_mae_s": tcn_eval["mean_op_elapsed_mae"],
            }
        )
        print(f"Fold {hold_tag}: DTW clean={100*dtw_eval['clean_acc']:.1f}% (tot_err={dtw_eval['total_time_err_sec']:+.1f}s) | TCN train={100*np.mean(train_accs):.1f}% clean={100*tcn_eval['clean_acc']:.1f}% (tot_err={tcn_eval['total_time_err_sec']:+.1f}s)")

    res_df = pd.DataFrame(results_rows)
    out_dir = Path("outputs/ws10")
    res_df.to_csv(out_dir / "loco_summary.csv", index=False)
    print("\n=== WS10 4-Cycle Leave-One-Cycle-Out Summary ===")
    print(res_df.to_string(index=False))

    conf_df = pd.DataFrame(conf_records, columns=["method", "gt", "pred"])
    for method in ("DTW", "MSTCN"):
        sub = conf_df[conf_df["method"] == method]
        cm = pd.crosstab(sub["gt"], sub["pred"], normalize="index").round(2)
        cm.to_csv(out_dir / f"loco_confusion_{method.lower()}.csv")
        print(f"\n=== {method} Normalized Confusion Matrix (row=GT, col=Pred) ===")
        print(cm.to_string())


if __name__ == "__main__":
    main()
