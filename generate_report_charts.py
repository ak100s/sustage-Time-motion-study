"""Generate crisp visual charts for the final project report."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from step5_cleanup_predictions import (
    get_station_order_and_min_durations,
    median_filter_probs,
    merge_short_segments,
    viterbi_station_order,
)
from step6_read_timings import extract_timings_and_flags
from step8_ws10_loco_eval import predict_mstcn, train_mstcn_multi
from train_final_models import STATION_CONFIGS, append_vmae_proj, fit_vmae_pca, load_station_cycle

ARTIFACT_DIR = Path(r"C:\Users\Dell\.gemini\antigravity\brain\3be87251-4212-4737-9efd-6e2bee420d92")


def collect_variability_data() -> pd.DataFrame:
    rows = []
    for st in ("ws10", "ws20", "ws30"):
        for p in sorted(Path(f"outputs/{st}").glob("*_step1_labels.csv")):
            tag = p.name.replace("_step1_labels.csv", "")
            df = pd.read_csv(p)
            df["pred_clean"] = df["operation"].astype(str)
            df["pred_conf"] = 1.0
            ops = [o for o in df["operation"].astype(str).unique() if o not in ("before", "after", "idle")]
            _, tot, summ = extract_timings_and_flags(df, ops, pred_col="pred_clean")
            for r in tot.itertuples(index=False):
                rows.append(
                    {
                        "station": st.upper(),
                        "cycle": tag,
                        "short_cycle": tag.replace(f"{st}_", ""),
                        "operation": r.operation,
                        "elapsed_sec": r.elapsed_sec,
                        "total_asm_sec": summ["total_assembly_sec"],
                        "active_sec": summ["active_work_sec"],
                        "idle_sec": summ["idle_sec"],
                    }
                )
    return pd.DataFrame(rows)


def compute_ws10_final_loco_details() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-run WS10 final config (Pose + 16-D VideoMAE) LOCO to capture per-frame CM and best timeline."""
    cfg = STATION_CONFIGS["ws10"]
    cycles = cfg["cycles"]
    ordered_active = cfg["ordered_active"]
    loaded = {tag: load_station_cycle("ws10", tag) for tag, _ in cycles}
    vmae_by_tag = {tag: np.load(f"outputs/ws10/{tag}_videomae_768.npy").astype(np.float32) for tag, _ in cycles}

    all_ops = set()
    for _, _, ops, _, _ in loaded.values():
        all_ops |= set(ops)
    op_priority = ["before"] + ordered_active + ["idle", "after"]
    classes = [c for c in op_priority if c in all_ops] + sorted(all_ops - set(op_priority))
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    min_frames_by_op: dict[str, int] = {"idle": 30}
    for tag, _ in cycles:
        _, mins = get_station_order_and_min_durations(Path(f"outputs/ws10/{tag}_step1_labels.csv"))
        for k, v in mins.items():
            min_frames_by_op[k] = min(min_frames_by_op.get(k, v), v)

    cm_rows = []
    best_timeline = None
    for hold_tag, _ in cycles:
        train_tags = [t for t, _ in cycles if t != hold_tag]
        vm, vs, proj = fit_vmae_pca([vmae_by_tag[t] for t in train_tags], vmae_dim=16)
        fold_data = {}
        for t in [hold_tag] + train_tags:
            df_t, X_t, ops_t, ts_t, fcols_t = loaded[t]
            df_c, X_c, fcols_c = append_vmae_proj(df_t, X_t, vmae_by_tag[t], vm, vs, proj, fcols_t)
            fold_data[t] = (df_c, X_c, ops_t, ts_t, fcols_c)

        train_items = [
            (fold_data[t][1], np.array([cls_to_idx[op] for op in fold_data[t][2]], dtype=np.int64))
            for t in train_tags
        ]
        model, mean, std = train_mstcn_multi(
            train_items, num_classes=len(classes), dropout=0.55, epochs=150, augment=True
        )
        probs = predict_mstcn(model, mean, std, fold_data[hold_tag][1])
        probs_med = median_filter_probs(probs, kernel=5)
        vit = viterbi_station_order(
            probs_med, classes=classes, ordered_active=ordered_active, allow_skip=True, allow_repeat=True
        )
        clean_pred, _ = merge_short_segments(
            vit, probs=probs_med, classes=classes, min_frames_by_op=min_frames_by_op, ratio=0.5
        )
        gt_ops = fold_data[hold_tag][2]
        ts = fold_data[hold_tag][3]
        for g, p in zip(gt_ops, clean_pred):
            cm_rows.append((str(g), str(p)))
        if hold_tag == "ws10_u124_morning":
            best_timeline = pd.DataFrame({"t": ts, "gt": gt_ops, "pred": clean_pred})

    cm_df = pd.DataFrame(cm_rows, columns=["gt", "pred"])
    return cm_df, best_timeline


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    art_reports = ARTIFACT_DIR / "reports"
    art_reports.mkdir(parents=True, exist_ok=True)

    var_df = collect_variability_data()
    report_json = json.loads(Path("models/training_report.json").read_text(encoding="utf-8"))

    # --- Figure 1: Training Set Elapsed Time Variability ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    cyc_df = var_df[["station", "cycle", "short_cycle", "active_sec", "idle_sec", "total_asm_sec"]].drop_duplicates()
    cyc_df["label"] = cyc_df["station"] + " " + cyc_df["short_cycle"]
    x = np.arange(len(cyc_df))
    st_colors = {"WS10": "#2b6cb0", "WS20": "#2f855a", "WS30": "#b7791f"}
    colors = [st_colors[s] for s in cyc_df["station"]]

    ax1.bar(x, cyc_df["active_sec"], color=colors, label="Active work")
    ax1.bar(x, cyc_df["idle_sec"], bottom=cyc_df["active_sec"], color="#cbd5e0", hatch="//", edgecolor="#718096", label="Idle / gap")
    for xi, tot in zip(x, cyc_df["total_asm_sec"]):
        ax1.text(xi, tot + 6, f"{int(tot)}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cyc_df["label"], rotation=35, ha="right", fontsize=8.5)
    ax1.set_ylabel("Total Assembly Time (seconds)")
    ax1.set_title("A. Cycle Time Variability Across All 11 Sessions")
    ax1.set_ylim(0, 445)
    ax1.legend(loc="upper left", frameon=False)

    ws10_ops = var_df[(var_df["station"] == "WS10") & (~var_df["operation"].isin(["before", "after", "idle", "10"]))]
    op_order = ["30", "20", "40", "50", "60", "70"]
    op_mins, op_maxs = [], []
    for idx, op in enumerate(op_order):
        sub = ws10_ops[ws10_ops["operation"] == op]
        vals = sub["elapsed_sec"].to_numpy()
        op_mins.append(vals.min())
        op_maxs.append(vals.max())
        ax2.vlines(idx, vals.min(), vals.max(), color="#2b6cb0", linewidth=4, alpha=0.35)
        ax2.scatter([idx] * len(vals), vals, color="#1a365d", zorder=3, s=45)
        ax2.text(idx + 0.12, vals.max(), f"{int(vals.min())}–{int(vals.max())}s", fontsize=8.5, va="center")
    ax2.set_xticks(range(len(op_order)))
    ax2.set_xticklabels([f"Op {o}" for o in op_order])
    ax2.set_ylabel("Operation Elapsed Time (seconds)")
    ax2.set_title("B. WS10 Per-Operation Duration Spread (4 Cycles)")
    ax2.set_ylim(0, 88)

    plt.tight_layout()
    fig.savefig(out_dir / "fig1_elapsed_variability.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: Model & Feature Comparison (LOCO Held-Out) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    stations = ["WS10", "WS20", "WS30"]
    dtw_vals = [report_json[s.lower()]["loco_mean_dtw_vmae"] for s in stations]
    pose_vals = [report_json[s.lower()]["loco_mean_pose_only"] for s in stations]
    vmae_vals = [report_json[s.lower()]["loco_mean_pose_vmae"] for s in stations]
    sx = np.arange(len(stations))
    w = 0.25
    b1 = ax1.bar(sx - w, dtw_vals, width=w, color="#a0aec0", label="DTW + VideoMAE")
    b2 = ax1.bar(sx, pose_vals, width=w, color="#4299e1", label="MS-TCN (Pose only)")
    b3 = ax1.bar(sx + w, vmae_vals, width=w, color="#2b6cb0", label="MS-TCN (Pose + VideoMAE)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=8.5)
    ax1.set_xticks(sx)
    ax1.set_xticklabels(["WS10 (4 cycles)", "WS20 (2 cycles)", "WS30 (3 cycles)"])
    ax1.set_ylabel("Held-Out Frame Accuracy (%)")
    ax1.set_ylim(0, 92)
    ax1.set_title("A. Held-Out Accuracy by Station & Method")
    ax1.legend(frameon=False, loc="upper right")

    ws10_folds = report_json["ws10"]["folds"]
    f_names = [f["held_out"].replace("ws10_", "") for f in ws10_folds["pose_vmae"]]
    fx = np.arange(len(f_names))
    f_dtw = [f["clean_acc"] for f in ws10_folds["dtw_vmae"]]
    f_pose = [f["clean_acc"] for f in ws10_folds["pose_only"]]
    f_vmae = [f["clean_acc"] for f in ws10_folds["pose_vmae"]]
    ax2.bar(fx - w, f_dtw, width=w, color="#a0aec0", label="DTW + VideoMAE")
    ax2.bar(fx, f_pose, width=w, color="#4299e1", label="MS-TCN Pose")
    ax2.bar(fx + w, f_vmae, width=w, color="#2b6cb0", label="MS-TCN Pose+VideoMAE")
    for bars in (ax2.containers[0], ax2.containers[1], ax2.containers[2]):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", fontsize=8)
    ax2.set_xticks(fx)
    ax2.set_xticklabels(f_names, rotation=20, ha="right")
    ax2.set_ylabel("Held-Out Frame Accuracy (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("B. WS10 Per-Cycle Held-Out Accuracy")

    plt.tight_layout()
    fig.savefig(out_dir / "fig2_model_comparison.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: Test-Set Errors Across All Held-Out Cycles ---
    err_rows = []
    for st in ("ws10", "ws20", "ws30"):
        sel_key = "pose_vmae" if report_json[st]["selected_mode"] == "pose+videomae" else "pose_only"
        for f in report_json[st]["folds"][sel_key]:
            err_rows.append(
                {
                    "station": st.upper(),
                    "cycle": f["held_out"].replace("_", " "),
                    "abs_tot_err": abs(f["total_time_err_s"]),
                    "tot_err": f["total_time_err_s"],
                    "op_mae": f["op_mae_s"],
                }
            )
    err_df = pd.DataFrame(err_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ex = np.arange(len(err_df))
    ecolors = [st_colors[s] for s in err_df["station"]]
    ax1.bar(ex, err_df["abs_tot_err"], color=ecolors)
    for xi, (ae, se) in enumerate(zip(err_df["abs_tot_err"], err_df["tot_err"])):
        ax1.text(xi, ae + 0.3, f"{se:+.1f}s", ha="center", fontsize=8.5, fontweight="bold")
    ax1.axhline(1.0, color="#e53e3e", linestyle="--", linewidth=1, label="1.0s Excel rounding tol.")
    ax1.set_xticks(ex)
    ax1.set_xticklabels(err_df["cycle"], rotation=32, ha="right", fontsize=8.5)
    ax1.set_ylabel("Absolute Total Time Error (seconds)")
    ax1.set_ylim(0, 16.5)
    ax1.set_title("A. Test-Set Total Assembly Time Error")
    ax1.legend(frameon=False)

    ax2.bar(ex, err_df["op_mae"], color=ecolors)
    for xi, mae in enumerate(err_df["op_mae"]):
        ax2.text(xi, mae + 0.7, f"{mae:.1f}s", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(ex)
    ax2.set_xticklabels(err_df["cycle"], rotation=32, ha="right", fontsize=8.5)
    ax2.set_ylabel("Mean Operation Elapsed Error (MAE, sec)")
    ax2.set_ylim(0, 41)
    ax2.set_title("B. Test-Set Mean Operation Duration Error")

    plt.tight_layout()
    fig.savefig(out_dir / "fig3_test_errors.png", dpi=180)
    plt.close(fig)

    # --- Figure 4: WS10 Held-Out Confusion Matrix & Best Timeline ---
    cm_df, best_tl = compute_ws10_final_loco_details()
    ops_order = ["before", "10", "30", "20", "40", "50", "60", "70", "idle", "after"]
    present_gt = [o for o in ops_order if o in set(cm_df["gt"])]
    present_pr = [o for o in ops_order if o in set(cm_df["pred"])]
    ct = pd.crosstab(cm_df["gt"], cm_df["pred"], normalize="index").reindex(index=present_gt, columns=present_pr, fill_value=0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    im = ax1.imshow(ct.to_numpy(), cmap="Blues", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(len(present_pr)))
    ax1.set_xticklabels(present_pr)
    ax1.set_yticks(range(len(present_gt)))
    ax1.set_yticklabels(present_gt)
    ax1.set_xlabel("Predicted Operation")
    ax1.set_ylabel("Ground Truth (Excel)")
    ax1.set_title("A. WS10 Held-Out Confusion Matrix (4 Cycles)")
    mat = ct.to_numpy()
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if v >= 0.01:
                ax1.text(j, i, f"{v*100:.0f}%", ha="center", va="center", color=("white" if v > 0.5 else "black"), fontsize=8)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # Timeline comparison on best held-out cycle (ws10_u124_morning)
    palette = {
        "before": "#cbd5e0", "30": "#3182ce", "20": "#38a169",
        "40": "#d69e2e", "50": "#dd6b20", "60": "#805ad5", "70": "#e53e3e", "after": "#718096",
    }
    t_arr = best_tl["t"].to_numpy()
    dt = 0.2
    for row_y, col_name, lbl in [(1.0, "gt", "Excel GT"), (0.0, "pred", "Model Pred")]:
        vals = best_tl[col_name].astype(str).tolist()
        i = 0
        while i < len(vals):
            j = i
            while j < len(vals) and vals[j] == vals[i]:
                j += 1
            op = vals[i]
            t0, t1 = t_arr[i], t_arr[j - 1] + dt
            ax2.barh(row_y, t1 - t0, left=t0, height=0.55, color=palette.get(op, "#a0aec0"), edgecolor="white")
            if (t1 - t0) >= 8:
                ax2.text((t0 + t1) / 2, row_y, op, ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
            i = j
    ax2.set_yticks([0.0, 1.0])
    ax2.set_yticklabels(["Model Pred", "Excel GT"])
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylim(-0.6, 1.6)
    ax2.set_title("B. WS10 U124 Morning Timeline (93.4% Acc)")

    plt.tight_layout()
    fig.savefig(out_dir / "fig4_ws10_confusion_and_timeline.png", dpi=180)
    plt.close(fig)

    # Copy charts to artifact directory for embedding in the user-facing artifact report
    for img in out_dir.glob("*.png"):
        shutil.copy(img, art_reports / img.name)
    print("Generated all 4 report charts in reports/ and copied to artifact reports/.")


if __name__ == "__main__":
    main()
