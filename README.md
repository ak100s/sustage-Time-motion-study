# Car Door Assembly Operation Timing (sustAGE)

Automated pipeline that tracks factory assembly operators from video, predicts operation timelines (`MS-TCN` and `Subsequence DTW`), and measures per-operation and total cycle times across **Station 10 (WS10)**, **Station 20 (WS20)**, and **Station 30 (WS30)**.

## Pipeline Overview

1. **Excel → Frame Labels (`step1_build_labels.py`)**: Samples video at **5 FPS** (`0.2 s` per frame), auto-detects Excel timestamp format (`MM.SS`, `M:SS`, or whole seconds) against `total Tt`, forward-fills merged operation cells, resolves overlaps, marks long gaps (`> 20 s`) as `idle`, and labels `before`/`after` boundaries.
2. **Operator Tracking (`step2_track_operator.py`, `botsort_operator.yaml`)**: Runs **YOLO11s-Pose + BoT-SORT** at 30 FPS, selects the foreground operator by `frames_present × median_area`, stitches sequential foreground IDs across occlusions, and saves visual verification strips.
3. **Conveyor-Invariant Features (`step3_build_features.py`, `step3b_extract_videomae.py`)**: Builds **60** hip-centered, scale-normalized upper-body pose/velocity/angle features plus **768-D Kinetics VideoMAE** embeddings (projected to **16 dims** via training-fold PCA) around the expanded operator crop.
4. **Temporal Modeling (`step4a_mstcn_pipeline.py`, `step4b_dtw.py`, `train_final_models.py`)**: Evaluates **Subsequence DTW** (`< 5` cycles baseline) and **2-stage MS-TCN** (`~102 s` receptive field, `dropout=0.55`, speed/noise augmentation) via Leave-One-Cycle-Out (LOCO) and exports per-station checkpoints under `models/`.
5. **Cleanup, Timing & Overlay (`step5_cleanup_predictions.py`, `step6_read_timings.py`, `step7_check_and_overlay.py`)**: Applies a `1 s` median filter, station-order Viterbi decoding, and short-segment merging; reads operation `start`/`end`/`elapsed` and total assembly times with automatic review flags (`missing_operations` / low confidence `< 0.60`), and renders MP4 overlays.

## Repository Structure

```text
├── step1_build_labels.py          # Excel annotations -> 5 FPS frame labels
├── step2_track_operator.py        # YOLO11s-Pose + BoT-SORT operator isolation
├── step3_build_features.py        # 60-D conveyor-invariant pose & motion features
├── step3b_extract_videomae.py     # 768-D VideoMAE embeddings around operator crop
├── step4a_mstcn_pipeline.py       # 2-stage MS-TCN training & timing pipeline
├── step4b_dtw.py                  # Bounded-slope Subsequence DTW alignment
├── step5_cleanup_predictions.py   # Median filter + station-order Viterbi + short merge
├── step6_read_timings.py          # Elapsed & total assembly times + review flags
├── step7_check_and_overlay.py     # Excel sanity check & MP4 overlay renderer
├── step8_ws10_loco_eval.py        # WS10 4-cycle LOCO benchmark
├── run_ws10_batch.py              # Batch runner for WS10 cycles
├── run_all_stations.py            # Batch runner for WS20 & WS30 cycles
├── train_final_models.py          # Multi-station LOCO benchmark & final model export
├── predict_video.py               # End-to-end inference CLI for any new video
├── generate_report_charts.py      # Chart generator for report visuals
├── build_word_report.py           # Word (.docx) report generator
├── botsort_operator.yaml          # BoT-SORT config tuned for stationary cameras
├── models/                        # Final trained checkpoints & training_report.json
├── reports/                       # Evaluation charts (PNG)
├── REPORT.md / REPORT.docx        # Concise project report with visuals & test errors
└── requirements.txt               # Python dependencies
```

## Setup

```bat
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
```

## Quick Inference on a Video

```bat
python predict_video.py --video "path\to\video.avi" --checkpoint models\ws10_final_model.pt --render-overlay
```

Swap `ws10_final_model.pt` for `ws20_final_model.pt` or `ws30_final_model.pt` depending on the workstation. Outputs (`*_op_totals.csv`, `*_segments.csv`, `*_summary.json`, `*_preds.csv`, and optional `*_overlay.mp4`) are written to `outputs/inference/`.

## Leave-One-Cycle-Out Benchmark Summary

| Station | Cycles | Selected Mode | Held-Out Frame Acc | Total-Time Error (`Pred − GT`) |
| :--- | :---: | :--- | :---: | :--- |
| **WS10** | 4 | MS-TCN (`Pose + VideoMAE`) | **74.0%** (`52.6%–93.4%`) | `+1.4 s, +1.8 s, -1.6 s, +3.4 s` |
| **WS20** | 2 | MS-TCN (`Pose + VideoMAE`) | **33.1%** (`22.5% / 43.7%`) | `+13.4 s, +1.2 s` |
| **WS30** | 3 | MS-TCN (`Pose only`) | **53.3%** (`36.1%–70.0%`) | `-4.6 s, +0.8 s, +0.2 s` |

See [REPORT.md](REPORT.md) or [REPORT.docx](REPORT.docx) for training-set variability charts, confusion matrices, and detailed test errors.

## References & AI Usage

* **Ultralytics YOLO11-Pose & BoT-SORT (`yolo11s-pose.pt`, `ultralytics v8.4.236`):** Person tracking and 17-keypoint pose estimation (https://github.com/ultralytics/ultralytics).
* **VideoMAE (`MCG-NJU/videomae-base-finetuned-kinetics`):** Kinetics-pretrained video transformer for action/tool embeddings (https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics).
* **MS-TCN (`yabufarha/ms-tcn`):** Reference 2-stage dilated temporal CNN and Truncated-MSE smoothing loss (https://github.com/yabufarha/ms-tcn).
* **sustAGE Actions + Postures Dataset (ICS-FORTH, 2022):** Factory car-door assembly videos and MURI annotations (`ReadMe-Videos.txt`, Dr. Konstantinos Papoutsakis).
* **Use of AI:** An AI coding assistant (Antigravity) was used to interactively design, implement, debug, and document the pipeline, while pretrained AI models (`YOLO11s-Pose`, `VideoMAE`) and a custom-trained `MS-TCN` automated operation timing from video.
