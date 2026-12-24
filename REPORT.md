# Assembly Operation Timing — Project Report

## 1. Goal & Pipeline Overview
This project measures **how long each car-door assembly operation takes** and the **total assembly time** directly from factory video, even as the cart moves on a conveyor belt and coworkers pass by.

1. **Excel → Frame Labels (`step1_build_labels.py`):** Sampled videos at **5 FPS** (`0.2 s` per frame), parsed mixed Excel time formats (`MM.SS`, `M:SS`, whole seconds), kept the later label on overlaps, forward-filled short gaps, marked long gaps (`> 20 s`) as `idle`, and labeled edges `before` / `after`.
2. **Find the Right Operator (`step2_track_operator.py`):** Tracked all people with **YOLO11s-Pose + BoT-SORT**, stitched foreground IDs, ignored smaller background workers, and forward-filled missing poses.
3. **Conveyor-Invariant Features (`step3_build_features.py`, `step3b_extract_videomae.py`):** Built **60 pose features** (upper-body joints centered at hips and scaled by body size, joint speeds, walking speed, posture angles, missing flags — no fixed room `(x, y)` coordinates) plus **16-D VideoMAE** motion/tool cues around the worker.
4. **Sequence Prediction (`step4a`, `step4b`, `train_final_models.py`):** Compared **DTW** (`< 5` cycles baseline) against **MS-TCN** (~102 s context window, strong dropout, speed/noise augmentation).
5. **Cleanup & Timing (`step5`, `step6`, `step7`):** Applied a `1 s` median filter, station-order Viterbi decoding, and short-segment merging; extracted operation `start`, `end`, `elapsed`, and total assembly times with automatic review flags (`missing_operations` / low confidence `< 0.60`).

---

## 2. Variability of Elapsed Time Across Training Sets
Assembly durations vary sharply across shifts and workers, so fixed time assumptions fail:

* **WS10 (4 cycles):** Total time spans **`195 s – 282 s`** (`1.45×` spread). Active work varies from `195 s` to `282 s`; `U123 afternoon` also has a `52 s` idle pause. Individual operations vary up to **4.75×** (`Op 50`: `4–19 s`, `Op 70`: `13–59 s`, `Op 40`: `41–74 s`).
* **WS20 (4 cycles):** Total time spans **`147 s – 395 s`** (`2.7×` spread), including a `55 s` idle pause in `U127 morning`.
* **WS30 (3 cycles):** Total time spans **`138 s – 208 s`** (`1.51×` spread).

![Training set cycle time and WS10 operation variability](reports/fig1_elapsed_variability.png)

---

## 3. Model Selection & Test-Set Errors (Leave-One-Cycle-Out)
Every model was tested on **unseen held-out cycles** (train on all other cycles of that station, test on the left-out cycle).

| Station | Final Model Choice | Train Acc | Held-Out Frame Acc | Total-Time Error (`Pred − GT`) | Mean Op Duration MAE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **WS10** (4 cycles) | MS-TCN (`Pose + VideoMAE`) | `99.5%` | **`74.0%`** (`52.6% – 93.4%`) | **`+1.4 s, +1.8 s, -1.6 s, +3.4 s`** | `2.97 s – 34.53 s` |
| **WS20** (2 clean cycles) | MS-TCN (`Pose + VideoMAE`) | `98.0%` | **`33.1%`** (`22.5% / 43.7%`) | `+13.4 s, +1.2 s` | `15.60 s – 30.38 s` |
| **WS30** (3 cycles) | MS-TCN (`Pose only`) | `98.8%` | **`53.3%`** (`36.1% – 70.0%`) | **`-4.6 s, +0.8 s, +0.2 s`** | `7.66 s – 34.97 s` |

![Model comparison across stations and WS10 cycles](reports/fig2_model_comparison.png)

![Held-out test-set total assembly time and per-operation duration errors](reports/fig3_test_errors.png)

![WS10 held-out confusion matrix and sample timeline](reports/fig4_ws10_confusion_and_timeline.png)

### What the Test Errors Show
1. **Total assembly time is already accurate on WS10 & WS30:** Held-out total-cycle errors stay within **`0.2 s – 4.6 s`** (`+0.2 s` and `+0.8 s` on two WS30 cycles; `1.4–3.4 s` on WS10).
2. **VideoMAE fixed WS10 tool/part confusion:** Adding VideoMAE lifted `Op 50` (outer panel) recall and raised WS10 held-out accuracy from `67.8%` (pose-only) to **`74.0%`** (reaching **`93.4%`** with **`2.97 s`** operation MAE on `U124 morning`).
3. **Why WS20 accuracy is lower (`33.1%`):** On WS20's `outer_camera`, the car door blocks `58% – 89%` of worker poses, and `U127`'s Excels used different operation codes than `U124`, leaving only 2 consistent cycles (`1` training cycle per test fold).
4. **Why `idle` / `Op 10` score 0% in WS10 LOCO:** Both appear in only **one** cycle (`U123 afternoon`), so no held-out training split ever sees them.

---

## 4. Saved Models & Usage
* **Checkpoints:** [ws10_final_model.pt](models/ws10_final_model.pt), [ws20_final_model.pt](models/ws20_final_model.pt), [ws30_final_model.pt](models/ws30_final_model.pt)
* **Run on any new video:**
  ```bat
  C:\venvs\sustage\Scripts\python.exe predict_video.py --video "<video.avi>" --checkpoint models\ws10_final_model.pt --render-overlay
  ```
