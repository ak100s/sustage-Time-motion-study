"""Step 1: Convert a MURI Excel annotation sheet into per-frame labels for a sampled video."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import openpyxl
import pandas as pd


@dataclass(frozen=True)
class ActivityInterval:
    """Single timed activity parsed from the Excel sheet."""

    activity_id: int
    excel_row: int
    operation: str
    activity: str
    start_sec: float
    end_sec: float
    total_tt: float | None


def _is_colon_ts(val: object) -> bool:
    return isinstance(val, str) and ":" in val


def _to_float_or_colon_sec(val: object) -> tuple[bool, float]:
    """Return (is_colon_mmss, value_or_seconds)."""
    if isinstance(val, str):
        s = val.strip()
        if ":" in s:
            parts = s.split(":")
            if len(parts) == 2:
                return True, int(parts[0]) * 60 + float(parts[1])
        return False, float(s)
    return False, float(val)


def parse_mmss_to_sec(val: object) -> float:
    """Parse MURI MM.SS or M:SS notation (e.g. 5 -> 300s, 5.1 -> 310s, '7:47' -> 467s) into seconds."""
    is_colon, num = _to_float_or_colon_sec(val)
    if is_colon:
        return num
    formatted = f"{num:.2f}"
    minutes_str, seconds_str = formatted.split(".")
    return int(minutes_str) * 60 + int(seconds_str)


def detect_sheet_time_format(raw_rows: list[tuple]) -> str:
    """Try candidate timestamp formats (MM.SS/M:SS vs plain seconds) and keep the one matching total Tt."""
    if any(_is_colon_ts(ts) or _is_colon_ts(te) for _, _, _, ts, te, _ in raw_rows):
        return "mmss"

    mmss_hits = 0
    sec_hits = 0
    checked = 0
    has_small_decimals = False
    for _, _, _, ts, te, tt in raw_rows:
        _, f_ts = _to_float_or_colon_sec(ts)
        _, f_te = _to_float_or_colon_sec(te)
        if (0 < f_ts < 15 and not f_ts.is_integer()) or (0 < f_te < 15 and not f_te.is_integer()):
            has_small_decimals = True
        if ts is None or te is None or tt is None:
            continue
        checked += 1
        d_mmss = parse_mmss_to_sec(te) - parse_mmss_to_sec(ts)
        d_sec = f_te - f_ts
        if abs(d_mmss - float(tt)) <= 1.5:
            mmss_hits += 1
        if abs(d_sec - float(tt)) <= 1.5:
            sec_hits += 1
    if checked == 0:
        return "mmss" if has_small_decimals else "seconds"
    return "mmss" if mmss_hits >= sec_hits else "seconds"


def parse_row_mmss_with_tt(ts: object, te: object, tt: float | int | None) -> tuple[float, float]:
    """Parse MM.SS timestamps, fixing single-digit decimal typos (e.g. 0.4->0:04, 0.8->0:08) using total Tt."""
    s1 = parse_mmss_to_sec(ts)
    s2 = parse_mmss_to_sec(te)
    if _is_colon_ts(ts) or _is_colon_ts(te):
        return s1, s2
    _, f_ts = _to_float_or_colon_sec(ts)
    _, f_te = _to_float_or_colon_sec(te)
    if tt is not None and abs((s2 - s1) - float(tt)) > 2.0:
        if 0 < f_ts < 1.0 and 0 < f_te < 1.0:
            alt_s1 = f_ts * 10.0
            alt_s2 = f_te * 10.0
            if abs((alt_s2 - alt_s1) - float(tt)) <= 1.5:
                return alt_s1, alt_s2
    return s1, s2


def find_header_row(ws: openpyxl.worksheet.worksheet.Worksheet) -> int:
    """Locate the table header row containing 'ACTIVITY' and 'start ts'."""
    for row_idx in range(1, ws.max_row + 1):
        values = [str(ws.cell(row_idx, c).value or "").strip().lower() for c in range(1, 12)]
        if "activity" in values and "start ts" in values:
            return row_idx
    raise ValueError(f"Could not find header row in sheet '{ws.title}'")


def load_activity_intervals(xlsx_path: Path, map_op80_to_after: bool = True) -> list[ActivityInterval]:
    """Read timed activities and forward-filled operation codes from the Excel file."""
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb[wb.sheetnames[0]]
    header_row = find_header_row(ws)

    headers = {
        str(ws.cell(header_row, c).value or "").strip().lower(): c
        for c in range(1, 12)
        if ws.cell(header_row, c).value is not None
    }
    col_op = headers["operazione"]
    col_act = headers["activity"]
    col_ts = headers["start ts"]
    col_te = headers["end te"]
    col_tt = headers.get("total tt")

    raw_rows = []
    current_op: str | None = None
    for row_idx in range(header_row + 1, ws.max_row + 1):
        first_label = str(ws.cell(row_idx, 2).value or "").strip().upper()
        if first_label == "LEGENDA":
            break
        raw_op = ws.cell(row_idx, col_op).value
        if raw_op is not None and str(raw_op).strip():
            current_op = str(int(raw_op)) if isinstance(raw_op, (int, float)) else str(raw_op).strip()
        raw_act = ws.cell(row_idx, col_act).value
        raw_ts = ws.cell(row_idx, col_ts).value
        raw_te = ws.cell(row_idx, col_te).value
        raw_tt = ws.cell(row_idx, col_tt).value if col_tt else None
        if raw_act is None or raw_ts is None or raw_te is None:
            continue
        raw_rows.append((row_idx, current_op, " ".join(str(raw_act).split()), raw_ts, raw_te, raw_tt))

    if not raw_rows:
        raise ValueError(f"No timed intervals found in {xlsx_path}")

    # Fill missing leading operation code (e.g., U124_morning starts on trim panel = op 30 before op 20)
    if raw_rows[0][1] is None:
        inferred_op = "30" if "trim panel" in raw_rows[0][2].lower() else "10"
        raw_rows = [
            (r, op if op is not None else inferred_op, act, ts, te, tt)
            for (r, op, act, ts, te, tt) in raw_rows
        ]
        # Re-forward-fill after the first defined op
        last_op = raw_rows[0][1]
        fixed = []
        for r, op, act, ts, te, tt in raw_rows:
            if op is not None:
                last_op = op
            fixed.append((r, last_op, act, ts, te, tt))
        raw_rows = fixed

    time_fmt = detect_sheet_time_format(raw_rows)
    parsed_times: list[tuple[float, float]] = []
    for row_idx, op, clean_act, raw_ts, raw_te, raw_tt in raw_rows:
        if time_fmt == "mmss":
            parsed_times.append(parse_row_mmss_with_tt(raw_ts, raw_te, raw_tt))
        else:
            parsed_times.append((_to_float_or_colon_sec(raw_ts)[1], _to_float_or_colon_sec(raw_te)[1]))

    # Fix any early single-digit 0.X typo whose MM.SS end falls after the next row's fixed start (e.g. 0.3->0.4 before 4s->8s)
    if time_fmt == "mmss":
        for idx in range(len(raw_rows) - 2, -1, -1):
            _, _, _, raw_ts, raw_te, _ = raw_rows[idx]
            if _is_colon_ts(raw_ts) or _is_colon_ts(raw_te):
                continue
            s1, s2 = parsed_times[idx]
            next_s1 = parsed_times[idx + 1][0]
            _, f_ts = _to_float_or_colon_sec(raw_ts)
            _, f_te = _to_float_or_colon_sec(raw_te)
            if s2 > next_s1 + 0.5 and 0 < f_ts < 1.0 and 0 < f_te < 1.0:
                alt_s1, alt_s2 = f_ts * 10.0, f_te * 10.0
                if alt_s2 <= next_s1 + 0.5:
                    parsed_times[idx] = (alt_s1, alt_s2)

    intervals: list[ActivityInterval] = []
    activity_counter = 0

    for (row_idx, op, clean_act, raw_ts, raw_te, raw_tt), (start_sec, end_sec) in zip(raw_rows, parsed_times):
        if map_op80_to_after and op == "80":
            # Per end-of-assembly rule, "Move to the next trolley" (op 80) marks the start of 'after'.
            continue

        if end_sec < start_sec:
            raise ValueError(f"Row {row_idx} in {xlsx_path.name} has end_sec ({end_sec}) < start_sec ({start_sec}).")

        activity_counter += 1
        intervals.append(
            ActivityInterval(
                activity_id=activity_counter,
                excel_row=row_idx,
                operation=str(op),
                activity=clean_act,
                start_sec=start_sec,
                end_sec=end_sec,
                total_tt=float(raw_tt) if raw_tt is not None else None,
            )
        )

    if not intervals:
        raise ValueError(f"No active timed intervals found in {xlsx_path}")
    return intervals


def get_video_metadata(video_path: Path) -> tuple[float, int]:
    """Return (fps, total_frame_count) for the given video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if fps <= 0 or total_frames <= 0:
        raise RuntimeError(f"Invalid video metadata: fps={fps}, frames={total_frames}")
    return fps, total_frames


def build_frame_label_table(
    video_path: Path,
    xlsx_path: Path,
    sample_fps: float = 5.0,
    buffer_sec: float = 10.0,
    full_video: bool = False,
    idle_gap_sec: float = 5.0,
    map_op80_to_after: bool = True,
) -> pd.DataFrame:
    """Sample frames from the video and assign operation and activity labels."""
    video_fps, total_frames = get_video_metadata(video_path)
    duration_sec = total_frames / video_fps
    intervals = load_activity_intervals(xlsx_path, map_op80_to_after=map_op80_to_after)

    first_start = min(iv.start_sec for iv in intervals)
    last_end = max(iv.end_sec for iv in intervals)

    if full_video:
        win_start_sec = 0.0
        win_end_sec = duration_sec
    else:
        win_start_sec = max(0.0, first_start - buffer_sec)
        win_end_sec = min(duration_sec, last_end + buffer_sec)

    stride = max(1, round(video_fps / sample_fps))
    start_frame = int(round(win_start_sec * video_fps))
    end_frame = min(total_frames - 1, int(round(win_end_sec * video_fps)))

    frame_indices = list(range(start_frame, end_frame + 1, stride))
    timestamps = [idx / video_fps for idx in frame_indices]

    assigned: list[ActivityInterval | None] = [None] * len(frame_indices)
    for iv in intervals:
        for i, t in enumerate(timestamps):
            # Half-open [start, end) lets adjacent activities align cleanly;
            # iterating in row order ensures later overlapping activities win.
            if iv.start_sec <= t < iv.end_sec:
                assigned[i] = iv

    # Precompute contiguous gap lengths inside [first_start, last_end) so long gaps become 'idle'.
    gap_duration_at: dict[int, float] = {}
    i = 0
    while i < len(frame_indices):
        t = timestamps[i]
        if first_start <= t < last_end and assigned[i] is None:
            j = i
            while j < len(frame_indices) and first_start <= timestamps[j] < last_end and assigned[j] is None:
                j += 1
            dur = (j - i) / sample_fps
            for k in range(i, j):
                gap_duration_at[k] = dur
            i = j
        else:
            i += 1

    rows = []
    prev_iv: ActivityInterval | None = None
    for idx_in_list, (frame_idx, t, iv) in enumerate(zip(frame_indices, timestamps, assigned)):
        if t < first_start:
            op = "before"
            act_id: int | str = "before"
            act_text = "before"
            excel_row: int | None = None
            is_gap = False
        elif t >= last_end:
            op = "after"
            act_id = "after"
            act_text = "after"
            excel_row = None
            is_gap = False
        elif iv is not None:
            op = iv.operation
            act_id = iv.activity_id
            act_text = iv.activity
            excel_row = iv.excel_row
            is_gap = False
            prev_iv = iv
        else:
            if prev_iv is None:
                raise RuntimeError(f"Unassigned frame at t={t:.2f}s with no previous activity.")
            is_gap = True
            if idle_gap_sec > 0 and gap_duration_at.get(idx_in_list, 0.0) > idle_gap_sec:
                op = "idle"
                act_id = "idle"
                act_text = "idle"
                excel_row = None
            else:
                op = prev_iv.operation
                act_id = prev_iv.activity_id
                act_text = prev_iv.activity
                excel_row = prev_iv.excel_row

        rows.append(
            {
                "frame_idx": frame_idx,
                "timestamp_sec": round(t, 3),
                "operation": op,
                "activity_id": act_id,
                "activity": act_text,
                "excel_row": excel_row,
                "is_gap": is_gap,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate per-frame operation & activity labels.")
    parser.add_argument(
        "--video",
        type=Path,
        default=Path(
            r"C:\Code Files\Video_Analytics\sustAGE Actions+Postures videos"
            r"\sustAGE_Station10_User123\1.May24_User_123_WS10_afternoon_cycles_L_view.avi"
        ),
    )
    parser.add_argument(
        "--excel",
        type=Path,
        default=Path(
            r"C:\Code Files\Video_Analytics\sustAGE Actions+Postures videos"
            r"\sustAGE_Station10_User123\1.MURI_SustAGE_WS10_User123_afternoon_Eng.xlsx"
        ),
    )
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--buffer-sec", type=float, default=10.0)
    parser.add_argument("--idle-gap-sec", type=float, default=5.0, help="Gaps longer than this become 'idle' (0 disables)")
    parser.add_argument("--full-video", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/step1_ws10_u123_afternoon_labels_5fps.csv"),
    )
    args = parser.parse_args()

    df = build_frame_label_table(
        video_path=args.video,
        xlsx_path=args.excel,
        sample_fps=args.sample_fps,
        buffer_sec=args.buffer_sec,
        full_video=args.full_video,
        idle_gap_sec=args.idle_gap_sec,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Saved {len(df)} sampled frames to {args.out}")
    print(f"Time span: {df['timestamp_sec'].min():.2f}s -> {df['timestamp_sec'].max():.2f}s")
    print(f"Gap-filled frames: {int(df['is_gap'].sum())} ({df['is_gap'].mean()*100:.1f}%)")
    print("\nFrames per operation:")
    print(df["operation"].value_counts().sort_index().to_string())
    print(f"\nUnique activity_id values (including before/after): {df['activity_id'].nunique()}")


if __name__ == "__main__":
    main()
