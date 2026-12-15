import argparse
import csv
import json
import subprocess
import math
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace

# COCO class IDs: 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = [2, 3, 5, 7]


def build_homography(src_pts: list, width_m: float, length_m: float) -> np.ndarray:
    """Map 4 clicked pixel corners (TL, TR, BR, BL) to real-world metres."""
    src = np.array(src_pts, dtype=np.float32)
    dst = np.array(
        [[0.0, 0.0], [width_m, 0.0], [width_m, length_m], [0.0, length_m]],
        dtype=np.float32,
    )
    H, _ = cv2.findHomography(src, dst)
    return H


def px_to_metres(H: np.ndarray, x_px: float, y_px: float) -> tuple[float, float]:
    """Project one image point (bottom-centre of bbox) onto the ground plane in metres."""
    pt = np.array([[[x_px, y_px]]], dtype=np.float32)
    warped = cv2.perspectiveTransform(pt, H)[0][0]
    return float(warped[0]), float(warped[1])


def is_duplicate_frame(frame: np.ndarray, prev_small: np.ndarray | None, thresh: float) -> tuple[bool, np.ndarray]:
    """Detect frozen/duplicated frames via tiny downsampled grayscale mean abs diff."""
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
    if prev_small is None:
        return False, small
    diff = float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
    return diff < thresh, small


def make_tracker(nominal_fps: float, lost_buffer_sec: float, match_thresh: float) -> BYTETracker:
    """
    Our own ByteTrack instance, stepped ONCE PER REAL FRAME INTERVAL.

    We call it ourselves (not via model.track) because Ultralytics skips the tracker
    on frames with no detections. We need to step it through frozen and missing
    frames too, so the Kalman filter keeps moving each car at its last velocity and
    the car keeps its ID when it reappears. track_buffer is therefore in frames =
    seconds x fps.
    """
    args = IterableSimpleNamespace(
        tracker_type="bytetrack",
        track_high_thresh=0.25,
        track_low_thresh=0.10,
        new_track_thresh=0.25,
        track_buffer=max(1, round(lost_buffer_sec * nominal_fps)),
        match_thresh=match_thresh,
        fuse_score=True,
    )
    return BYTETracker(args=args, frame_rate=30)  # frame_rate=30 keeps track_buffer as a raw frame count


def measure_fps(video_path: str) -> float:
    """Real frame rate = 1 / the usual time step between frames.

    The container's fps can be an AVERAGE that already includes dropped frames
    (video_3 reports 20.15 fps although it was filmed at 25), which would make us
    undercount the missing frames.
    """
    cap = cv2.VideoCapture(video_path)
    stamps = []
    while cap.grab():
        stamps.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    steps = np.diff(stamps)
    return 1000.0 / float(np.median(steps[steps > 0]))


def in_zone(zone: np.ndarray | None, x: float, y: float) -> bool:
    """True if the point is inside the speed zone polygon (or there is no zone)."""
    return zone is None or cv2.pointPolygonTest(zone, (float(x), float(y)), False) >= 0


def update_speed(
    history: deque,
    t_sec: float,
    xm: float,
    ym: float,
    smooth_window_sec: float,
    max_valid_kmh: float,
) -> float | None:
    """
    Compute smoothed speed over ~smooth_window_sec using real timestamps.
    Keeps at least one anchor point prior to the window so dropped-frame gaps
    still compute distance / true elapsed seconds accurately.
    """
    history.append((t_sec, xm, ym))
    while len(history) > 2 and (t_sec - history[1][0]) >= smooth_window_sec:
        history.popleft()

    t_old, x_old, y_old = history[0]
    dt = t_sec - t_old
    if dt < 0.35:
        return None

    dist_m = math.hypot(xm - x_old, ym - y_old)
    kmh = (dist_m / dt) * 3.6
    if kmh > max_valid_kmh:
        return None
    return kmh


def draw_box(frame: np.ndarray, box: tuple[int, int, int, int], text: str) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), (0, 220, 0), -1)
    cv2.putText(frame, text, (x1 + 3, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)


def process_video(video_key: str, cfg: dict, base_dir: Path) -> dict:
    v_cfg = cfg["videos"][video_key]
    video_path = str((base_dir / v_cfg["path"]).resolve())
    out_dir = base_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nominal_fps = measure_fps(video_path)

    raw_mp4 = out_dir / f"{video_key}_raw.mp4"
    out_mp4 = out_dir / f"{video_key}_out.mp4"
    out_csv = out_dir / f"{video_key}_summary.csv"
    tracks_csv = out_dir / f"{video_key}_tracks.csv"  # one row per vehicle per processed frame
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), nominal_fps, (w, h))

    H = build_homography(v_cfg["src_pts"], v_cfg["rect_width_m"], v_cfg["rect_length_m"])
    zone = np.array(v_cfg["speed_zone"], dtype=np.float32) if v_cfg.get("speed_zone") else None
    tracker = make_tracker(nominal_fps, cfg["lost_buffer_sec"], cfg.get("match_thresh", 0.8))
    model = YOLO(cfg["model"])

    histories: dict[int, deque] = defaultdict(deque)
    records: dict[int, dict] = {}
    track_rows: list[list] = []
    prev_small = None
    prev_t_sec = None
    last_annotated = None
    empty = None  # a zero-row detections object, used to step the tracker through gaps
    frame_count = dup_count = missing_count = 0
    max_gap_sec = 0.0
    t_wall_start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_count += 1

        # Real time of this frame from its timestamp, never frame_index / fps.
        t_sec = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        if prev_t_sec is not None and t_sec <= prev_t_sec:
            t_sec = prev_t_sec + 1.0 / nominal_fps

        # Frames MISSING from the file (timestamp jumps): step the tracker through
        # them with no detections and repeat the last frame so the output video
        # keeps real time.
        if prev_t_sec is not None:
            gap = t_sec - prev_t_sec
            max_gap_sec = max(max_gap_sec, gap)
            n_missing = max(0, round(gap * nominal_fps) - 1)
            missing_count += n_missing
            for _ in range(n_missing):
                if empty is not None:
                    tracker.update(empty, frame)
                if last_annotated is not None:
                    writer.write(last_annotated)
        prev_t_sec = t_sec

        # FROZEN frames (an exact copy of the previous one): no new information.
        # Step the tracker forward one empty frame and re-show the last output.
        is_dup, prev_small = is_duplicate_frame(frame, prev_small, cfg["dup_pixel_thresh"])
        if is_dup and last_annotated is not None:
            dup_count += 1
            if empty is not None:
                tracker.update(empty, frame)
            writer.write(last_annotated)
            continue

        res = model.predict(frame, classes=VEHICLE_CLASSES, conf=cfg["conf_thresh"], verbose=False)[0]
        det = res.boxes.cpu().numpy()
        if empty is None:
            empty = det[np.zeros(0, dtype=int)]
        tracks = tracker.update(det, frame)  # rows: x1, y1, x2, y2, id, score, cls, idx

        annotated = frame.copy()
        if zone is not None:
            cv2.polylines(annotated, [zone.astype(np.int32)], True, (255, 200, 0), 2)
        for x1, y1, x2, y2, tid, _score, cid, _idx in tracks:
            tid, cls_name = int(tid), res.names[int(cid)]
            foot_x, foot_y = (x1 + x2) / 2.0, float(y2)  # bottom-centre = where the car meets the road
            kmh = None
            # A box cut off by the frame edge has a fake bottom, which would look like
            # the vehicle stopping, so measure speed only when the box is fully in view.
            cut_off = x1 <= 2 or y2 >= h - 3 or x2 >= w - 3
            zoned = in_zone(zone, foot_x, foot_y) and not cut_off
            if zoned:
                xm, ym = px_to_metres(H, foot_x, foot_y)
                kmh = update_speed(histories[tid], t_sec, xm, ym, cfg["smooth_window_sec"], cfg["max_valid_kmh"])
            else:
                histories[tid].clear()  # restart the speed window when the car re-enters the zone

            rec = records.setdefault(tid, {"class": cls_name, "t_in": t_sec, "t_out": t_sec, "speeds": []})
            rec["t_out"] = t_sec
            if kmh is not None:
                rec["speeds"].append(kmh)
            track_rows.append([f"{t_sec:.3f}", tid, cls_name, *(f"{v:.1f}" for v in (x1, y1, x2, y2)),
                               int(zoned), "" if kmh is None else f"{kmh:.1f}"])
            speed_txt = f"{kmh:.0f} km/h" if kmh is not None else "--"
            draw_box(annotated, tuple(map(int, (x1, y1, x2, y2))), f"#{tid} {cls_name} {speed_txt}")

        last_annotated = annotated
        writer.write(annotated)

    cap.release()
    writer.release()
    elapsed = time.perf_counter() - t_wall_start

    # Re-encode to H.264 so it plays everywhere; same size and fps.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw_mp4), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "23", str(out_mp4)], check=True)
    raw_mp4.unlink()

    with tracks_csv.open("w", newline="") as f:
        tw = csv.writer(f)
        tw.writerow(["t_sec", "id", "class", "x1", "y1", "x2", "y2", "in_zone", "kmh"])
        tw.writerows(track_rows)

    kept = 0
    with out_csv.open("w", newline="") as f:
        csv_w = csv.writer(f)
        csv_w.writerow(["id", "class", "t_in", "t_out", "n_speed_samples", "avg_kmh", "median_kmh", "max_kmh"])
        for tid, r in sorted(records.items()):
            if r["t_out"] - r["t_in"] < cfg["min_track_duration_sec"] or not r["speeds"]:
                continue
            sp = np.array(r["speeds"])
            csv_w.writerow([tid, r["class"], f"{r['t_in']:.2f}", f"{r['t_out']:.2f}", len(sp),
                            f"{sp.mean():.1f}", f"{np.median(sp):.1f}", f"{sp.max():.1f}"])
            kept += 1

    stats = {
        "video": video_key, "frames_read": frame_count, "nominal_fps": round(nominal_fps, 3),
        "frozen_frames": dup_count, "missing_frames": missing_count, "max_gap_sec": round(max_gap_sec, 3),
        "track_ids_created": len(records), "vehicles_with_speed": kept,
        "processing_fps": round(frame_count / max(elapsed, 1e-6), 2), "hardware": hardware_name(),
    }
    (out_dir / f"{video_key}_run_info.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))
    print(f"  -> {out_mp4}\n  -> {out_csv}")
    return stats


def hardware_name() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        import platform
        return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", default=["video_1"], help="Keys from config.yaml")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    for key in args.videos:
        process_video(key, cfg, cfg_path.parent)


if __name__ == "__main__":
    main()