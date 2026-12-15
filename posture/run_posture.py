"""Posture pipeline: video in -> annotated video + per-frame CSV + per-person timeline.

Steps per frame:
  1. YOLO11-pose finds every person (box) and their 17 keypoints in one pass.
  2. ByteTrack gives each person a stable ID across frames.
  3. posture_rules.classify() turns the keypoints into a label + confidence.
  4. A short per-person vote over the last ~0.5 s removes one-frame flicker.
  5. Draw box, skeleton, ID, label and confidence; write the frame.
"""
import argparse
import csv
import json
import platform
import shutil
import subprocess
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from posture_rules import LABELS, UNKNOWN, classify

COLOURS = {  # BGR
    "Standing": (80, 200, 80),
    "Sitting": (230, 160, 40),
    "Lying down": (60, 60, 230),
    "Bending": (40, 200, 230),
    "Squatting": (200, 80, 200),
    UNKNOWN: (160, 160, 160),
}
# COCO skeleton (pairs of keypoint indices).
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


def hardware_name():
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or platform.machine()


def smooth(history, t, label, conf, window_sec):
    """Confidence-weighted vote over this person's labels in the last `window_sec`.

    Unknown frames are not voted away: if this frame is Unknown, we output Unknown.
    """
    history.append((t, label, conf))
    while history and t - history[0][0] > window_sec:
        history.popleft()
    if label == UNKNOWN:
        return UNKNOWN, 0.0
    votes = defaultdict(float)
    for _, lab, c in history:
        if lab != UNKNOWN:
            votes[lab] += c
    best = max(votes, key=votes.get)
    n = sum(1 for _, lab, _ in history if lab != UNKNOWN)
    return best, votes[best] / n  # mean confidence the window gives the winning label


def draw_person(img, box, kp, kpc, text, colour):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
    for a, b in SKELETON:
        if kpc[a] > 0.5 and kpc[b] > 0.5:
            cv2.line(img, tuple(map(int, kp[a])), tuple(map(int, kp[b])), colour, 2)
    for i in range(17):
        if kpc[i] > 0.5:
            cv2.circle(img, tuple(map(int, kp[i])), 3, (255, 255, 255), -1)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), colour, -1)
    cv2.putText(img, text, (x1 + 3, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)


def draw_footer(img, text):
    h = img.shape[0]
    cv2.rectangle(img, (0, h - 26), (img.shape[1], h), (0, 0, 0), -1)
    cv2.putText(img, text, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def save_timeline(rows, fps, out_png, min_sec=2.0):
    """One horizontal bar per tracked person, coloured by posture over time (bonus)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_id = defaultdict(list)
    for r in rows:
        if r["track_id"] >= 0:
            by_id[r["track_id"]].append((r["time_s"], r["label"]))
    ids = [i for i, v in sorted(by_id.items()) if v[-1][0] - v[0][0] >= min_sec]
    if not ids:
        return
    fig, ax = plt.subplots(figsize=(12, 0.5 * len(ids) + 1.5))
    dt = 1.0 / fps
    for row, pid in enumerate(ids):
        for t, lab in by_id[pid]:
            c = np.array(COLOURS[lab][::-1]) / 255.0  # BGR -> RGB
            ax.barh(row, dt, left=t, color=c, height=0.8)
    ax.set_yticks(range(len(ids)), [f"ID {i}" for i in ids])
    ax.set_xlabel("time (s)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(COLOURS[l][::-1]) / 255.0) for l in LABELS + [UNKNOWN]]
    ax.legend(handles, LABELS + [UNKNOWN], loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=6)
    ax.set_title("Posture over time per person")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--model", default="yolo11s-pose.pt")
    ap.add_argument("--conf", type=float, default=0.35, help="person detection threshold")
    ap.add_argument("--smooth_sec", type=float, default=0.5)
    ap.add_argument("--credit", default="", help="source + licence text drawn on every frame")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.video).stem
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp_mp4 = out_dir / f"{stem}_posture_raw.mp4"
    writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    model = YOLO(args.model)
    histories = defaultdict(deque)
    rows = []
    frame_idx = 0
    t0 = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_idx / fps
        res = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=args.conf, verbose=False)[0]
        out = frame.copy()
        if res.boxes is not None and len(res.boxes):
            boxes = res.boxes.xyxy.cpu().numpy()
            ids = res.boxes.id.int().cpu().tolist() if res.boxes.id is not None else [-1] * len(boxes)
            kps = res.keypoints.xy.cpu().numpy()
            kpcs = res.keypoints.conf.cpu().numpy()
            for box, tid, kp, kpc in zip(boxes, ids, kps, kpcs):
                raw_label, raw_conf, feats = classify(kp, kpc, box)
                if tid >= 0:
                    label, conf = smooth(histories[tid], t, raw_label, raw_conf, args.smooth_sec)
                else:
                    label, conf = raw_label, raw_conf
                text = f"#{tid} {label} {conf:.2f}" if label != UNKNOWN else f"#{tid} Unknown"
                draw_person(out, box, kp, kpc, text, COLOURS[label])
                rows.append({
                    "frame": frame_idx, "time_s": round(t, 3), "track_id": tid,
                    "x1": round(float(box[0]), 1), "y1": round(float(box[1]), 1),
                    "x2": round(float(box[2]), 1), "y2": round(float(box[3]), 1),
                    "raw_label": raw_label, "raw_conf": round(raw_conf, 3),
                    "label": label, "conf": round(conf, 3),
                    **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in feats.items()},
                })
        if args.credit:
            draw_footer(out, args.credit)
        writer.write(out)
        frame_idx += 1

    elapsed = time.perf_counter() - t0
    cap.release()
    writer.release()

    # Re-encode to H.264 so the video plays in browsers/QuickTime; same fps and size.
    final_mp4 = out_dir / f"{stem}_posture.mp4"
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp_mp4), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "20", str(final_mp4)], check=True)
        tmp_mp4.unlink()
    else:
        tmp_mp4.rename(final_mp4)

    pred_csv = out_dir / f"{stem}_predictions.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with pred_csv.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)

    save_timeline(rows, fps, out_dir / f"{stem}_timeline.png")

    n_unknown = sum(r["label"] == UNKNOWN for r in rows)
    info = {
        "video": args.video, "frames": frame_idx, "resolution": f"{w}x{h}", "fps_in": fps,
        "processing_fps": round(frame_idx / elapsed, 2), "hardware": hardware_name(),
        "model": args.model, "person_instances": len(rows),
        "unknown_instances": n_unknown, "unknown_rate": round(n_unknown / max(1, len(rows)), 3),
    }
    (out_dir / f"{stem}_run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    print(f"-> {final_mp4}\n-> {pred_csv}")


if __name__ == "__main__":
    main()
