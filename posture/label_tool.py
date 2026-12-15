"""Hand-labelling tool for the evaluation set.

Shows every `--step`-th frame with the detector's person boxes NUMBERED, but
never shows the predicted posture, so the labeller is not biased by the model.

Keys for the highlighted (thick) box:
  1 Standing   2 Sitting   3 Lying down   4 Bending   5 Squatting
  u Unknown (person too small or more than half hidden)
  t Transition (between two postures; excluded from scoring)
  x Not a person / broken box (counted as a false detection)
  z Undo the last label in this frame
After the last box of a frame:
  a Add a person the detector MISSED (drag a box, press Enter, then 1-5/u)
  n Next frame
Any time:
  q Save and quit (run again later to resume where you stopped)
"""
import argparse
import csv
from pathlib import Path

import cv2
import pandas as pd

KEYS = {ord("1"): "Standing", ord("2"): "Sitting", ord("3"): "Lying down",
        ord("4"): "Bending", ord("5"): "Squatting", ord("u"): "Unknown",
        ord("t"): "Transition", ord("x"): "NotPerson"}
FIELDS = ["frame", "source", "x1", "y1", "x2", "y2", "gt"]
MAX_W = 1500  # shrink big frames to fit the screen


def draw(frame, boxes, done, current, scale):
    img = cv2.resize(frame, None, fx=scale, fy=scale) if scale != 1 else frame.copy()
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        p1, p2 = (int(x1 * scale), int(y1 * scale)), (int(x2 * scale), int(y2 * scale))
        colour = (0, 255, 255) if i == current else ((0, 200, 0) if i < len(done) else (200, 200, 200))
        cv2.rectangle(img, p1, p2, colour, 4 if i == current else 2)
        tag = f"{i + 1}" + (f": {done[i]}" if i < len(done) else "")
        cv2.putText(img, tag, (p1[0] + 4, p1[1] + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--pred", required=True, help="predictions CSV from run_posture.py")
    ap.add_argument("--out", default="labels/labels.csv")
    ap.add_argument("--step", type=int, default=10, help="label every Nth frame")
    args = ap.parse_args()

    pred = pd.read_csv(args.pred)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done_frames = set(pd.read_csv(out)["frame"]) if out.exists() else set()
    new_file = not out.exists()
    fh = out.open("a", newline="")
    wr = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        wr.writeheader()

    cap = cv2.VideoCapture(args.video)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    win = "label (1-5 u t x | z undo | a add missed | n next | q quit)"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    total = sum(1 for _ in open(out)) - 1 if out.exists() and not new_file else 0

    for fidx in range(n_frames):
        # Read frames in order (seeking in H.264 can land on the wrong frame).
        if not cap.grab():
            break
        if fidx % args.step or fidx in done_frames:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        scale = min(1.0, MAX_W / frame.shape[1])
        dets = pred[pred["frame"] == fidx]
        boxes = dets[["x1", "y1", "x2", "y2"]].values.tolist()
        labels, extra = [], []

        while True:
            current = len(labels) if len(labels) < len(boxes) else -1
            img = draw(frame, boxes + [e[:4] for e in extra], labels + [e[4] for e in extra], current, scale)
            status = f"frame {fidx}/{n_frames}  labelled so far: {total + len(labels) + len(extra)}"
            cv2.putText(img, status, (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(win, img)
            key = cv2.waitKey(0) & 0xFF
            if key == ord("q"):
                fh.close()
                print(f"Saved to {out}. Run again to continue.")
                return
            if key == ord("z") and labels:
                labels.pop()
            elif current >= 0 and key in KEYS:
                labels.append(KEYS[key])
            elif current < 0 and key == ord("a"):
                x, y, bw, bh = cv2.selectROI(win, img, showCrosshair=False)
                if bw > 0 and bh > 0:
                    k = cv2.waitKey(0) & 0xFF
                    if k in KEYS:
                        s = 1 / scale
                        extra.append([x * s, y * s, (x + bw) * s, (y + bh) * s, KEYS[k]])
            elif current < 0 and key == ord("n"):
                break

        for (x1, y1, x2, y2), gt in zip(boxes, labels):
            wr.writerow({"frame": fidx, "source": "det", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "gt": gt})
        for x1, y1, x2, y2, gt in extra:
            wr.writerow({"frame": fidx, "source": "missed", "x1": round(x1, 1), "y1": round(y1, 1),
                         "x2": round(x2, 1), "y2": round(y2, 1), "gt": gt})
        fh.flush()
        total += len(labels) + len(extra)

    fh.close()
    cv2.destroyAllWindows()
    print(f"All sampled frames labelled. {total} rows in {out}")


if __name__ == "__main__":
    main()
