import argparse
from pathlib import Path
import cv2
import numpy as np
import yaml


def load_frame(video_path: str, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_idx} from {video_path}")
    return frame


def main():
    parser = argparse.ArgumentParser(description="Click 4 road corners to calibrate homography.")
    parser.add_argument("--video_key", default="video_1", help="Key in config.yaml (e.g. video_1)")
    parser.add_argument("--frame", type=int, default=0, help="Frame index to display")
    parser.add_argument("--image", default=None, help="Optional still image to click on instead of a video frame")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    v_cfg = cfg["videos"][args.video_key]
    video_path = str((cfg_path.parent / v_cfg["path"]).resolve())

    base = cv2.imread(args.image) if args.image else load_frame(video_path, args.frame)
    points = []
    labels = ["1: Top-Left", "2: Top-Right", "3: Bottom-Right", "4: Bottom-Left"]

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([int(x), int(y)])

    win = f"Calibrate {args.video_key} (click 4 road points: TL, TR, BR, BL)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        vis = base.copy()
        for i, (px, py) in enumerate(points):
            cv2.circle(vis, (px, py), 6, (0, 255, 0), -1)
            cv2.putText(vis, labels[i], (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if len(points) >= 2:
            cv2.polylines(vis, [np.array(points, dtype=np.int32)], len(points) == 4, (0, 255, 255), 2)

        prompt = "Press 's' to save, 'r' to reset, 'q' to quit" if len(points) == 4 else f"Click {labels[len(points)]}"
        cv2.putText(vis, prompt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
        cv2.imshow(win, vis)

        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key in (ord("s"), 13) and len(points) == 4:
            v_cfg["src_pts"] = points
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            print(f"Saved {args.video_key} src_pts = {points} to {cfg_path}")
            break
        elif key in (ord("q"), 27):
            print("Quit without saving. Points clicked:", points)
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()