"""Compare two calibrations of the same video by the speeds they produce.

Re-uses the per-frame track log (outputs/video_N_tracks.csv), so no detection
is re-run. For each vehicle, its foot points are mapped to metres with each
calibration in turn, and speed is computed the same way as run_speed.py
(distance over ~1 s / real time). Prints the per-vehicle ratio of the two.

Usage:
  python compare_calibration.py --other other_calibration.yaml
where other_calibration.yaml has, per video: src_pts, rect_width_m, rect_length_m
"""
import argparse
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from run_speed import build_homography, px_to_metres, update_speed


def vehicle_speeds(tracks: pd.DataFrame, cal: dict, cfg: dict) -> pd.Series:
    H = build_homography(cal["src_pts"], cal["rect_width_m"], cal["rect_length_m"])
    out = {}
    for tid, g in tracks[tracks["in_zone"] == 1].groupby("id"):
        hist, speeds = deque(), []
        for r in g.sort_values("t_sec").itertuples():
            xm, ym = px_to_metres(H, (r.x1 + r.x2) / 2.0, r.y2)
            kmh = update_speed(hist, r.t_sec, xm, ym, cfg["smooth_window_sec"], 1e9)
            if kmh is not None:
                speeds.append(kmh)
        if len(speeds) >= 3:
            out[tid] = float(np.median(speeds))
    return pd.Series(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--other", required=True)
    ap.add_argument("--label", default="other")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    other = yaml.safe_load(Path(args.other).read_text())

    rows = ["| video | ours: lane, length | " + args.label + ": lane, length | vehicles | median speed ours | median speed " + args.label + " | median ratio |",
            "|---|---|---|---|---|---|---|"]
    for key, cal in other.items():
        ours = cfg["videos"][key]
        tracks = pd.read_csv(f"outputs/{key}_tracks.csv")
        a, b = vehicle_speeds(tracks, ours, cfg), vehicle_speeds(tracks, cal, cfg)
        both = pd.concat([a.rename("ours"), b.rename("other")], axis=1).dropna()
        ratio = (both["other"] / both["ours"]).median()
        rows.append(f"| {key} | {ours['rect_width_m']} m, {ours['rect_length_m']} m | {cal['rect_width_m']} m, "
                    f"{cal['rect_length_m']} m | {len(both)} | {both['ours'].median():.0f} km/h | "
                    f"{both['other'].median():.0f} km/h | {ratio:.2f} |")
    report = "\n".join(rows)
    Path(f"outputs/calibration_vs_{args.label}.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
