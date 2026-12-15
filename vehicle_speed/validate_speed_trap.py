"""Independent speed check: a virtual "speed trap" on the calibrated rectangle.

Real traffic speed traps time a vehicle between two lines a known distance apart.
We do the same with the two short edges of each video's calibration rectangle
(far edge TL-TR, near edge BL-BR, rect_length_m apart):

    trap_kmh = rect_length_m / (time crossing near line - time crossing far line) * 3.6

This uses only the crossing times. It does NOT use the homography or the speed
smoothing, so it is a separate check of the main pipeline's numbers for the same
vehicles. (Both share the same real-world length, so it checks the speed maths,
not the calibration. The calibration was checked separately with cross-ratios of
the lane dashes; see README.)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml


def side(p, a, b):
    """Signed side of point p relative to the line a->b (sign flips when p crosses it)."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def crossing_time(t, foot, a, b, zone):
    """First time the foot point crosses the (extended) line a-b inside the zone, or None.

    The two trap lines are the rectangle's short edges, i.e. two parallel lines across
    the road rect_length_m apart, so they can be extended across every lane.
    """
    s = np.array([side(p, a, b) for p in foot])
    for i in range(1, len(s)):
        if s[i - 1] == 0 or np.sign(s[i - 1]) != np.sign(s[i]):
            frac = abs(s[i - 1]) / (abs(s[i - 1]) + abs(s[i]) + 1e-9)
            x = foot[i - 1] + frac * (foot[i] - foot[i - 1])
            if cv2.pointPolygonTest(zone, (float(x[0]), float(x[1])), False) >= 0:
                return t[i - 1] + frac * (t[i] - t[i - 1])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=["video_1", "video_2", "video_3"])
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    lines = ["| video | vehicles timed | median trap km/h | median pipeline km/h | median abs. difference |",
             "|---|---|---|---|---|"]
    for key in args.videos:
        v = cfg["videos"][key]
        tl, tr, br, bl = [np.array(p, float) for p in v["src_pts"]]
        zone = np.array(v["speed_zone"], dtype=np.float32)
        df = pd.read_csv(f"outputs/{key}_tracks.csv")
        rows = []
        for tid, g in df.groupby("id"):
            g = g.sort_values("t_sec")
            t = g["t_sec"].to_numpy()
            foot = np.c_[(g["x1"] + g["x2"]) / 2, g["y2"]]
            t_far, t_near = crossing_time(t, foot, tl, tr, zone), crossing_time(t, foot, bl, br, zone)
            if t_far is None or t_near is None or abs(t_near - t_far) < 0.2:
                continue
            trap = v["rect_length_m"] / abs(t_near - t_far) * 3.6
            lo, hi = sorted((t_far, t_near))
            pipe = g[(g["t_sec"] >= lo) & (g["t_sec"] <= hi)]["kmh"].dropna()
            if len(pipe) == 0:
                continue
            rows.append({"id": tid, "class": g["class"].iloc[0], "trap_kmh": trap, "pipeline_kmh": pipe.median()})
        r = pd.DataFrame(rows)
        if r.empty:
            lines.append(f"| {key} | 0 | - | - | - |")
            continue
        r["abs_diff_pct"] = (r["pipeline_kmh"] - r["trap_kmh"]).abs() / r["trap_kmh"] * 100
        r.round(1).to_csv(f"outputs/{key}_speed_trap.csv", index=False)
        lines.append(f"| {key} | {len(r)} | {r.trap_kmh.median():.0f} | {r.pipeline_kmh.median():.0f} | "
                     f"{r.abs_diff_pct.median():.0f}% |")
    report = "\n".join(lines)
    Path("outputs/speed_trap_check.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
