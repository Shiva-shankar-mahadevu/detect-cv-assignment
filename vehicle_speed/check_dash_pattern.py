"""Check which lane-dash pattern is painted on the road, using only the image.

The cross-ratio of 4 points on a line does not change under perspective.
Take two consecutive dashes on one lane line, with ends A, B (dash 1) and C, D
(dash 2). In the real world the positions are 0, d, c, c + d, where d is the dash
length and c the cycle (dash + gap). Their cross-ratio is

    CR = (AC * BD) / (BC * AD) = 1 / (1 - r^2),   with r = d / c

so r = sqrt(1 - 1/CR) can be measured from pixel positions alone. Expected values:
UK 2 m + 7 m -> 0.22, India 3 m + 3 m -> 0.50, India 3 m + 6 m -> 0.33.

The dash ends below were found automatically (white-paint threshold plus connected
components plus each component's main axis) on calib/video_N_empty_road.png.
"""
import numpy as np


def dash_fraction(dash1, dash2):
    a, b = (np.array(p, float) for p in dash1)
    c, d = (np.array(p, float) for p in dash2)
    u = (d - a) / np.linalg.norm(d - a)  # common direction along the lane line
    ta, tb, tc, td = 0.0, (b - a) @ u, (c - a) @ u, (d - a) @ u
    cr = ((tc - ta) * (td - tb)) / ((tc - tb) * (td - ta))
    return float(np.sqrt(max(0.0, 1 - 1 / cr)))


DASHES = {  # (top end, bottom end) of consecutive dashes on one lane line, in pixels
    "video_2 line A": [((655.7, 473.1), (696.6, 504.8)), ((749.0, 545.7), (815.7, 596.1)),
                       ((899.7, 659.4), (1030.9, 758.1)), ((1217.3, 876.5), (1564.8, 1055.1))],
    "video_2 line B": [((747.8, 452.4), (812.0, 485.9)), ((868.2, 516.9), (962.8, 569.2)),
                       ((1063.6, 626.2), (1222.0, 716.5)), ((1397.9, 826.3), (1717.5, 1020.8))],
    "video_3 line A": [((811.9, 456.3), (822.5, 469.4)), ((867.0, 528.2), (886.7, 553.0))],
    "video_3 line B": [((996.7, 529.1), (1023.9, 552.2)), ((1165.9, 674.0), (1204.1, 708.9))],
}

if __name__ == "__main__":
    for name, dashes in DASHES.items():
        fr = [dash_fraction(dashes[i], dashes[i + 1]) for i in range(len(dashes) - 1)]
        print(f"{name}: dash/cycle = {', '.join(f'{x:.2f}' for x in fr)}")


# ---- video_1: the dashes are too blurred for clean ends, so measure them on a brightness profile ----
# Walk along the lane line through the dash centres and take each dash's ends where the brightness
# crosses half-way between road and paint. Blur that is the same on both ends does not bias this.
# The same method on video_3 gives about 0.21, matching its known 2 m + 7 m pattern.
VIDEO_1_DASH_CENTRES = [[470, 627], [547, 666], [625, 708], [702, 756], [777, 808],
                        [852, 866], [925, 932], [1000, 1000], [1072, 1072]]


def profile_fractions(image_path, centres, step=200, win=90):
    import cv2
    g = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2GRAY).astype(np.float32)
    c = np.float32(centres)
    pts = [c[i] + (c[i + 1] - c[i]) * s for i in range(len(c) - 1) for s in np.linspace(0, 1, step, endpoint=False)]
    pts = np.array(pts + [c[-1]])
    prof = []
    for i, p in enumerate(pts):
        d = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        d /= np.linalg.norm(d) + 1e-9
        n = np.array([-d[1], d[0]])
        prof.append(max(g[int(round(q[1])), int(round(q[0]))] for q in (p + n * k for k in range(-4, 5))))
    prof = np.array(prof)
    ends = []
    for i in range(len(c)):
        k = min(i * step, len(pts) - 1)
        lo, hi = max(0, k - win), min(len(pts), k + win)
        seg = prof[lo:hi]
        half = (np.percentile(seg, 20) + prof[max(0, k - 5):k + 6].max()) / 2
        a = b = k - lo
        while a > 0 and seg[a] > half:
            a -= 1
        while b < len(seg) - 1 and seg[b] > half:
            b += 1
        ends.append((pts[lo + a], pts[lo + b]))
    return [dash_fraction(ends[i], ends[i + 1]) for i in range(len(ends) - 1)]


if __name__ == "__main__":
    fr = profile_fractions("calib/video_1_empty_road.png", VIDEO_1_DASH_CENTRES)
    print(f"video_1 (brightness profile): dash/cycle = {', '.join(f'{x:.2f}' for x in fr)}  "
          f"median {np.median(fr):.2f}")
