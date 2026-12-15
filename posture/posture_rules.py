"""Hand-written rules that turn 17 COCO keypoints into one posture label.

The pose model only gives joint positions. Every decision below (features,
thresholds, order of checks, confidence) is ours, as the brief requires.

COCO keypoint indices used: 5/6 shoulders, 11/12 hips, 13/14 knees, 15/16 ankles.
Image y grows DOWNWARDS, so "a is above b" means a.y < b.y.
"""
import math

import numpy as np

LABELS = ["Standing", "Sitting", "Lying down", "Bending", "Squatting"]
UNKNOWN = "Unknown"

L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 5, 6, 11, 12, 13, 14, 15, 16
CORE = [L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK]

KP_CONF = 0.5        # a keypoint is "visible" if the pose model's score is above this
MIN_BOX_H = 80       # px. Smaller people get Unknown (allowed by the brief)
MIN_VISIBLE_CORE = 4 # of the 8 core joints. Fewer = more than half the body hidden

# Thresholds, all in one place so they are easy to defend and tune.
UPRIGHT_MAX = 45.0         # torso tilt (deg from vertical) above this = not upright
LEG_VERTICAL_MAX = 45.0    # hip->ankle tilt below this = legs under the body
DEEP_KNEE_MAX = 110.0      # knee angle below this = deeply bent
BENT_KNEE_MAX = 140.0      # knee angle below this = clearly bent
FLOOR_HIP_MAX = 0.20       # hip height above ankles (in torso lengths): below = on the floor
SEAT_HIP_MIN = 0.65        # hip height above ankles: above = high enough to be on a seat
THIGH_FLAT_MIN = 50.0      # thigh tilt above this = thigh roughly horizontal
THIGH_SHORT_MAX = 0.50     # thigh/torso length below this = thigh pointing at the camera
TORSO_LEG_RATIO = 0.64     # median torso/leg length of upright people, measured on the
                           # separate tuning clips in data/tuning/ (NOT the evaluation video)
LEGS_BELOW_HIP_MIN = 0.30  # ankles at least this far below the hips (torso lengths) = legs under the body
BALANCE_MAX = 0.45         # body centre within this of the ankles (torso lengths) = weight on the feet


def _visible(conf, i):
    return conf[i] >= KP_CONF


def _mid(kp, conf, a, b):
    """Midpoint of two joints; the single visible one if only one is; else None."""
    va, vb = _visible(conf, a), _visible(conf, b)
    if va and vb:
        return (kp[a] + kp[b]) / 2.0
    if va:
        return kp[a]
    if vb:
        return kp[b]
    return None


def _tilt(v):
    """Angle in degrees between vector v and the vertical: 0 = vertical, 90 = horizontal."""
    return math.degrees(math.atan2(abs(v[0]), abs(v[1]) + 1e-6))


def _joint_angle(a, b, c):
    """Angle ABC in degrees, measured at b. 180 = straight limb."""
    ba, bc = a - b, c - b
    cos = float(np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def _sure(value, threshold, scale, above=True):
    """How clearly `value` is past `threshold`: 0.5 on the line, ->1 far past it.

    A logistic curve; `scale` is how far past the threshold counts as "clear"
    (about 0.73 at one scale, 0.88 at two).
    """
    margin = (value - threshold) if above else (threshold - value)
    return 1.0 / (1.0 + math.exp(-margin / scale))


def extract_features(kp, conf, box):
    """Measurements the rules need. kp: (17,2) pixels, conf: (17,), box: x1,y1,x2,y2."""
    x1, y1, x2, y2 = box
    f = {
        "box_h": y2 - y1,
        "aspect": (x2 - x1) / max(1.0, y2 - y1),
        "visible_core": int(sum(_visible(conf, i) for i in CORE)),
        "vis_score": float(np.mean([conf[i] for i in CORE])),
    }
    sh = _mid(kp, conf, L_SH, R_SH)
    hip = _mid(kp, conf, L_HIP, R_HIP)
    knee = _mid(kp, conf, L_KNEE, R_KNEE)
    ank = _mid(kp, conf, L_ANK, R_ANK)

    f["torso_tilt"] = f["torso_len"] = None
    if sh is not None and hip is not None:
        f["torso_tilt"] = _tilt(sh - hip)
        f["torso_len"] = float(np.linalg.norm(sh - hip)) + 1e-6

    # Knee angle: average over the legs whose hip, knee and ankle are all visible.
    knee_angles = [
        _joint_angle(kp[h], kp[k], kp[a])
        for h, k, a in ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK))
        if _visible(conf, h) and _visible(conf, k) and _visible(conf, a)
    ]
    f["knee_angle"] = float(np.mean(knee_angles)) if knee_angles else None

    f["leg_tilt"] = f["thigh_tilt"] = f["thigh_ratio"] = f["hip_height"] = None
    f["shin_tilt"] = f["torso_leg_ratio"] = f["balance"] = None
    if hip is not None and ank is not None:
        f["leg_tilt"] = _tilt(ank - hip)
    if hip is not None and knee is not None:
        f["thigh_tilt"] = _tilt(knee - hip)
        if f["torso_len"]:
            f["thigh_ratio"] = float(np.linalg.norm(knee - hip)) / f["torso_len"]
    if knee is not None and ank is not None:
        f["shin_tilt"] = _tilt(ank - knee)
    if hip is not None and ank is not None and f["torso_len"]:
        # How high the hips sit above the ankles, in torso lengths (scale-free).
        f["hip_height"] = float(ank[1] - hip[1]) / f["torso_len"]
        leg_len = float(np.linalg.norm(ank - hip))
        f["torso_leg_ratio"] = f["torso_len"] / max(leg_len, 1e-6)
    if sh is not None and hip is not None and ank is not None and f["torso_len"]:
        # Horizontal distance from the body's centre (between shoulders and hips) to the
        # feet. Squatting = weight over the feet (small). Sitting = hips back over a seat.
        f["balance"] = abs((sh[0] + hip[0]) / 2.0 - ank[0]) / f["torso_len"]
    return f


def _real_torso_tilt(f):
    """Torso tilt corrected for bending towards/away from the camera.

    Leaning towards the camera makes the torso look SHORT, not tilted. With the
    legs straight and visible, compare torso length to leg length: an upright
    adult is about TORSO_LEG_RATIO, so a shorter torso means it is tipped by
    roughly acos(ratio / TORSO_LEG_RATIO). Use the larger of the two estimates.
    """
    tilt = f["torso_tilt"]
    r = f["torso_leg_ratio"]
    legs_straight = f["knee_angle"] is not None and f["knee_angle"] > BENT_KNEE_MAX
    if r is not None and legs_straight and f["leg_tilt"] is not None and f["leg_tilt"] < LEG_VERTICAL_MAX:
        foreshortened = math.degrees(math.acos(min(1.0, r / TORSO_LEG_RATIO)))
        tilt = max(tilt, foreshortened)
    return tilt


def classify(kp, conf, box):
    """Return (label, confidence 0-1, features dict).

    Confidence = (how clearly the deciding measurements pass their thresholds,
    taking the weakest one) x (mean pose-model score of the 8 core joints).
    """
    f = extract_features(kp, conf, box)

    # 0. Too small or too hidden to judge (the brief's Unknown rule).
    if f["box_h"] < MIN_BOX_H or f["visible_core"] < MIN_VISIBLE_CORE or f["torso_tilt"] is None:
        return UNKNOWN, 0.0, f

    tilt = _real_torso_tilt(f)
    f["torso_tilt_real"] = tilt
    vis = f["vis_score"]
    knee, leg, hip_h = f["knee_angle"], f["leg_tilt"], f["hip_height"]

    # 1. Torso closer to horizontal than vertical.
    if tilt > UPRIGHT_MAX:
        # Legs under the body = legs near vertical AND ankles below the hips.
        # (Lying on the back with legs raised also has vertical legs, but feet up.)
        legs_under_body = (leg is not None and leg < LEG_VERTICAL_MAX
                           and hip_h is not None and hip_h > LEGS_BELOW_HIP_MIN)
        if not legs_under_body:
            # Whole body horizontal -> Lying down.
            s = _sure(tilt, UPRIGHT_MAX, 10)
            if leg is not None:
                s = min(s, _sure(leg, LEG_VERTICAL_MAX, 10))
            return "Lying down", s * vis, f
        # Legs still under the body: the knees decide (brief's Bending/Squatting rule).
        if knee is not None and knee < DEEP_KNEE_MAX:
            return "Squatting", min(_sure(knee, DEEP_KNEE_MAX, 15, above=False), _sure(tilt, UPRIGHT_MAX, 10)) * vis, f
        s = _sure(tilt, UPRIGHT_MAX, 10)
        if knee is not None:
            s = min(s, _sure(knee, DEEP_KNEE_MAX, 15))
        return "Bending", s * vis, f

    # 2. Torso upright. Look at the legs.
    upright = _sure(tilt, UPRIGHT_MAX, 10, above=False)
    thigh_flat = (f["thigh_tilt"] is not None and f["thigh_tilt"] > THIGH_FLAT_MIN) or (
        f["thigh_ratio"] is not None and f["thigh_ratio"] < THIGH_SHORT_MAX
    )

    # 2a. Kneeling: shin flat on the ground, thigh upright -> Squatting/Crouching.
    if f["shin_tilt"] is not None and f["shin_tilt"] > 60 and f["thigh_tilt"] is not None and f["thigh_tilt"] < 35:
        return "Squatting", min(upright, _sure(f["shin_tilt"], 60, 10)) * vis, f

    # 2b. Legs stretched out flat in front (long sitting on the floor).
    if leg is not None and leg > 60 and knee is not None and knee > BENT_KNEE_MAX:
        return "Sitting", min(upright, _sure(leg, 60, 10)) * vis, f

    if hip_h is not None and knee is not None and knee < BENT_KNEE_MAX:
        # 2c. Hips down at ankle level -> sitting on the floor.
        if hip_h < FLOOR_HIP_MAX:
            return "Sitting", min(upright, _sure(hip_h, FLOOR_HIP_MAX, 0.1, above=False)) * vis, f
        # 2d. Hips dropped part-way, knees deeply bent, feet carry the weight -> Squatting.
        if hip_h < SEAT_HIP_MIN and knee < DEEP_KNEE_MAX:
            s = min(_sure(hip_h, SEAT_HIP_MIN, 0.1, above=False), _sure(knee, DEEP_KNEE_MAX, 15, above=False))
            return "Squatting", min(upright, s) * vis, f
        # 2e. Hips at seat height with thighs flat: a chair sit OR a parallel squat.
        # The support decides (brief's rule). Seen from the side (thigh not
        # foreshortened) we can check balance: weight over the feet = Squatting.
        # Seen front-on, balance is invisible, so we fall back to Sitting.
        if hip_h >= SEAT_HIP_MIN and thigh_flat:
            side_view = f["thigh_ratio"] is not None and f["thigh_ratio"] >= THIGH_SHORT_MAX
            if side_view and f["balance"] is not None and f["balance"] < BALANCE_MAX:
                s = min(_sure(f["balance"], BALANCE_MAX, 0.1, above=False), _sure(knee, BENT_KNEE_MAX, 15, above=False))
                return "Squatting", min(upright, s) * vis, f
            return "Sitting", min(upright, _sure(knee, BENT_KNEE_MAX, 15, above=False)) * vis, f

    # 2f. Ankles hidden (desk, table) but thighs flat under an upright torso -> Sitting.
    if hip_h is None and thigh_flat:
        return "Sitting", upright * 0.8 * vis, f

    # 3. Upright torso, legs roughly straight (includes walking/running) -> Standing.
    s = upright
    if knee is not None:
        s = min(s, _sure(knee, DEEP_KNEE_MAX, 15))
    return "Standing", s * vis, f
