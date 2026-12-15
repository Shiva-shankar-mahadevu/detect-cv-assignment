# Posture estimation: Standing, Sitting, Lying down, Bending, Squatting

The pipeline takes a video and labels the posture of every visible person in every frame. Each person gets a box, a skeleton, a stable ID, a label and a confidence.

## Setup and run

The setup was tested on macOS (Intel i7-9750H) with Python 3.12. Free Google Colab also works.

```bash
cd posture
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download the three free Mixkit clips and join them into data/posture_input.mp4 (needs curl and ffmpeg):
bash data/get_input.sh

# One command reproduces the output video, predictions CSV and timeline:
python run_posture.py --video data/posture_input.mp4 \
  --credit "Input: 3 Mixkit clips (48551, 44438, 52094) - Mixkit Stock Video Free License - see data/SOURCES.md"
```

The command writes these files to `outputs/`:

| File | What it is |
|------|------------|
| `posture_input_posture.mp4` | The annotated video. It keeps the input's resolution and frame rate (1280x720, 23.976 fps). |
| `posture_input_predictions.csv` | One row per person per frame: box, raw and smoothed label, confidence, and every feature the rules used. |
| `posture_input_timeline.png` | Bonus: posture over time for each tracked person. |
| `posture_input_run_info.json` | Measured FPS and the hardware it was measured on. |

The input video and its licences are described in [data/SOURCES.md](data/SOURCES.md).

### Evaluation

```bash
python label_tool.py --video data/posture_input.mp4 --pred outputs/posture_input_predictions.csv --step 8
python evaluate.py --pred outputs/posture_input_predictions.csv
python compare_raters.py          # hand vs Gemini vs pipeline (needs labels/gemini_labels.csv)
```

`label_tool.py` shows every 8th frame with the detected people numbered. It never shows the predicted posture, so the hand labels are not biased by the model. Missed people are added by drawing a box. The labels go to `labels/labels.csv`.

`evaluate.py` writes `outputs/eval_results.md`, `eval_summary.json` and `confusion_matrix.png`.

---

## Report

### Approach and why

1. **Detection and pose: YOLO11s-pose** (Ultralytics, pretrained on COCO). One network gives the person boxes and 17 keypoints in a single pass, so it is simple and fast enough on a laptop CPU. The alternatives were a separate detector plus a top-down pose model such as RTMPose, which is more accurate but adds a second model and a second dependency, or MediaPipe, which handles only one person per pass.
2. **Tracking: ByteTrack**, which is built into Ultralytics. It gives each person a stable ID, which is needed for the time smoothing and the timeline.
3. **Posture: hand-written rules** in [posture_rules.py](posture_rules.py). No posture or action model is used. The rules follow the brief's definitions (torso, knees and support) using geometric features:

| Feature | Meaning |
|---|---|
| torso tilt | angle of the hip-to-shoulder line from vertical |
| knee angle | the angle at the knee between hip and ankle (180 = straight) |
| leg tilt | angle of the hip-to-ankle line from vertical |
| hip height | how high the hips are above the ankles, in torso lengths, so it does not depend on scale |
| thigh tilt and thigh/torso ratio | whether the thigh is horizontal or pointing at the camera |
| balance | horizontal distance from the body's centre to the feet |

   The checks run in this order:
   1. **Unknown** if the person is shorter than 80 px or fewer than 4 of the 8 core joints are visible.
   2. If the torso is more than 45° from vertical:
      - legs **not** under the body → **Lying down**
      - knees deeply bent → **Squatting**
      - otherwise → **Bending**
   3. If the torso is upright:
      - kneeling → **Squatting**
      - legs stretched out flat → **Sitting**
      - hips at ankle level → **Sitting** (on the floor)
      - hips dropped part-way and knees deeply bent → **Squatting**
      - hips at seat height → **Squatting** if the weight is over the feet, otherwise **Sitting**
      - otherwise → **Standing**
4. **Temporal smoothing:** each person's label is a confidence-weighted vote over their last 0.5 s, which removes one-frame flicker. Unknown frames are never voted away.

### Assumptions, including the confusing pairs

- **Bending vs Squatting:** the knees decide, as the brief says. If the knee angle is below 110°, the label is Squatting even when the torso leans forward.
- **Sitting vs Squatting:** the support decides, but a seat is not a keypoint. We use balance instead. A squatter's body centre must sit over the feet, while a seated person's hips are behind the feet, over the seat. Balance can only be measured when the person is seen from the side. Seen **front-on** it is invisible, so we fall back to Sitting. This is a known weakness.
- **Sitting vs Lying:** the torso decides. Beyond 45° from vertical counts as lying.
- **Standing vs Bending:** a lean only counts as Bending past 45°. Small leans while walking or reaching stay Standing.
- **Leaning towards the camera** makes the torso look short rather than tilted. When the legs are straight, we estimate the real tilt from torso length ÷ leg length. An upright person measures about 0.64, which we measured on two separate yoga clips in `data/tuning/`, not on the evaluation video. The estimated tilt is acos(ratio / 0.64).
- **Lying with legs raised** (pilates, yoga) has vertical legs. Legs therefore only count as "under the body" if the ankles are below the hips.

### What the confidence means

Confidence = **how clearly the deciding measurements pass their thresholds** × **how sure the pose model is about the joints**.

- **First factor:** for each condition the rule used, a logistic curve maps the distance past the threshold to a value between 0.5 and 1. It is 0.5 exactly on the threshold and about 0.88 at two "scales" past it; for example, a scale is 10° for angles. We take the **weakest** condition.
- **Second factor:** the mean keypoint score of the 8 core joints.
- **After smoothing:** the shown value is the mean confidence the last 0.5 s gives the winning label.
- **In practice:** below about 0.5 means the person is close to a decision boundary or partly hidden.

### Results

**Evaluation set:**
- Every 8th frame of the input video: 108 frames.
- **221 person-instances labelled by hand** with `label_tool.py`.
- 6 instances caught halfway through a movement were marked Transition and left out of the score, leaving **215 scored**.
- 6 boxes were marked "not a person" (duplicate or merged boxes). 1 person the detector missed was added by hand.

| Metric | Value |
|---|---|
| Accuracy (215 scored instances) | **0.735** |
| Macro F1 (the 4 classes present) | **0.70** |
| Accuracy when the pipeline commits to a label (not Unknown) | 0.89 (158 / 177) |
| Instances the pipeline left as Unknown | 38 of 215 |
| Missed detections / false detections | 1 / 6 |

| Class | Precision | Recall | F1 | Hand-labelled |
|---|---|---|---|---|
| Standing | 0.88 | 0.92 | 0.90 | 92 |
| Lying down | 1.00 | 0.65 | 0.79 | 94 |
| Bending | 0.75 | 0.46 | 0.57 | 13 |
| Squatting | 0.86 | 0.38 | 0.52 | 16 |
| Sitting | – | – | – | 0 |

Confusion matrix (rows = hand label, columns = prediction). The image is `outputs/confusion_matrix.png`.

| | Standing | Sitting | Lying down | Bending | Squatting | Unknown |
|---|---|---|---|---|---|---|
| **Standing** | 85 | 1 | 0 | 1 | 0 | 5 |
| **Lying down** | 0 | 0 | 61 | 0 | 0 | 33 |
| **Bending** | 6 | 0 | 0 | 6 | 1 | 0 |
| **Squatting** | 6 | 3 | 0 | 1 | 6 | 0 |

What the numbers say:

- **The largest error is Unknown, not a wrong posture.** 38 of the 57 errors are Unknown, and 33 of those are one partly hidden woman lying down (failure case 1). When the pipeline does commit to a label it is right 89% of the time. It never calls a lying person anything other than Lying down (precision 1.00).
- **Bending and Squatting have low recall.** Both are mostly called Standing. These are the start and end of fast movements, where the body is only partly bent and the 0.5 s vote lags behind (failure cases 3 and 4).
- **Sitting is not tested.** The input video has no one sitting, so Sitting precision and recall cannot be measured here. The 4 Sitting predictions are all wrong, which shows the Sitting/Squatting boundary is the weakest rule.
- **The thresholds were not changed after seeing these labels.** The threshold-tuning clips are separate from the evaluation video (see `data/SOURCES.md`). The numbers above are therefore an honest test result, not a tuned one.

**Second rater check.** Gemini (Google AI Studio) labelled the same 227 boxes from contact sheets, without seeing the predictions or my labels. `compare_raters.py` compares all three.

- **First pass:** my labels and Gemini's agreed on 96% (kappa 0.93). All 9 disagreements were boxes I had labelled Bending.
- **Re-check:** I looked at those 9 boxes again on the raw frames, with no predictions shown.
  - 7 of them only showed legs mid-squat, or an upright lifter with the bar at his shoulders. So I changed 6 to Transition and 1 to Standing.
  - I kept 2 as Bending.
- Only the disagreements were re-checked, and the model was not changed. After the re-check:

| Pair | Agreement | Cohen's kappa |
|---|---|---|
| Hand vs Gemini | 0.99 | 0.98 |
| Pipeline vs hand (the official score) | 0.73 | 0.61 |
| Pipeline vs Gemini | 0.74 | 0.62 |

Before the re-check, the official score was 0.71 accuracy and 0.65 macro F1. The lesson: the boundary between Bending, Squatting and a halfway position is the hardest call even for human labellers.

**Speed:** 4.15 FPS end to end on the final run: YOLO11s-pose plus rules, smoothing and drawing on an Intel Core i7-9750H CPU (2019 MacBook Pro) with no GPU. Earlier runs measured 4–6 FPS. See `outputs/posture_input_run_info.json`. Most of the time is the pose model. YOLO11n-pose, or any GPU, would make it real-time.

**Unknown usage:** 19.2% of all 1,797 person-instances in the video.

### Failure cases

The times below are in the output video (`outputs/posture_input_posture.mp4`, 23.976 fps). Each case was checked on the output frames.

1. **Foreground woman lying down → Unknown, 0:02.3–0:13.7 (frames 56–328, track #2).**
   - She lies along the bottom edge of the frame. Only her head and one shoulder are in view, so 1–2 of the 8 core joints pass the 0.5 keypoint threshold. The rule needs 4, so it abstains.
   - A human sees she is on the reformer and infers Lying down.
   - This one person is 33 of the 64 errors.
   - Fix: a head-and-shoulders fallback. If the visible shoulder line and head are horizontal, return Lying down with lower confidence.
2. **Standing woman with her head cut off → Unknown, 0:16.7–0:20.0 (frames 400–480, track #24).**
   - The squat clip frames her from the chest down, so the shoulders are missing and the torso angle cannot be measured.
   - Her legs are straight and vertical (knee angle 165–175°), which is enough for a human to say Standing.
   - Fix: a legs-only fallback. Straight, vertical legs with hips above knees give Standing at lower confidence.
3. **Bottom of a fast squat → Standing or Sitting, 0:15.0–0:18.7 (for example frame 432 at 0:18.0, track #24).**
   - Two causes combine:
     - The person is at the bottom of each squat for only about 0.5 s, so the 0.5 s vote is pulled towards the Standing frames on either side.
     - Hips at knee height with thighs flat and seen at an angle is exactly the Sitting/Squatting confusion. With no seat to see, the rule guesses Sitting.
   - Squatting recall is 0.38.
   - Fix: a shorter or motion-aware smoothing window, and detecting chairs and benches so Sitting needs a seat.
4. **Deadlift hinge → Standing, 0:26.0–0:26.4, 0:31.0 and 0:35.4–0:35.7 (frames 624, 632, 744, 848, 856, track #39).** Two causes:
   - **Smoothing lag** (frames 632, 744, 856). The per-frame rule already says Bending (torso tilt 53–68°). But the lifter goes down quickly, so the 0.5 s vote is still dominated by Standing frames.
   - **Foreshortening** (frames 624, 848). The lifter is small and seen almost front-on, so the start of the lean measures only 27–36°, under the 45° threshold, even after the foreshortening correction.
   - Bending recall is 0.46.
   - Fix: a shorter or motion-aware smoothing window (switch quickly when the per-frame label is confident), and 3D keypoints for the true torso angle (see below).

### What I would improve with another week

- Lift the 2D keypoints to 3D, for example with MotionBERT or VideoPose3D, so the angles are real body angles rather than pixel angles.
- Detect seats or the floor, for example chairs and benches with a COCO detector or a ground-plane estimate, so Sitting vs Squatting no longer guesses when the person faces the camera.
- Train a small classifier, such as logistic regression or a gradient-boosted tree, on the same features using public data, and compare it with the rules.
- Add posture-change events and a fall detector (a fast change from upright to Lying down).

### AI tools used

- **Claude Code (Anthropic):** helped design and write the pipeline (`run_posture.py`), the posture rules (`posture_rules.py`), the labelling tool, `evaluate.py` and `compare_raters.py`. It also helped find the input clips and draft this README. I reviewed the rules and can explain and change every threshold.
- **Gemini in Google AI Studio:** used only as an independent second rater on contact sheets of the evaluation frames (the "second rater check" above). Its labels are not the ground truth and were not used to tune anything.
- **Hand labels:** all 221 labels in `labels/labels.csv` were made by me with `label_tool.py`, without seeing the pipeline's predictions. After comparing with Gemini, I re-checked the 9 boxes where we disagreed and changed 7 of them (see the second rater check).
