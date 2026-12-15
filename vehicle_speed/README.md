# Vehicle tracking and speed estimation from CCTV

This folder detects every vehicle in each frame, gives each one a stable ID, and estimates its speed in km/h. It handles videos with different frame rates, dropped frames and frozen frames.

## Setup and run

The setup was tested on macOS with an Intel i7-9750H CPU and Python 3.12, with no GPU.

```bash
cd vehicle_speed
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Put the three assignment videos in ../videos/ (video_1.mp4, video_2.mp4, video_3.mp4)

python run_speed.py --videos video_1 video_2 video_3   # all outputs
python validate_speed_trap.py                          # independent speed check
```

`yolo11n.pt` downloads automatically on the first run.

The calibrations are already in [config.yaml](config.yaml). To redo one, click 4 road points with:

```bash
python calibrate.py --video_key video_2 --image calib/video_2_empty_road.png
```

### Outputs, per video, in `outputs/`

| File | What it is |
|---|---|
| `video_N_out.mp4` | Annotated video: box, ID, class and km/h. The cyan polygon is the zone where speed is measured. |
| `video_N_summary.csv` | One row per vehicle: id, class, time in and out, and average, median and max km/h. |
| `video_N_tracks.csv` | One row per vehicle per frame: box, whether it is in the zone, and km/h. |
| `video_N_run_info.json` | Frame rate, frozen and missing frame counts, largest gap, number of IDs, and processing FPS with hardware. |
| `video_N_speed_trap.csv`, `speed_trap_check.md` | The speed-trap check, explained below. |

The calibration drawings are `calib/video_N_calibration.jpg`.

---

## Approach

```
frame + its real timestamp
   │
   ├─ frozen copy of the previous frame? ──► step the tracker with no detections, re-show the last output
   ├─ frames missing before it (timestamp gap)? ──► step the tracker once per missing frame
   ▼
YOLO11n (COCO: car, motorcycle, bus, truck) ──► ByteTrack (our own instance) ──► ID per vehicle
   ▼
bottom-centre of box (where the tyres meet the road) ──► homography ──► position in metres
   ▼
speed = distance over the last ~1 s ÷ real elapsed seconds   (only inside the calibrated zone)
```

1. **Detection:** YOLO11n, pretrained on COCO. It is small and fast enough for CPU, and detects cars, motorcycles, buses and trucks well in all three videos. Auto-rickshaws are not a COCO class: they come out as car or motorcycle (see Limitations).
2. **Tracking:** ByteTrack. We create and step our own tracker instance rather than calling `model.track()`, because Ultralytics skips the tracker on frames with no detections. We need to step it through gaps, which is what makes frame loss work (below).
3. **Pixels to metres:** a homography (perspective transform) from 4 points on the road with known real size. It is only accurate on the flat road near the calibrated area, so speed is only measured inside a **speed zone** drawn per video. Outside it, the vehicle is still tracked and shows "--".
4. **Speed:** distance in metres between the vehicle's position now and about 1 s ago, divided by the **real time** between those frames. It is only measured while the box is fully inside the frame: a box cut off at the edge has a fake bottom, which looks like the vehicle stopping. Spikes above 200 km/h, which are always tracking glitches, are discarded.

### Different frame rates and frame loss (the sub-task)

We measured all three videos with ffprobe and OpenCV:

| Video | Nominal fps | What is wrong with it |
|---|---|---|
| video_1 | 30 | Timestamps look perfect, but **490 of 1800 frames are frozen copies** of the frame before. There are runs of up to 33 copies, about 1.1 s. Cars move about 120 px across a freeze against about 14 px per normal frame, so these are real lost frames, not a paused camera. |
| video_2 | 10 | A low frame rate, so cars move far between frames. It also has one run of 4 frozen frames. |
| video_3 | 25 (the file reports 20.15, an average that already includes the drops) | **582 frames are missing from the file.** The timestamps jump by 2–4 frames about 370 times, and by 1.08 s, 1.6 s and 3.08 s once each. |

How we handle each problem:

- **Time always comes from each frame's timestamp** (`CAP_PROP_POS_MSEC`), never `frame_number / fps`. Speeds therefore stay correct whatever the frame rate and however many frames are missing.
- **Frozen frames** are detected by comparing each frame with the previous one; the difference is exactly 0 for copies. They carry no new information, so we skip detection and step the tracker forward one empty frame.
- **The real frame rate** is measured as 1 ÷ the usual time step between timestamps. We don't use the container's fps, which for video_3 is wrong (20.15 instead of 25).
- **Missing frames:** `missing = round(gap × fps) − 1`. We step the tracker that many empty times, so its Kalman filter keeps moving each vehicle at its last velocity. When the vehicle reappears, the predicted box is in the right place and the vehicle keeps its ID. The last output frame is repeated so the output video keeps real time.
- **How long a lost vehicle is kept** is set in seconds (1.5 s) and converted to frames per video, so it means the same at 10, 25 and 30 fps.
- **Low frame rate (video_2):** the tracker's matching threshold is relaxed (`match_thresh` 0.9), so a vehicle that moved far since the last frame can still match its predicted box.

### Calibration: how each rectangle was measured

The calibration is the main source of error, so each one is checked against road-marking standards **and** against the image itself. We built a car-free image of each road by taking the per-pixel median of about 80 frames (`calib/video_N_empty_road.png`) and put the rectangle on the lane markings.

| Video | Road | Rectangle | Source of the sizes |
|---|---|---|---|
| video_1 | UK motorway, telephoto | 1 lane (3.65 m) × 6 dash cycles (36 m) | Measured 1 : 2 dash-to-gap ratio, assuming the usual UK 2 m dash, gives a 6 m cycle; lane width 3.65 m. **This is the least certain calibration; see below.** |
| video_2 | Indian divided urban road | 1 lane (3.5 m) × 2 dash cycles (12 m) | IRC:35-2015 §4.7.1: 3 m + 6 m normally, **3 m + 3 m** near curves; standard lane width 3.5 m |
| video_3 | UK motorway, head-on | 1 lane (3.65 m) × 2 dash cycles (18 m) | UK 9 m cycle; lane width 3.65 m |

**Checking which dash pattern is painted, from the image:** the cross-ratio of four points on a line stays the same under perspective. From the two ends of two consecutive dashes we can therefore compute the real fraction dash ÷ (dash + gap) without knowing any distance.

- **video_2:** 0.49, 0.52, 0.52, 0.58, 0.54 and 0.55 on two lane lines. That is the **3 m + 3 m** pattern (expected 0.50), not 3 m + 6 m (0.33), so one cycle is 6 m.
- **video_3:** 0.24 and 0.19. That is the UK **2 m + 7 m** pattern (expected 0.22).
- **video_1:** too blurred for clean dash ends, so we measured each dash at half its peak brightness along the line. The results are 0.32–0.36 for 7 of 8 pairs, median **0.34**. That is a 1 : 2 pattern, not 2 m + 7 m. The same method on video_3 gives about 0.21, its known value, so the method is not what inflates the number.
  - We take the UK 2 m dash, so the cycle is 6 m and the rectangle is 36 m long.
  - This is an assumption. If the dash were 3 m (a 9 m cycle), every video_1 speed would be 1.5× higher.
  - The speeds support 6 m: the speed-trap median is 103 km/h (64 mph) with a 6 m cycle, against 154 km/h (96 mph) with 9 m, which is not believable for this dense traffic.

Reproduce these numbers with `python check_dash_pattern.py`.

## Results

All runs were on an Intel Core i7-9750H CPU with no GPU, using YOLO11n.

| | video_1 | video_2 | video_3 |
|---|---|---|---|
| Scene | UK motorway, dense, telephoto | Indian city road (Cyberabad Traffic Police clip, with a motorbike crash) | UK motorway, head-on; one side is in a traffic jam for the first part |
| Real fps / frames read | 30 / 1800 | 10 / 296 | 25 / 2416 |
| Frozen / missing frames handled | 490 / 0 | 4 / 0 | 0 / 582 (largest gap 3.08 s) |
| Vehicles with a speed | 121 | 37 | 295 |
| Speed, 25th / 50th / 75th percentile | 77 / 92 / 103 km/h | 10 / 17 / 33 km/h | 37 / 73 / 90 km/h |
| Processing speed | 10.0 FPS | 8.3 FPS | 9.3 FPS |

Notes on the speed figures:

- **video_2** is mostly slow traffic: vehicles brake around the crash at about 18 s, and an SUV pulls out. Its last seconds are a title card.
- **video_3's** low end is the jam on the left carriageway, which you can see in the video. The right carriageway runs at 73–94 km/h.

### Independent check: speed trap

Real speed traps time a vehicle between two lines a known distance apart. `validate_speed_trap.py` does the same with the two short edges of each calibration rectangle, extended across the speed zone. That gives a speed from crossing times alone, without the homography or the smoothing, which we compare with the pipeline's median speed for the same vehicle over the same stretch.

| Video | Vehicles timed | Trap median | Pipeline median | Median difference per vehicle |
|---|---|---|---|---|
| video_1 | 83 | 103 km/h | 88 km/h | 13% |
| video_2 | 10 | 41 km/h | 38 km/h | 10% |
| video_3 | 240 | 81 km/h | 76 km/h | 5% |

The two methods agree within 5–13%. The pipeline reads a little lower than the trap, most in video_1. There the road curves and the telephoto lens squashes distance, so the single flat homography is least exact.

Both methods use the same real rectangle length, so this check confirms the speed **maths** and the handling of frame loss. The **calibration** itself was checked with the dash-pattern cross-ratios above.

### Second calibration, made independently by Gemini

As a cross-check, Gemini (Google AI Studio) was given only the three empty-road images with a pixel grid and asked to choose its own rectangle and real sizes. It did not see our config. Its answer is in `gemini_calibration.yaml`. `compare_calibration.py` re-computes every vehicle's speed from the saved tracks under both calibrations:

| Video | Ours: lane, length | Gemini: lane, length | Vehicles | Median speed, ours | Median speed, Gemini | Ratio |
|---|---|---|---|---|---|---|
| video_1 | 3.65 m, 36 m (6 × 6 m) | 3.5 m, 48 m (4 × 12 m) | 119 | 85 km/h | 151 km/h | 1.78 |
| video_2 | 3.5 m, 12 m (2 × 6 m) | 3.5 m, 13.5 m (3 × 4.5 m) | 31 | 18 km/h | 13 km/h | 0.81 |
| video_3 | 3.65 m, 18 m (2 × 9 m) | 3.65 m, 36 m (4 × 9 m) | 286 | 73 km/h | 80 km/h | 1.09 |

- **video_3:** the same lane and dash standard, with a different rectangle. The two agree within 9%.
- **video_1 and video_2:** both rectangles sit on the same lane lines and count the same dashes. The gap comes from the **assumed dash cycle**, not the geometry. Gemini assumed 12 m (3 m + 9 m) for video_1 and 4.5 m (a ramp pattern) for video_2.
- We keep ours:
  - For video_1, 12 m gives a median of 151 km/h for dense, wet traffic, which is not believable.
  - For video_2, the cross-ratio measurement (0.50 dash fraction) and IRC:35 §4.7.1 both point to the 3 m + 3 m pattern.
- The comparison confirms that **the dash cycle is the biggest uncertainty in this method**. Run it with `python compare_calibration.py --other gemini_calibration.yaml --label gemini`.

## Limitations and what I would do next

- **Calibration** assumes a flat road and a standard lane width and dash cycle. A ±5% error in those gives ±5% in every speed. video_1's dash length is assumed, not measured; see above. Next step: use a second known size in the scene (barrier post spacing, vehicle wheelbase), or GPS ground truth from a test car.
- **video_1 speeds fall towards the bottom of the frame** (median about 105 km/h at the top of the zone, 84 km/h lower down). Part of that is real lane differences, but the curved road also strains a single homography.
- **Speed outside the zone is not measured.** The homography gets worse further from the rectangle and on the curves (video_1 and video_2). Next step: one homography per carriageway, or a curved-road model.
- **ID switches still happen** in dense traffic after the 1.1 s freezes in video_1, and after the 3.08 s gap in video_3, which is longer than the 1.5 s buffer, so tracks are dropped on purpose. Next step: an appearance-based tracker (BoT-SORT with re-identification) to reconnect vehicles after long gaps.
- **Auto-rickshaws** are labelled car or motorcycle, because COCO has no rickshaw class. Next step: fine-tune YOLO on an Indian traffic dataset (for example IDD) that includes them.
- **Bonus ANPR** was not attempted. The core tasks came first.

## AI tools used

- **Gemini in Google AI Studio:** wrote the first version of `calibrate.py` and `run_speed.py` from my description of the approach. It also made the independent second calibration above (`gemini_calibration.yaml`).
- **Claude Code (Anthropic):** helped rework `run_speed.py`:
  - Real timestamps, measured fps, and stepping the tracker through frozen or missing frames.
  - The speed zone and the frame-edge cut-off check.
  - The empty-road images and the calibration checks (`check_dash_pattern.py`, `validate_speed_trap.py`, `compare_calibration.py`).
  - Drafting this README.
- I chose the calibration rectangles and checked the outputs by watching the videos. I can explain and change every step.
