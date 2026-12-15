# Detect Technologies take-home: two computer-vision assignments

This repository holds both problems from the take-home. Each folder has its own README, with setup, one command to run, results and the write-up.

| Folder | Problem | Main outputs |
|---|---|---|
| [vehicle_speed/](vehicle_speed/) | Vehicle detection, tracking and speed estimation from CCTV, with different frame rates and frame loss | `vehicle_speed/outputs/video_{1,2,3}_out.mp4` and `video_{1,2,3}_summary.csv` |
| [posture/](posture/) | Posture estimation (Standing, Sitting, Lying down, Bending, Squatting) with a hand-labelled evaluation | `posture/outputs/posture_input_posture.mp4`, `eval_results.md`, `confusion_matrix.png` |

Both parts use Python 3.12 and pinned dependencies, and run on a laptop CPU. They were tested on an Intel Core i7-9750H with no GPU. Free Google Colab also works.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r vehicle_speed/requirements.txt -r posture/requirements.txt
```

The vehicle videos provided with the assignment are not included in this repository. Put `video_1.mp4`, `video_2.mp4` and `video_3.mp4` in a `videos/` folder at the repository root.

For the posture part, `posture/data/get_input.sh` downloads and joins the free Mixkit clips.
