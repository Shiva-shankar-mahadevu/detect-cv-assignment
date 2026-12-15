"""Three-way comparison: hand labels (ground truth) vs a second rater (Gemini) vs the pipeline.

- hand vs Gemini: how much two independent labellers agree (Cohen's kappa).
  This tells us how hard / ambiguous the labels themselves are.
- pipeline vs hand: the official score (see evaluate.py).
- pipeline vs Gemini: a second opinion on the pipeline's errors.

Gemini's labels are NOT used as ground truth anywhere.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

from posture_rules import LABELS

BOX = ["x1", "y1", "x2", "y2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", default="labels/labels.csv")
    ap.add_argument("--second", default="labels/gemini_labels.csv")
    ap.add_argument("--pred", default="outputs/posture_input_predictions.csv")
    args = ap.parse_args()

    hand = pd.read_csv(args.hand)
    hand = hand[hand["source"] == "det"][["frame"] + BOX + ["gt"]]
    second = pd.read_csv(args.second)[["frame", "box_no", "label"]].rename(columns={"label": "second"})
    pred = pd.read_csv(args.pred)
    pred["box_no"] = pred.groupby("frame").cumcount() + 1  # same numbering as the labelling images
    for df in (hand, pred):
        df[BOX] = df[BOX].round(1)

    m = pred.merge(hand, on=["frame"] + BOX, how="inner").merge(second, on=["frame", "box_no"], how="inner")
    m = m[m["gt"].isin(LABELS)]
    lines = [f"Compared person-instances (hand label is one of the 5 postures): {len(m)}", ""]
    pairs = [("hand vs Gemini", "gt", "second"), ("pipeline vs hand (official)", "gt", "label"),
             ("pipeline vs Gemini", "second", "label")]
    lines += ["| pair | agreement | Cohen's kappa |", "|---|---|---|"]
    for name, a, b in pairs:
        lines.append(f"| {name} | {accuracy_score(m[a], m[b]):.2f} | {cohen_kappa_score(m[a], m[b]):.2f} |")
    cm = pd.DataFrame(confusion_matrix(m["gt"], m["second"], labels=LABELS + ["Unknown"])[: len(LABELS)],
                      index=[f"hand {l}" for l in LABELS], columns=[f"Gemini {l}" for l in LABELS + ["Unknown"]])
    lines += ["", "Where hand and Gemini disagree (rows = hand, columns = Gemini):", "", cm.to_markdown()]
    both_wrong = m[(m["label"] != m["gt"]) & (m["second"] == m["gt"])]
    lines += ["", f"Pipeline wrong where Gemini agreed with the hand label: {len(both_wrong)} "
                  f"(clear pipeline errors). Frames: {sorted(both_wrong['frame'].unique().tolist())[:20]}"]
    report = "\n".join(lines)
    Path("outputs/rater_comparison.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
