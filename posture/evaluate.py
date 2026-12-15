"""Score the pipeline against the hand labels.

Reports, as the brief asks:
  - overall accuracy, per-class precision / recall / F1, confusion matrix
  - missed detections SEPARATELY from wrong posture labels
  - how often the pipeline said Unknown
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from posture_rules import LABELS, UNKNOWN

BOX = ["x1", "y1", "x2", "y2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="labels/labels.csv")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--column", default="label", help="'label' (smoothed, final) or 'raw_label'")
    args = ap.parse_args()

    gt = pd.read_csv(args.labels)
    pred = pd.read_csv(args.pred)
    for df in (gt, pred):
        df[BOX] = df[BOX].round(1)

    det = gt[gt["source"] == "det"].merge(pred, on=["frame"] + BOX, how="left")
    missed = gt[gt["source"] == "missed"]
    n_transition = int((det["gt"] == "Transition").sum())
    n_false_det = int((det["gt"] == "NotPerson").sum())
    n_gt_unknown = int((det["gt"] == "Unknown").sum())

    scored = det[det["gt"].isin(LABELS)]
    y_true, y_pred = scored["gt"], scored[args.column]
    cols = LABELS + [UNKNOWN]

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=cols)[: len(LABELS)]  # rows: true postures only

    missed_posture = missed[missed["gt"].isin(LABELS)]
    end_to_end = (y_true == y_pred).sum() / max(1, len(scored) + len(missed_posture))

    per_class = pd.DataFrame({"precision": p, "recall": r, "f1": f1, "support": support}, index=LABELS).round(3)
    cm_df = pd.DataFrame(cm, index=[f"true {l}" for l in LABELS], columns=[f"pred {c}" for c in cols])

    summary = {
        "hand_labelled_rows": len(gt),
        "scored_person_instances": len(scored),
        "accuracy": round(acc, 3),
        "macro_f1": round(float(f1[support > 0].mean()) if (support > 0).any() else 0.0, 3),
        "predicted_unknown_on_scored": int((y_pred == UNKNOWN).sum()),
        "missed_detections": len(missed),
        "missed_by_class": missed["gt"].value_counts().to_dict(),
        "false_detections": n_false_det,
        "excluded_transitions": n_transition,
        "gt_unknown_excluded": n_gt_unknown,
        "end_to_end_accuracy_incl_missed": round(float(end_to_end), 3),
        "prediction_column": args.column,
    }

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    with (out / "eval_results.md").open("w") as f:
        f.write("## Evaluation\n\n")
        for k, v in summary.items():
            f.write(f"- **{k}**: {v}\n")
        f.write("\n### Per-class\n\n" + per_class.to_markdown() + "\n")
        f.write("\n### Confusion matrix (rows = hand label, columns = prediction)\n\n" + cm_df.to_markdown() + "\n")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("hand label")
    ax.set_title(f"Confusion matrix (accuracy {acc:.2f}, n={len(scored)})")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=120)

    print(json.dumps(summary, indent=2))
    print(per_class.to_string())
    print(cm_df.to_string())
    if len(gt) < 200:
        print(f"\nWARNING: only {len(gt)} labelled rows; the brief asks for at least 200.")


if __name__ == "__main__":
    main()
