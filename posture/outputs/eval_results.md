## Evaluation

- **hand_labelled_rows**: 228
- **scored_person_instances**: 215
- **accuracy**: 0.735
- **macro_f1**: 0.695
- **predicted_unknown_on_scored**: 38
- **missed_detections**: 1
- **missed_by_class**: {'Lying down': 1}
- **false_detections**: 6
- **excluded_transitions**: 6
- **gt_unknown_excluded**: 0
- **end_to_end_accuracy_incl_missed**: 0.731
- **prediction_column**: label

### Per-class

|            |   precision |   recall |    f1 |   support |
|:-----------|------------:|---------:|------:|----------:|
| Standing   |       0.876 |    0.924 | 0.899 |        92 |
| Sitting    |       0     |    0     | 0     |         0 |
| Lying down |       1     |    0.649 | 0.787 |        94 |
| Bending    |       0.75  |    0.462 | 0.571 |        13 |
| Squatting  |       0.857 |    0.375 | 0.522 |        16 |

### Confusion matrix (rows = hand label, columns = prediction)

|                 |   pred Standing |   pred Sitting |   pred Lying down |   pred Bending |   pred Squatting |   pred Unknown |
|:----------------|----------------:|---------------:|------------------:|---------------:|-----------------:|---------------:|
| true Standing   |              85 |              1 |                 0 |              1 |                0 |              5 |
| true Sitting    |               0 |              0 |                 0 |              0 |                0 |              0 |
| true Lying down |               0 |              0 |                61 |              0 |                0 |             33 |
| true Bending    |               6 |              0 |                 0 |              6 |                1 |              0 |
| true Squatting  |               6 |              3 |                 0 |              1 |                6 |              0 |
