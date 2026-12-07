import numpy as np
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline


def make_reader():
    return Pipeline(
        [
            ("csp", CSP(n_components=4, reg=None, log=True, norm_trace=False)),
            ("lda", LinearDiscriminantAnalysis()),
        ]
    )


dataset = BNCI2014_001()
paradigm = MotorImagery(
    events=["left_hand", "right_hand"],
    n_classes=2,
    fmin=8,
    fmax=30,
    tmin=0.0,
    tmax=4.0,
)
cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []

for subject in dataset.subject_list:
    X, y, metadata = paradigm.get_data(dataset, subjects=[subject])
    day1_mask = metadata["session"].to_numpy() == "0train"
    day2_mask = metadata["session"].to_numpy() == "1test"
    day1_X, day1_y = X[day1_mask], y[day1_mask]
    day2_X, day2_y = X[day2_mask], y[day2_mask]

    day1_scores = cross_val_score(
        make_reader(),
        day1_X,
        day1_y,
        cv=cross_validation,
        scoring="accuracy",
    )
    day1_reference = float(np.mean(day1_scores) * 100)

    reader = make_reader()
    reader.fit(day1_X, day1_y)
    day2_accuracy = float(reader.score(day2_X, day2_y) * 100)
    drop = day1_reference - day2_accuracy
    results.append((subject, day1_reference, day2_accuracy, drop))

    print(
        f"Subject {subject}: Day 1 reference {day1_reference:.1f}% "
        f"| Day 2 {day2_accuracy:.1f}% | Drop {drop:.1f} points"
    )

mean_day2_accuracy = float(np.mean([result[2] for result in results]))
mean_drop = float(np.mean([result[3] for result in results]))
print(f"Mean Day 2 accuracy: {mean_day2_accuracy:.1f}%")
print(f"Mean Day 1-to-Day 2 drop: {mean_drop:.1f} points")

if mean_day2_accuracy >= 70:
    print("Verdict: PASS")
else:
    print("Verdict: FAIL against the fixed 70% gate")
