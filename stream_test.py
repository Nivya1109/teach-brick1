import csv
import time

import mne
import numpy as np
from mne.datasets import eegbci
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline


def get_epochs(runs):
    files = eegbci.load_data(1, runs=list(runs))
    raws = [mne.io.read_raw_edf(file, preload=True) for file in files]
    for raw in raws:
        eegbci.standardize(raw)
    raw = mne.concatenate_raws(raws)
    raw.filter(8.0, 30.0, fir_design="firwin")

    events, event_id = mne.events_from_annotations(raw)
    epochs = mne.Epochs(
        raw,
        events,
        event_id={"T1": event_id["T1"], "T2": event_id["T2"]},
        tmin=0.0,
        tmax=4.0,
        baseline=None,
        preload=True,
    )

    X = epochs.get_data()
    y = (epochs.events[:, 2] == event_id["T2"]).astype(int)
    return X, y


train_X_parts = []
train_y_parts = []
for runs in ([6], [10]):
    X, y = get_epochs(runs)
    train_X_parts.append(X)
    train_y_parts.append(y)

train_X = np.concatenate(train_X_parts, axis=0)
train_y = np.concatenate(train_y_parts, axis=0)

pipeline = Pipeline(
    [
        ("csp", CSP(n_components=4, reg=None, log=True, norm_trace=False)),
        ("lda", LinearDiscriminantAnalysis()),
    ]
)
pipeline.fit(train_X, train_y)

stream_X, stream_y = get_epochs([14])
correct_count = 0
latencies_ms = []

total_pieces = len(stream_y)
with open("stream_log.csv", "w", newline="", encoding="utf-8") as log_file:
    writer = csv.writer(log_file, lineterminator="\n")
    writer.writerow(["piece", "prediction", "true_label", "result", "latency_ms"])

    for piece_number, (epoch, true_label) in enumerate(
        zip(stream_X, stream_y), start=1
    ):
        start_time = time.perf_counter()
        predicted_label = int(pipeline.predict(epoch[np.newaxis, ...])[0])
        latency_ms = (time.perf_counter() - start_time) * 1000
        latencies_ms.append(latency_ms)

        prediction = "RIGHT" if predicted_label == 1 else "LEFT"
        true_name = "RIGHT" if int(true_label) == 1 else "LEFT"
        result = "CORRECT" if predicted_label == int(true_label) else "WRONG"

        if result == "CORRECT":
            correct_count += 1

        print(
            f"Piece {piece_number}: predicted {prediction} | true {true_name} "
            f"| {result} | {latency_ms:.1f} ms"
        )
        writer.writerow(
            [piece_number, prediction, true_name, result, f"{latency_ms:.3f}"]
        )

        if piece_number < total_pieces:
            time.sleep(5)

accuracy = correct_count / total_pieces * 100
mean_latency_ms = float(np.mean(latencies_ms))
max_latency_ms = max(latencies_ms)

print(
    f"Stream total: {total_pieces} | Correct: {correct_count} "
    f"| Accuracy: {accuracy:.1f}% | Mean latency: {mean_latency_ms:.1f} ms "
    f"| Max latency: {max_latency_ms:.1f} ms"
)

if accuracy >= 80 and mean_latency_ms <= 1000:
    print("Verdict: PASS")
else:
    print("Verdict: FAIL against the fixed gate")
