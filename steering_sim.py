import csv

import numpy as np
from mne.decoding import CSP
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline


np.random.seed(42)

SEED = 42
MIN_STRENGTH = 0.05
MAX_STRENGTH = 1.20
START_STRENGTH = 0.10
CALIBRATION_STRENGTH = 0.30
STEP_SIZE = 0.01
NOISE_LEVEL = 2.0
ATTEMPTS = 200
BLOCK_SIZE = 50
N_CHANNELS = 64
N_SAMPLES = 641
SAMPLE_RATE = 160.0
BANDPASS_HZ = (8.0, 30.0)
LEFT_HAND_CHANNELS = (12, 5, 19)  # C4, FC4, CP4
RIGHT_HAND_CHANNELS = (8, 1, 15)  # C3, FC3, CP3
CHANNEL_WEIGHTS = (1.0, 0.6, 0.6)

print(f"Random seed: {SEED}")
print("Fixed parameters:")
print(f"  Start strength: {START_STRENGTH:.2f}")
print(f"  Minimum strength: {MIN_STRENGTH:.2f}")
print(f"  Strength cap: {MAX_STRENGTH:.2f}")
print(f"  Calibration strength: {CALIBRATION_STRENGTH:.2f}")
print(f"  Step size: {STEP_SIZE:.2f}")
print(f"  Noise level: {NOISE_LEVEL:.1f}")
print(f"  Attempts per condition: {ATTEMPTS}")
print(f"  Block size: {BLOCK_SIZE}")
print(f"  Epoch shape: {N_CHANNELS} x {N_SAMPLES}")
print(f"  Sample rate: {SAMPLE_RATE:.0f} Hz")
print(f"  Bandpass: {BANDPASS_HZ[0]:.0f}-{BANDPASS_HZ[1]:.0f} Hz")
print("  Motor patterns: left hand C4/FC4/CP4; right hand C3/FC3/CP3")

filter_sos = butter(
    4,
    BANDPASS_HZ,
    btype="bandpass",
    fs=SAMPLE_RATE,
    output="sos",
)
time = np.arange(N_SAMPLES) / SAMPLE_RATE


def generate_epoch(label, strength):
    noise = np.random.normal(
        loc=0.0,
        scale=NOISE_LEVEL,
        size=(N_CHANNELS, N_SAMPLES),
    )
    epoch = sosfiltfilt(filter_sos, noise, axis=-1)

    phase = np.random.uniform(0.0, 2.0 * np.pi)
    pattern = np.sin(2.0 * np.pi * 10.0 * time + phase) * strength
    channels = LEFT_HAND_CHANNELS if label == "LEFT" else RIGHT_HAND_CHANNELS
    for channel, weight in zip(channels, CHANNEL_WEIGHTS):
        epoch[channel] += weight * pattern
    return epoch


calibration_labels = ["LEFT", "RIGHT"] * 30
calibration_X = np.stack(
    [generate_epoch(label, CALIBRATION_STRENGTH) for label in calibration_labels]
)
calibration_y = np.asarray(calibration_labels)
reader = Pipeline(
    [
        ("csp", CSP(n_components=4, reg=None, log=True, norm_trace=False)),
        ("lda", LinearDiscriminantAnalysis()),
    ]
)
reader.fit(calibration_X, calibration_y)

condition_results = {}

with open("steering_log_attempt2.csv", "w", newline="", encoding="utf-8") as log_file:
    writer = csv.writer(log_file, lineterminator="\n")
    writer.writerow(
        ["condition", "attempt", "block", "true_label", "prediction", "correct", "strength"]
    )

    for condition, condition_name in (
        ("A", "real feedback"),
        ("B", "sham feedback"),
    ):
        strength = START_STRENGTH
        correct_by_attempt = []

        for attempt in range(1, ATTEMPTS + 1):
            true_label = "LEFT" if attempt % 2 == 1 else "RIGHT"
            attempt_strength = strength
            epoch = generate_epoch(true_label, attempt_strength)
            prediction = str(reader.predict(epoch[np.newaxis, ...])[0])
            correct = prediction == true_label
            correct_by_attempt.append(correct)

            if condition == "A":
                feedback_correct = correct
            else:
                feedback_correct = bool(np.random.randint(0, 2))

            if feedback_correct:
                strength = min(MAX_STRENGTH, strength + STEP_SIZE)
            else:
                strength = max(MIN_STRENGTH, strength - STEP_SIZE)

            block = (attempt - 1) // BLOCK_SIZE + 1
            writer.writerow(
                [
                    condition,
                    attempt,
                    block,
                    true_label,
                    prediction,
                    correct,
                    f"{attempt_strength:.4f}",
                ]
            )

        block_accuracies = [
            float(
                np.mean(
                    correct_by_attempt[
                        block_index * BLOCK_SIZE : (block_index + 1) * BLOCK_SIZE
                    ]
                )
                * 100
            )
            for block_index in range(ATTEMPTS // BLOCK_SIZE)
        ]
        condition_results[condition] = block_accuracies

        print(f"Condition {condition} ({condition_name}):")
        for block_number, accuracy in enumerate(block_accuracies, start=1):
            print(f"  Block {block_number}: {accuracy:.1f}%")
        print(
            f"  First block vs last block: {block_accuracies[0]:.1f}% "
            f"-> {block_accuracies[-1]:.1f}%"
        )

condition_a_first, condition_a_last = (
    condition_results["A"][0],
    condition_results["A"][-1],
)
condition_b_last = condition_results["B"][-1]

if (
    condition_a_last - condition_a_first >= 15.0
    and condition_a_last - condition_b_last >= 10.0
):
    print("Verdict: PASS")
else:
    print("Verdict: FAIL against the fixed gate")
