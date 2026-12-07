import csv

import numpy as np
from mne.decoding import CSP
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline


np.random.seed(42)

SEED = 42
NOISE_LEVEL = 2.0
N_CHANNELS = 64
N_SAMPLES = 641
SAMPLE_RATE = 160.0
BANDPASS_HZ = (8.0, 30.0)
LEFT_HAND_CHANNELS = (12, 5, 19)  # C4, FC4, CP4
RIGHT_HAND_CHANNELS = (8, 1, 15)  # C3, FC3, CP3
CHANNEL_WEIGHTS = (1.0, 0.6, 0.6)
TRAIN_EPOCHS_PER_CLASS = 60
TRAIN_STRENGTH_RANGE = (0.2, 0.8)
STAIRCASE_STRENGTHS = np.round(np.arange(0.1, 1.21, 0.1), 1)
STAIRCASE_EPOCHS = 30
ATTEMPTS = 200
BLOCK_SIZE = 50
MIN_STRENGTH = 0.05
MAX_STRENGTH = 1.20
START_TARGET = 70.0
STEP_SIZE = 0.02
MAX_RUNS = 3

print(f"Random seed: {SEED}")
print("Fixed parameters:")
print(f"  Training epochs: {2 * TRAIN_EPOCHS_PER_CLASS} (60 left, 60 right)")
print(
    "  Training strength range: "
    f"{TRAIN_STRENGTH_RANGE[0]:.1f}-{TRAIN_STRENGTH_RANGE[1]:.1f} (evenly mixed)"
)
print(f"  Noise level: {NOISE_LEVEL:.1f}")
print(f"  Epoch shape: {N_CHANNELS} x {N_SAMPLES}")
print(f"  Sample rate: {SAMPLE_RATE:.0f} Hz")
print(f"  Bandpass: {BANDPASS_HZ[0]:.0f}-{BANDPASS_HZ[1]:.0f} Hz")
print("  Motor patterns: left hand C4/FC4/CP4; right hand C3/FC3/CP3")
print(f"  Staircase test epochs per strength: {STAIRCASE_EPOCHS}")
print(f"  Initial staircase target: {START_TARGET:.1f}%")
print(f"  Initial step size: {STEP_SIZE:.2f}")
print(f"  Strength range: {MIN_STRENGTH:.2f}-{MAX_STRENGTH:.2f}")
print(f"  Attempts per condition: {ATTEMPTS}")
print(f"  Block size: {BLOCK_SIZE}")
print(f"  Maximum runs: {MAX_RUNS}")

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


def make_reader():
    return Pipeline(
        [
            ("csp", CSP(n_components=4, reg=None, log=True, norm_trace=False)),
            ("lda", LinearDiscriminantAnalysis()),
        ]
    )


training_strengths = np.linspace(
    TRAIN_STRENGTH_RANGE[0],
    TRAIN_STRENGTH_RANGE[1],
    TRAIN_EPOCHS_PER_CLASS,
)
training_labels = ["LEFT"] * TRAIN_EPOCHS_PER_CLASS + ["RIGHT"] * TRAIN_EPOCHS_PER_CLASS
training_strengths = np.concatenate([training_strengths, training_strengths])
training_X = np.stack(
    [
        generate_epoch(label, strength)
        for label, strength in zip(training_labels, training_strengths)
    ]
)
training_y = np.asarray(training_labels)
reader = make_reader()
reader.fit(training_X, training_y)

staircase_results = []
for strength in STAIRCASE_STRENGTHS:
    labels = ["LEFT", "RIGHT"] * (STAIRCASE_EPOCHS // 2)
    test_X = np.stack([generate_epoch(label, strength) for label in labels])
    test_y = np.asarray(labels)
    accuracy = float(reader.score(test_X, test_y) * 100)
    staircase_results.append((float(strength), accuracy))

print("Staircase accuracy:")
print("  Strength | Accuracy")
for strength, accuracy in staircase_results:
    print(f"  {strength:.2f}     | {accuracy:.1f}%")

adjustments = []
run_results = []
current_target = START_TARGET
current_step_size = STEP_SIZE

with open("steering_working_log.csv", "w", newline="", encoding="utf-8") as log_file:
    writer = csv.writer(log_file, lineterminator="\n")
    writer.writerow(
        [
            "run",
            "condition",
            "attempt",
            "block",
            "true_label",
            "prediction",
            "correct",
            "strength",
            "staircase_target",
            "step_size",
        ]
    )

    for run_number in range(1, MAX_RUNS + 1):
        selected_strength, selected_accuracy = min(
            staircase_results,
            key=lambda result: abs(result[1] - current_target),
        )
        print(
            f"Run {run_number}: staircase target {current_target:.1f}% "
            f"-> start strength {selected_strength:.2f} "
            f"(staircase accuracy {selected_accuracy:.1f}%), "
            f"step size {current_step_size:.2f}"
        )

        np.random.seed(SEED)
        condition_results = {}

        for condition, condition_name in (
            ("A", "real feedback"),
            ("B", "sham feedback"),
        ):
            strength = selected_strength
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
                    strength = min(MAX_STRENGTH, strength + current_step_size)
                else:
                    strength = max(MIN_STRENGTH, strength - current_step_size)

                block = (attempt - 1) // BLOCK_SIZE + 1
                writer.writerow(
                    [
                        run_number,
                        condition,
                        attempt,
                        block,
                        true_label,
                        prediction,
                        correct,
                        f"{attempt_strength:.4f}",
                        f"{current_target:.1f}",
                        f"{current_step_size:.2f}",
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

        condition_a_first = condition_results["A"][0]
        condition_a_last = condition_results["A"][-1]
        condition_b_last = condition_results["B"][-1]
        success = (
            condition_a_last - condition_a_first >= 15.0
            and condition_a_last - condition_b_last >= 10.0
        )
        run_results.append(
            {
                "run": run_number,
                "target": current_target,
                "start_strength": selected_strength,
                "step_size": current_step_size,
                "blocks": condition_results,
                "success": success,
            }
        )

        if success:
            print("Verdict: SUCCESS")
            break

        if run_number == MAX_RUNS:
            print("Verdict: FAIL against the working-build criterion")
            break

        if run_number == 1:
            new_target = 65.0
            reason = (
                "the first run missed the success criterion; move the staircase "
                "target toward the lower allowed end to provide more room for "
                "condition A to improve"
            )
            print(
                f"Adjustment before run {run_number + 1}: staircase target "
                f"{current_target:.1f}% -> {new_target:.1f}% because {reason}."
            )
            adjustments.append(
                f"Before run {run_number + 1}: target {current_target:.1f}% "
                f"-> {new_target:.1f}%; {reason}."
            )
            current_target = new_target
        else:
            new_step_size = 0.03
            reason = (
                "the second run missed the success criterion; increase the "
                "symmetric learning step to the allowed maximum so real "
                "feedback can move strength faster"
            )
            print(
                f"Adjustment before run {run_number + 1}: step size "
                f"{current_step_size:.2f} -> {new_step_size:.2f} because {reason}."
            )
            adjustments.append(
                f"Before run {run_number + 1}: step size "
                f"{current_step_size:.2f} -> {new_step_size:.2f}; {reason}."
            )
            current_step_size = new_step_size

print("Adjustments made:")
if adjustments:
    for adjustment in adjustments:
        print(f"  {adjustment}")
else:
    print("  None; the first run met the success criterion.")
