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
STAIRCASE_TARGET = 70.0
PRACTICE_ATTEMPTS = 200
PRACTICE_BLOCK_SIZE = 50
PRACTICE_STOP_STRENGTH = 0.90
MORNING_ATTEMPTS = 50
MIN_STRENGTH = 0.05
MAX_STRENGTH = 1.20
PRACTICE_STEP_SIZE = 0.02
INITIAL_FORGETTING_FACTOR = 0.85
INITIAL_REACTIVATION_ATTEMPTS = 20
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
print(f"  Staircase target: {STAIRCASE_TARGET:.1f}%")
print(f"  Practice attempts: {PRACTICE_ATTEMPTS}")
print(f"  Practice step size: {PRACTICE_STEP_SIZE:.2f}")
print(f"  Practice stop strength: {PRACTICE_STOP_STRENGTH:.2f}")
print(f"  Strength range: {MIN_STRENGTH:.2f}-{MAX_STRENGTH:.2f}")
print(f"  Initial forgetting factor: {INITIAL_FORGETTING_FACTOR:.2f}")
print(f"  Initial reactivation attempts: {INITIAL_REACTIVATION_ATTEMPTS}")
print(f"  Reactivation step size: {PRACTICE_STEP_SIZE / 2:.2f}")
print(f"  Morning test attempts per night: {MORNING_ATTEMPTS}")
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


def log_attempt(
    writer,
    run_number,
    phase,
    attempt,
    block,
    label,
    prediction,
    correct,
    strength,
    forgetting_factor,
    reactivation_attempts,
):
    writer.writerow(
        [
            run_number,
            phase,
            attempt,
            block,
            label,
            prediction,
            correct,
            f"{strength:.4f}",
            f"{forgetting_factor:.2f}",
            reactivation_attempts,
            "",
        ]
    )


def get_morning_accuracy(reader, strength, phase, writer, run_number, factor, reactivation_count):
    labels = ["LEFT", "RIGHT"] * (MORNING_ATTEMPTS // 2)
    correct_by_attempt = []
    for attempt, label in enumerate(labels, start=1):
        epoch = generate_epoch(label, strength)
        prediction = str(reader.predict(epoch[np.newaxis, ...])[0])
        correct = prediction == label
        correct_by_attempt.append(correct)
        log_attempt(
            writer,
            run_number,
            phase,
            attempt,
            1,
            label,
            prediction,
            correct,
            strength,
            factor,
            reactivation_count,
        )
    return float(np.mean(correct_by_attempt) * 100)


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

start_strength, start_accuracy = min(
    staircase_results,
    key=lambda result: abs(result[1] - STAIRCASE_TARGET),
)
print(
    f"Selected start strength: {start_strength:.2f} "
    f"(staircase accuracy {start_accuracy:.1f}%)"
)

adjustments = []
run_results = []
forgetting_factor = INITIAL_FORGETTING_FACTOR
reactivation_attempts = INITIAL_REACTIVATION_ATTEMPTS

with open("lockin_log.csv", "w", newline="", encoding="utf-8") as log_file:
    writer = csv.writer(log_file, lineterminator="\n")
    writer.writerow(
        [
            "run",
            "phase",
            "attempt",
            "block",
            "true_label",
            "prediction",
            "correct",
            "strength",
            "forgetting_factor",
            "reactivation_attempts",
            "note",
        ]
    )

    for run_number in range(1, MAX_RUNS + 1):
        np.random.seed(SEED)
        print(
            f"Run {run_number}: forgetting factor {forgetting_factor:.2f} | "
            f"reactivation attempts {reactivation_attempts}"
        )

        strength = start_strength
        practice_correct = []
        for attempt in range(1, PRACTICE_ATTEMPTS + 1):
            label = "LEFT" if attempt % 2 == 1 else "RIGHT"
            attempt_strength = strength
            epoch = generate_epoch(label, attempt_strength)
            prediction = str(reader.predict(epoch[np.newaxis, ...])[0])
            correct = prediction == label
            practice_correct.append(correct)

            if correct:
                strength = min(
                    PRACTICE_STOP_STRENGTH,
                    strength + PRACTICE_STEP_SIZE,
                )
            else:
                strength = max(MIN_STRENGTH, strength - PRACTICE_STEP_SIZE)

            block = (attempt - 1) // PRACTICE_BLOCK_SIZE + 1
            log_attempt(
                writer,
                run_number,
                "practice",
                attempt,
                block,
                label,
                prediction,
                correct,
                attempt_strength,
                forgetting_factor,
                reactivation_attempts,
            )

            if strength >= PRACTICE_STOP_STRENGTH:
                break

        practice_block_count = min(PRACTICE_BLOCK_SIZE, len(practice_correct))
        practiced_accuracy = float(
            np.mean(practice_correct[-practice_block_count:]) * 100
        )
        practiced_strength = strength
        strength_after_forgetting = practiced_strength * forgetting_factor
        night_a_strength = strength_after_forgetting
        night_b_strength = strength_after_forgetting

        print(f"  Practice final-block accuracy: {practiced_accuracy:.1f}%")
        print(f"  Practice attempts completed: {len(practice_correct)}")
        print(f"  Practiced strength: {practiced_strength:.4f}")
        print(f"  Strength after forgetting: {strength_after_forgetting:.4f}")
        print(f"  Night A final strength: {night_a_strength:.4f}")

        for attempt in range(1, reactivation_attempts + 1):
            label = "LEFT" if attempt % 2 == 1 else "RIGHT"
            attempt_strength = night_b_strength
            epoch = generate_epoch(label, attempt_strength)
            prediction = str(reader.predict(epoch[np.newaxis, ...])[0])
            correct = prediction == label

            if correct:
                night_b_strength = min(
                    practiced_strength,
                    night_b_strength + PRACTICE_STEP_SIZE / 2.0,
                )
            else:
                night_b_strength = max(
                    MIN_STRENGTH,
                    night_b_strength - PRACTICE_STEP_SIZE / 2.0,
                )

            log_attempt(
                writer,
                run_number,
                "night_b_reactivation",
                attempt,
                0,
                label,
                prediction,
                correct,
                attempt_strength,
                forgetting_factor,
                reactivation_attempts,
            )

        print(f"  Night B final strength: {night_b_strength:.4f}")

        night_a_accuracy = get_morning_accuracy(
            reader,
            night_a_strength,
            "morning_a",
            writer,
            run_number,
            forgetting_factor,
            reactivation_attempts,
        )
        night_b_accuracy = get_morning_accuracy(
            reader,
            night_b_strength,
            "morning_b",
            writer,
            run_number,
            forgetting_factor,
            reactivation_attempts,
        )
        night_a_loss = practiced_accuracy - night_a_accuracy
        night_b_loss = practiced_accuracy - night_b_accuracy
        success = night_b_accuracy - night_a_accuracy >= 10.0

        print(
            f"  Night A (plain rest): Morning accuracy {night_a_accuracy:.1f}% | "
            f"Lost from practiced accuracy {night_a_loss:.1f} points"
        )
        print(
            f"  Night B (lock-in): Morning accuracy {night_b_accuracy:.1f}% | "
            f"Lost from practiced accuracy {night_b_loss:.1f} points"
        )
        print(
            f"  Night B advantage over Night A: "
            f"{night_b_accuracy - night_a_accuracy:.1f} points"
        )

        run_results.append(
            {
                "run": run_number,
                "forgetting_factor": forgetting_factor,
                "reactivation_attempts": reactivation_attempts,
                "practiced_accuracy": practiced_accuracy,
                "practiced_strength": practiced_strength,
                "night_a_strength": night_a_strength,
                "night_b_strength": night_b_strength,
                "night_a_accuracy": night_a_accuracy,
                "night_b_accuracy": night_b_accuracy,
                "night_a_loss": night_a_loss,
                "night_b_loss": night_b_loss,
                "success": success,
            }
        )

        if success:
            print("Verdict: SUCCESS")
            break

        if run_number == MAX_RUNS:
            print("Verdict: FAIL against the lock-in criterion")
            break

        if run_number == 1:
            new_reactivation_attempts = min(40, reactivation_attempts + 10)
            reason = (
                f"Night B advantage was {night_b_accuracy - night_a_accuracy:.1f} "
                "points, below the required 10; add more real-feedback "
                "reactivation attempts"
            )
            print(
                f"  Adjustment before run {run_number + 1}: reactivation attempts "
                f"{reactivation_attempts} -> {new_reactivation_attempts} because {reason}."
            )
            adjustments.append(
                f"Before run {run_number + 1}: reactivation attempts "
                f"{reactivation_attempts} -> {new_reactivation_attempts}; {reason}."
            )
            writer.writerow(
                [
                    run_number,
                    "adjustment",
                    0,
                    0,
                    "",
                    "",
                    "",
                    "",
                    f"{forgetting_factor:.2f}",
                    new_reactivation_attempts,
                    adjustments[-1],
                ]
            )
            reactivation_attempts = new_reactivation_attempts
        else:
            new_forgetting_factor = 0.70
            reason = (
                f"Night B advantage was {night_b_accuracy - night_a_accuracy:.1f} "
                "points after 30 reactivations, below the required 10; lower "
                "modeled retention to move the morning tests away from the ceiling"
            )
            print(
                f"  Adjustment before run {run_number + 1}: forgetting factor "
                f"{forgetting_factor:.2f} -> {new_forgetting_factor:.2f} because {reason}."
            )
            adjustments.append(
                f"Before run {run_number + 1}: forgetting factor "
                f"{forgetting_factor:.2f} -> {new_forgetting_factor:.2f}; {reason}."
            )
            writer.writerow(
                [
                    run_number,
                    "adjustment",
                    0,
                    0,
                    "",
                    "",
                    "",
                    "",
                    f"{new_forgetting_factor:.2f}",
                    reactivation_attempts,
                    adjustments[-1],
                ]
            )
            forgetting_factor = new_forgetting_factor

print("Adjustments made:")
if adjustments:
    for adjustment in adjustments:
        print(f"  {adjustment}")
else:
    print("  None; the first run met the success criterion.")
