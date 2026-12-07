# Leave-One-Subject-Out Results

Each subject was processed with channel standardization, an 8–30 Hz bandpass filter, and 4-second epochs.
CSP extracted four spatial features and LDA classified left versus right motor imagery.
For each result, the model was trained on the other nine subjects and tested only on the held-out subject.
No subject appeared in both the training set and test set for a given result.

| Subject | Accuracy |
| --- | ---: |
| 1 | 48.9% |
| 2 | 68.9% |
| 3 | 48.9% |
| 4 | 46.7% |
| 5 | 53.3% |
| 6 | 40.0% |
| 7 | 51.1% |
| 8 | 68.9% |
| 9 | 48.9% |
| 10 | 68.9% |

Mean LOSO accuracy: 54.4%
Fixed gate: 70%
Verdict: FAIL


## Attempt 2

This method estimated OAS covariance matrices for each epoch and mapped them into tangent space.
A logistic regression classifier then learned left-versus-right motor imagery across the nine training subjects.
The held-out subject was tested without appearing in training.

| Subject | Accuracy |
| --- | ---: |
| 1 | 64.4% |
| 2 | 71.1% |
| 3 | 46.7% |
| 4 | 55.6% |
| 5 | 53.3% |
| 6 | 48.9% |
| 7 | 60.0% |
| 8 | 55.6% |
| 9 | 53.3% |
| 10 | 66.7% |

Mean LOSO accuracy (Attempt 2): 57.6%
Fixed gate: 70%
Verdict: FAIL

## Brick 1b — Calibration-Assisted Reading

For each test subject, CSP+LDA was trained on all epochs from the other nine subjects plus run 6 from the test subject.
Runs 10 and 14 from that test subject were used only for testing, and calibration run 6 was never included in test data.
The method used the same channel standardization, 8–30 Hz filtering, 4-second epochs, CSP settings, and LDA as Brick 1.

| Subject | Accuracy |
| --- | ---: |
| 1 | 56.7% |
| 2 | 83.3% |
| 3 | 46.7% |
| 4 | 46.7% |
| 5 | 46.7% |
| 6 | 40.0% |
| 7 | 50.0% |
| 8 | 60.0% |
| 9 | 56.7% |
| 10 | 66.7% |

Mean Brick 1b accuracy: 55.3%
Fixed gate: 70%
Verdict: FAIL

## Phase 2 — Offline Closed Loop

The Phase 2 reader trained on subject 1 runs 6 and 10, then replayed run 14 one epoch at a time as if live.
Run 14 was never used for training, and every replayed piece was printed and written to feedback_log.csv.
Replay accuracy: 86.7% (13/15 correct)
Step 5 scored 88.9% with same-session cross-validation; this replay test is harder because run 14 is a separate session the reader never trained on.

## Phase 3-Sim — Live Streaming Test

Subject 1's Phase 2 CSP+LDA reader was trained on runs 6 and 10 using the standard preprocessing pipeline.
It then streamed subject 1 run 14's epochs in order at five-second intervals, logging each prediction and its latency to stream_log.csv.

Total pieces: 15
Correct: 13
Accuracy: 86.7%
Mean latency: 2.6 ms
Max latency: 9.4 ms
Verdict: PASS

## Brick 2 — Cross-Day Test

MOABB's BNCI2014_001 data was filtered to 8–30 Hz and left/right-hand imagery for all 9 subjects.
For each subject, we measured 5-fold session 1 reference accuracy, then trained CSP (4 components) + LDA on session 1 and tested on session 2.

| Subject | Day 1 reference | Day 2 accuracy | Drop (points) |
| ---: | ---: | ---: | ---: |
| 1 | 84.7% | 83.3% | 1.4 |
| 2 | 58.3% | 48.6% | 9.7 |
| 3 | 95.8% | 89.6% | 6.3 |
| 4 | 66.0% | 70.8% | -4.8 |
| 5 | 52.7% | 56.2% | -3.5 |
| 6 | 65.9% | 72.9% | -7.0 |
| 7 | 74.3% | 51.4% | 22.9 |
| 8 | 96.6% | 93.8% | 2.8 |
| 9 | 77.9% | 89.6% | -11.7 |

Mean Day 2 accuracy: 72.9%
Mean Day 1-to-Day 2 drop: 1.8 points
Verdict: PASS

## Phase 4 — Steering in Simulation

A frozen CSP+LDA reader was calibrated on 60 synthetic 64 x 641 epochs (30 per class) with a fixed medium-strength motor pattern and band-limited noise.
Two conditions each ran 200 alternating left/right attempts in four blocks: real feedback adjusted pattern strength from reader correctness, while sham feedback used random scores.

| Condition | Block 1 | Block 2 | Block 3 | Block 4 | First vs last |
| --- | ---: | ---: | ---: | ---: | ---: |
| A: real feedback | 92.0% | 100.0% | 100.0% | 100.0% | 92.0% -> 100.0% |
| B: sham feedback | 84.0% | 100.0% | 100.0% | 100.0% | 84.0% -> 100.0% |

Fixed parameters: random seed 42; start/minimum strength 0.15; calibration strength 0.50; step size 0.01; noise level 1.0; 200 attempts per condition; 50 attempts per block; 64 channels x 641 samples; 160 Hz; 8-30 Hz bandpass.

Verdict: FAIL against the fixed gate

## Phase 4 — Attempt 2

The frozen reader was trained on 60 synthetic calibration epochs; each condition ran 200 alternating left/right attempts in four blocks of 50.
Condition A updated strength from reader correctness, while condition B used random feedback; the first block was reported as observed, without tuning.

| Condition | Block 1 | Block 2 | Block 3 | Block 4 | First vs last |
| --- | ---: | ---: | ---: | ---: | ---: |
| A: real feedback | 42.0% | 44.0% | 54.0% | 48.0% | 42.0% -> 48.0% |
| B: sham feedback | 58.0% | 44.0% | 56.0% | 50.0% | 58.0% -> 50.0% |

Fixed parameters: seed 42; start strength 0.10; minimum strength 0.05; calibration strength 0.30; noise level 2.0; strength cap 1.20; symmetric step size 0.01; 200 attempts per condition; block size 50; 64 channels x 641 samples; 160 Hz; 8-30 Hz bandpass.

Verdict: FAIL against the fixed gate
