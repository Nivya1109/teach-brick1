# Phase 4 — Steering in Simulation (Feedback Loop Test)

## The idea

Until now nothing in our tests learned — the recordings were fixed. Phase 4 builds a simulated learner: a program that produces brain-like patterns and practices with feedback from the reader. We test whether real feedback helps it improve more than fake (sham) feedback. This tests our feedback loop, not real human learning.

## The design

Fixed in advance:

- A simulated learner program generates epochs with an adjustable pattern strength plus noise. All parameters and a fixed random seed are written in the code before any run.
- Two conditions use the same learner settings:
  - Condition A, real feedback: after each attempt, the reader scores pattern clarity and the learner adjusts using a fixed learning rule.
  - Condition B, sham feedback: the learner receives random scores instead.
- Run 200 attempts per condition, divided into 4 blocks of 50.
- Report reader accuracy for every block in each condition, and compare the first and last blocks.

## The gate

Fixed in advance and does not move: PASS if condition A's last-block accuracy is at least 15 percentage points higher than its first-block accuracy, and at least 10 percentage points higher than condition B's last-block accuracy. Otherwise FAIL, recorded as FAIL. One run as designed.

## What this is not

This is not a real person, real learning, or teaching — it is a simulation proving the feedback loop works, as a rehearsal for any future human steering test.

## Attempt 2 — design note (written before the run)
Attempt 1 failed for two diagnosed reasons: (1) the patterns were too easy — the reader started at 92%/84%, leaving no room to improve (ceiling effect); (2) the learning rule was asymmetric (up 0.01, down 0.005), so even random feedback drifted strength upward and the sham condition improved too.
Attempt 2 changes ONLY: harder generation parameters (start strength 0.10, minimum strength 0.05, calibration strength 0.30, noise level 2.0, strength cap 1.20) and a symmetric step rule (correct: +0.01, wrong: -0.01). Everything else is identical to Attempt 1: seed 42, frozen reader trained on 60 calibration epochs, 200 attempts per condition in 4 blocks of 50, same gate — PASS if condition A last block is at least 15 points above condition A first block AND at least 10 points above condition B last block. Parameters are fixed by this note; if the first block does not land near 55–65%, that is reported as part of the result — no mid-run tuning.
