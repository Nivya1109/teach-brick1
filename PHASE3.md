# Phase 3 — Live Read-Only Test (Cross-Day)

## The idea

Phases 1–2 read recorded brains. Phase 3 reads a real person wearing a real EEG headband, live, and asks the only question that matters for a future gadget: does the reading still work on a different day, without starting over? This phase is read-only — the device only listens. It teaches nothing and stimulates nothing.

## Status

CHARTER ONLY. Hardware is NOT bought yet. Buying hardware is a separate future decision, after a job/budget exists. Until then this phase is a design on paper.

## Hardware plan

OpenBCI Ganglion-class 4-channel board (~$625) with electrodes over C3 and C4 (the hand-imagery spots), plus basic electrodes/paste (~$45–80). Explicitly NOT a Muse headband — its sensors sit on the forehead and cannot read hand imagery. Prices are 2026 research figures, to be re-checked at purchase time.

## The test

- People: 3–5 testers, starting with me. (Reason recorded: ~15–30% of people cannot produce reliable motor-imagery patterns — 'BCI illiteracy' — so failing on one person does not kill the approach.)
- Day 1: fit the headband, calibrate the reader mainly on that person's own data (Brick 1's finding), record accuracy.
- Days 2–7: each day, the person wears the headband and imagines left/right on cue; the reader answers live; accuracy is logged per day. Recalibration each day is capped at 2 minutes — no full retraining.
- Log every day honestly, including bad days and the reasons (hair, fit, tiredness).

## Gate

PASS if accuracy on day 7 is within 10 points of day 1, with only the capped 2-minute recalibrations. Otherwise FAIL, recorded as FAIL.

## Safety

Read-only listening only; skin irritation is the expected worst side effect; anyone can stop any session at any time; brain data stays on my own machine, deletable, never sold.
