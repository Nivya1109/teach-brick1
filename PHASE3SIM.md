# Phase 3-Sim — Live Streaming Test (Virtual Wearing)

## The idea

Phase 2 fed the reader pre-cut pieces with no clock. Phase 3-Sim streams recorded brain data live, one piece at a time on a timer, as if a headband were sending it now. The reader answers in the moment. We measure accuracy and answer speed (latency). No headband, no person, no equipment.

## The design

Fixed in advance:

- Person: subject 1 only (Brick 1's finding: personal data must be the main training).
- Train: subject 1's runs 6 and 10, standard pipeline (standardize, 8–30 Hz filter, 4-second epochs), CSP (n_components=4, reg=None, log=True, norm_trace=False) + LDA — the same reader as Phase 2.
- Stream: subject 1's run 14 epochs, sent one at a time in order, one piece every 5 seconds, as if arriving live. Run 14 is never used in training.
- For each piece, print one line and append to stream_log.csv: piece number, prediction (LEFT or RIGHT), true label, CORRECT or WRONG, and latency in milliseconds (time from the piece arriving to the answer being produced).
- Final summary printed: total pieces, correct count, accuracy %, mean latency, and maximum latency.

## The gate

Fixed in advance and does not move: PASS if accuracy is 80% or higher and mean latency is 1000 ms or less. Below either number is FAIL, recorded as FAIL. One attempt as designed.

## What this is not

This is not a real headband, a real person, or a live brain — it is recorded data streamed as if live. It proves the live loop and its speed. It does not prove real-head conditions (hair, movement, fit); those belong to the real Phase 3, which stays parked until evidence and budget justify it.