# Brick 2 — Cross-Day Test on Recorded Data

## The idea

Brick 1 read one person in one sitting. Brick 2 asks: does the reading still work on a different day? The data is a famous public dataset — real people recorded on two different days. Train on Day 1, test on Day 2. No headband, no person, no equipment.

## The design

Fixed in advance:

- Dataset: BCI Competition IV-2a via MOABB (BNCI2014_001), with 9 subjects and two sessions recorded on different days.
- Task: imagined left-hand versus right-hand only (chance level: 50%).
- For each subject, train the Brick 1 reader (CSP with 4 components + LDA) on session 1 and test it on session 2.
- Also record session 1 within-session 5-fold cross-validation accuracy as the Day 1 reference.
- Report each subject's Day 1 reference, Day 2 accuracy, and Day 1-to-Day 2 accuracy drop in percentage points; report mean Day 2 accuracy and mean drop across all 9 subjects.

## The gate

Fixed in advance and does not move: mean Day 2 accuracy of 70% or higher = PASS. Below 70% = FAIL, recorded as FAIL. One attempt as designed.

## What this is not

This is not a live test or a device — it is a real-brain cross-day test using recordings already made in a lab.
