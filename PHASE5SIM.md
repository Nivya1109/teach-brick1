# Phase 5-Sim — Write Test in a Simulated Brain (development build)

## The idea

Until now the learner improved itself by practicing. This test tries the other direction: putting one small pattern into a simulated spiking-neuron brain from outside, then checking the pattern is really there afterwards. Write network: group X is activated, then group Y, paired in that order many times, so the connections from X to Y strengthen by the network's own plasticity rule. Sham network: the same total activity, but unpaired/random order, so no specific link should form. Read-back: after writing stops, stimulate X alone and measure how strongly Y responds; probe again after a simulated delay to check the pattern persists.

## Success bar (engineering target)

The write network's Y response to the X probe is at least 2x the sham network's, and still clearly stronger at the delayed probe. Tuning is allowed and must be logged in results.md.

## Scope

This is a simulated model — it tests the write protocol in the model, not writing into a real brain.
