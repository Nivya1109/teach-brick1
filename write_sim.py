import csv

import numpy as np
from brian2 import (
    Clock,
    Network,
    NeuronGroup,
    SpikeGeneratorGroup,
    SpikeMonitor,
    Synapses,
    Hz,
    mV,
    ms,
    prefs,
    seed,
    start_scope,
)


SEED = 42
NEURONS_PER_GROUP = 20
INITIAL_WEIGHT_MV = 0.15
MAX_WEIGHT_MV = 1.50
STDP_LEARNING_RATE_MV = 0.05
TAU_STDP_MS = 20.0
PAIR_DELAY_MS = 15.0
PAIR_INTERVAL_MS = 200.0
INITIAL_PAIRING_ROUNDS = 30
DRIVE_STRENGTH_MV = 20.0
PROBE_DRIVE_MV = 20.0
BASELINE_PROBE_MS = 10.0
PROBE_WINDOW_MS = 100.0
DELAY_MS = 1000.0
BACKGROUND_RATE_HZ = 1.0
BACKGROUND_DRIVE_MV = 0.1
MAX_RUNS = 4

prefs.codegen.target = "numpy"
np.random.seed(SEED)
seed(SEED)


def make_group(name, clock):
    group = NeuronGroup(
        NEURONS_PER_GROUP,
        "dv/dt = (-65*mV - v) / (20*ms) : volt (unless refractory)",
        threshold="v > -50*mV",
        reset="v = -65*mV",
        refractory=2 * ms,
        method="exact",
        clock=clock,
        name=name,
    )
    group.v = -65 * mV
    return group


def make_stimulus_source(times_ms, name, clock):
    times_ms = np.asarray(times_ms, dtype=float)
    indices = np.tile(np.arange(NEURONS_PER_GROUP), len(times_ms))
    event_times = np.repeat(times_ms, NEURONS_PER_GROUP) * ms
    return SpikeGeneratorGroup(
        NEURONS_PER_GROUP,
        indices,
        event_times,
        clock=clock,
        name=name,
    )


def connect_drive(source, target, drive_strength_mv, name):
    drive = Synapses(
        source,
        target,
        on_pre="v_post += drive_strength",
        namespace={"drive_strength": drive_strength_mv * mV},
        name=name,
    )
    drive.connect(i=np.arange(NEURONS_PER_GROUP), j=np.arange(NEURONS_PER_GROUP))
    return drive


def make_background_events(start_ms, end_ms, rng):
    indices = []
    times_ms = []
    event_count_mean = BACKGROUND_RATE_HZ * (end_ms - start_ms) / 1000.0
    for neuron_index in range(2 * NEURONS_PER_GROUP):
        event_count = int(rng.poisson(event_count_mean))
        if event_count:
            event_times = rng.uniform(start_ms, end_ms, size=event_count)
            indices.extend([neuron_index] * event_count)
            times_ms.extend(event_times.tolist())

    if not times_ms:
        return np.asarray([], dtype=int), np.asarray([], dtype=float)

    order = np.argsort(times_ms)
    return np.asarray(indices, dtype=int)[order], np.asarray(times_ms)[order]


def build_network(
    name,
    probe_times_ms,
    x_write_times_ms,
    y_write_times_ms,
    background_indices,
    background_times_ms,
    drive_strength_mv,
    stdp_learning_rate_mv,
):
    clock = Clock(dt=0.1 * ms, name=f"{name}_clock")
    group_x = make_group(f"{name}_group_x", clock)
    group_y = make_group(f"{name}_group_y", clock)

    x_to_y = Synapses(
        group_x,
        group_y,
        model="""
            w : volt
            dApre/dt = -Apre / tau_stdp : volt (event-driven)
            dApost/dt = -Apost / tau_stdp : volt (event-driven)
        """,
        on_pre="""
            v_post += w
            Apre += A_plus
            w = clip(w + Apost, 0*mV, w_max)
        """,
        on_post="""
            Apost += A_minus
            w = clip(w + Apre, 0*mV, w_max)
        """,
        namespace={
            "tau_stdp": TAU_STDP_MS * ms,
            "A_plus": stdp_learning_rate_mv * mV,
            "A_minus": -stdp_learning_rate_mv * mV,
            "w_max": MAX_WEIGHT_MV * mV,
        },
        name=f"{name}_stdp_synapses",
    )
    x_to_y.connect()
    x_to_y.w = INITIAL_WEIGHT_MV * mV

    probe_source = make_stimulus_source(
        probe_times_ms,
        f"{name}_probe_source",
        clock,
    )
    probe_drive = connect_drive(
        probe_source,
        group_x,
        PROBE_DRIVE_MV,
        f"{name}_probe_drive",
    )

    write_x_source = make_stimulus_source(
        x_write_times_ms,
        f"{name}_write_x_source",
        clock,
    )
    write_x_drive = connect_drive(
        write_x_source,
        group_x,
        drive_strength_mv,
        f"{name}_write_x_drive",
    )

    write_y_source = make_stimulus_source(
        y_write_times_ms,
        f"{name}_write_y_source",
        clock,
    )
    write_y_drive = connect_drive(
        write_y_source,
        group_y,
        drive_strength_mv,
        f"{name}_write_y_drive",
    )

    background_source = SpikeGeneratorGroup(
        2 * NEURONS_PER_GROUP,
        background_indices,
        background_times_ms * ms,
        clock=clock,
        name=f"{name}_background_source",
    )
    background_to_x = Synapses(
        background_source,
        group_x,
        on_pre="v_post += background_drive",
        namespace={"background_drive": BACKGROUND_DRIVE_MV * mV},
        name=f"{name}_background_to_x",
    )
    background_to_x.connect(
        i=np.arange(NEURONS_PER_GROUP),
        j=np.arange(NEURONS_PER_GROUP),
    )
    background_to_y = Synapses(
        background_source,
        group_y,
        on_pre="v_post += background_drive",
        namespace={"background_drive": BACKGROUND_DRIVE_MV * mV},
        name=f"{name}_background_to_y",
    )
    background_to_y.connect(
        i=np.arange(NEURONS_PER_GROUP, 2 * NEURONS_PER_GROUP),
        j=np.arange(NEURONS_PER_GROUP),
    )

    monitor_x = SpikeMonitor(group_x, name=f"{name}_monitor_x")
    monitor_y = SpikeMonitor(group_y, name=f"{name}_monitor_y")
    network = Network(
        group_x,
        group_y,
        x_to_y,
        probe_source,
        probe_drive,
        write_x_source,
        write_x_drive,
        write_y_source,
        write_y_drive,
        background_source,
        background_to_x,
        background_to_y,
        monitor_x,
        monitor_y,
    )
    return network, x_to_y, monitor_x, monitor_y


def count_spikes_in_window(monitor, start_ms, end_ms):
    spike_times_ms = np.asarray(monitor.t / ms)
    return int(np.count_nonzero((spike_times_ms >= start_ms) & (spike_times_ms < end_ms)))


def mean_weight_millivolts(synapses):
    return float(np.mean(np.asarray(synapses.w[:] / mV)))


def record_probe(writer, run_number, network_name, probe_name, response, mean_weight, rounds, drive_mv, lr_mv):
    writer.writerow(
        [
            run_number,
            network_name,
            probe_name,
            response,
            f"{mean_weight:.6f}",
            rounds,
            f"{drive_mv:.2f}",
            f"{lr_mv:.4f}",
            "",
        ]
    )


def run_network(network, x_to_y, monitor_y, baseline_end_ms, post_probe_ms, delayed_probe_ms):
    network.run(baseline_end_ms * ms)
    baseline_response = count_spikes_in_window(
        monitor_y,
        BASELINE_PROBE_MS,
        BASELINE_PROBE_MS + PROBE_WINDOW_MS,
    )
    mean_weight_before = mean_weight_millivolts(x_to_y)

    current_time_ms = float(network.t / ms)
    network.run((post_probe_ms - current_time_ms) * ms)
    mean_weight_after = mean_weight_millivolts(x_to_y)
    network.run(PROBE_WINDOW_MS * ms)
    post_response = count_spikes_in_window(
        monitor_y,
        post_probe_ms,
        post_probe_ms + PROBE_WINDOW_MS,
    )

    network.run(DELAY_MS * ms)
    network.run(PROBE_WINDOW_MS * ms)
    delayed_response = count_spikes_in_window(
        monitor_y,
        delayed_probe_ms,
        delayed_probe_ms + PROBE_WINDOW_MS,
    )

    return {
        "baseline_response": baseline_response,
        "post_response": post_response,
        "delayed_response": delayed_response,
        "mean_weight_before": mean_weight_before,
        "mean_weight_after": mean_weight_after,
    }


def print_probe_table(results, run_number):
    print(f"Run {run_number} probe results:")
    print(
        "  Network | Baseline Y response | Post-write Y response | "
        "Delayed Y response | Mean weight before (mV) | Mean weight after (mV)"
    )
    for network_name in ("write", "sham"):
        result = results[network_name]
        print(
            f"  {network_name:7} | {result['baseline_response']:19d} | "
            f"{result['post_response']:20d} | {result['delayed_response']:18d} | "
            f"{result['mean_weight_before']:23.4f} | "
            f"{result['mean_weight_after']:22.4f}"
        )


def main():
    print(f"Random seed: {SEED}")
    print("Fixed parameters:")
    print(f"  Neurons per group: {NEURONS_PER_GROUP}")
    print(f"  Initial X-to-Y weight: {INITIAL_WEIGHT_MV:.3f} mV")
    print(f"  STDP window time constant: {TAU_STDP_MS:.1f} ms")
    print(f"  Pairing delay: {PAIR_DELAY_MS:.1f} ms")
    print(f"  Initial pairing rounds: {INITIAL_PAIRING_ROUNDS}")
    print(f"  Drive strength: {DRIVE_STRENGTH_MV:.1f} mV")
    print(f"  Initial STDP learning rate: {STDP_LEARNING_RATE_MV:.3f} mV")
    print(f"  Probe window: {PROBE_WINDOW_MS:.0f} ms")
    print(f"  Simulated delay: {DELAY_MS:.0f} ms")
    print(f"  Background rate during delay: {BACKGROUND_RATE_HZ:.1f} Hz per input")
    print(f"  Maximum runs: {MAX_RUNS}")

    adjustments = []
    run_summaries = []
    pairing_rounds = INITIAL_PAIRING_ROUNDS
    drive_strength_mv = DRIVE_STRENGTH_MV
    stdp_learning_rate_mv = STDP_LEARNING_RATE_MV

    with open("write_log.csv", "w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file, lineterminator="\n")
        writer.writerow(
            [
                "run",
                "network",
                "probe",
                "y_spikes",
                "mean_weight_mV",
                "pairing_rounds",
                "drive_strength_mV",
                "stdp_learning_rate_mV",
                "adjustment",
            ]
        )

        for run_number in range(1, MAX_RUNS + 1):
            start_scope()
            np.random.seed(SEED)
            seed(SEED)
            rng = np.random.default_rng(SEED)

            x_times_ms = (
                300.0 + np.arange(pairing_rounds, dtype=float) * PAIR_INTERVAL_MS
            )
            write_y_times_ms = x_times_ms + PAIR_DELAY_MS
            sham_offsets_ms = rng.uniform(60.0, 140.0, size=pairing_rounds)
            sham_y_times_ms = x_times_ms + sham_offsets_ms

            last_protocol_time_ms = max(
                float(np.max(x_times_ms)),
                float(np.max(write_y_times_ms)),
                float(np.max(sham_y_times_ms)),
            )
            post_probe_ms = last_protocol_time_ms + 100.0
            post_probe_end_ms = post_probe_ms + PROBE_WINDOW_MS
            delayed_probe_ms = post_probe_end_ms + DELAY_MS
            delayed_end_ms = delayed_probe_ms + PROBE_WINDOW_MS
            background_indices, background_times_ms = make_background_events(
                post_probe_end_ms,
                delayed_probe_ms,
                rng,
            )
            probe_times_ms = np.asarray(
                [BASELINE_PROBE_MS, post_probe_ms, delayed_probe_ms]
            )
            baseline_end_ms = BASELINE_PROBE_MS + PROBE_WINDOW_MS

            print(
                f"Run {run_number}: pairings {pairing_rounds} | "
                f"drive {drive_strength_mv:.1f} mV | "
                f"STDP learning rate {stdp_learning_rate_mv:.4f} mV"
            )

            write_network, write_synapses, write_monitor_x, write_monitor_y = build_network(
                "write",
                probe_times_ms,
                x_times_ms,
                write_y_times_ms,
                background_indices,
                background_times_ms,
                drive_strength_mv,
                stdp_learning_rate_mv,
            )
            sham_network, sham_synapses, sham_monitor_x, sham_monitor_y = build_network(
                "sham",
                probe_times_ms,
                x_times_ms,
                sham_y_times_ms,
                background_indices,
                background_times_ms,
                drive_strength_mv,
                stdp_learning_rate_mv,
            )

            write_results = run_network(
                write_network,
                write_synapses,
                write_monitor_y,
                baseline_end_ms,
                post_probe_ms,
                delayed_probe_ms,
            )
            sham_results = run_network(
                sham_network,
                sham_synapses,
                sham_monitor_y,
                baseline_end_ms,
                post_probe_ms,
                delayed_probe_ms,
            )
            run_results = {"write": write_results, "sham": sham_results}
            print_probe_table(run_results, run_number)

            for network_name in ("write", "sham"):
                network_result = run_results[network_name]
                for probe_name, response_key, weight_key in (
                    ("baseline", "baseline_response", "mean_weight_before"),
                    ("post_write", "post_response", "mean_weight_after"),
                    ("delayed", "delayed_response", "mean_weight_after"),
                ):
                    record_probe(
                        writer,
                        run_number,
                        network_name,
                        probe_name,
                        network_result[response_key],
                        network_result[weight_key],
                        pairing_rounds,
                        drive_strength_mv,
                        stdp_learning_rate_mv,
                    )

            post_success = write_results["post_response"] >= max(
                2 * sham_results["post_response"],
                2,
            )
            delayed_success = (
                write_results["delayed_response"] > sham_results["delayed_response"]
            )
            success = post_success and delayed_success
            run_summaries.append(
                {
                    "run": run_number,
                    "pairing_rounds": pairing_rounds,
                    "drive_strength_mv": drive_strength_mv,
                    "stdp_learning_rate_mv": stdp_learning_rate_mv,
                    "results": run_results,
                    "success": success,
                }
            )
            if success:
                print(
                    "Success bar: met (write post response at least 2x sham, "
                    "and write delayed response stronger than sham)"
                )
                print("Verdict: SUCCESS")
                break

            print(
                "Success bar: not met "
                f"(post 2x bar: {post_success}; delayed stronger: {delayed_success})"
            )
            if run_number == MAX_RUNS:
                print("Verdict: FAIL against the engineering target")
                break

            if run_number == 1:
                new_pairing_rounds = pairing_rounds + 10
                reason = (
                    "the write network did not clear both read-back criteria; "
                    "increase paired X-to-Y updates"
                )
                adjustment = (
                    f"Before run {run_number + 1}: pairing rounds "
                    f"{pairing_rounds} -> {new_pairing_rounds}; {reason}."
                )
                pairing_rounds = new_pairing_rounds
            elif run_number == 2:
                new_learning_rate = stdp_learning_rate_mv + 0.025
                reason = (
                    "the write network still did not clear both read-back "
                    "criteria; increase the STDP learning rate"
                )
                adjustment = (
                    f"Before run {run_number + 1}: STDP learning rate "
                    f"{stdp_learning_rate_mv:.4f} -> {new_learning_rate:.4f} mV; "
                    f"{reason}."
                )
                stdp_learning_rate_mv = new_learning_rate
            else:
                new_drive_strength = drive_strength_mv + 5.0
                reason = (
                    "the write network still did not clear both read-back "
                    "criteria; increase the external stimulation drive"
                )
                adjustment = (
                    f"Before run {run_number + 1}: drive strength "
                    f"{drive_strength_mv:.1f} -> {new_drive_strength:.1f} mV; "
                    f"{reason}."
                )
                drive_strength_mv = new_drive_strength

            print(f"Adjustment: {adjustment}")
            adjustments.append(adjustment)
            writer.writerow(
                [
                    run_number,
                    "",
                    "adjustment",
                    "",
                    "",
                    pairing_rounds,
                    f"{drive_strength_mv:.2f}",
                    f"{stdp_learning_rate_mv:.4f}",
                    adjustment,
                ]
            )

    print("Adjustments made:")
    if adjustments:
        for adjustment in adjustments:
            print(f"  {adjustment}")
    else:
        print("  None; the first run met the success bar.")

    return run_summaries, adjustments


if __name__ == "__main__":
    main()
