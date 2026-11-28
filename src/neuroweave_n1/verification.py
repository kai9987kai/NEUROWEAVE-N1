"""Engineering verification suite for NEUROWEAVE-N1 virtual circuits.

Runs waveform fidelity checks, channel-independence tests, reset/saturation recovery,
Monte Carlo component tolerance sweeps, temperature proxy sweeps, and recurrent
stability stress tests. Emits an explicit independent hardware review checklist.
"""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from neuroweave_n1.circuits import CircuitAssumptions, CircuitSimulator, VirtualN1Circuit
from neuroweave_n1.connectome import MicroConnectome
from neuroweave_n1.neuron import NeuroweaveN1Neuron, NeuronSpec, generate_test_waveforms


def run_waveform_fidelity_test(
    ideal_circuit: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare VirtualN1Circuit membrane waveform against NeuroweaveN1Neuron reference."""
    spec = NeuronSpec(name="N1_fidelity_test")
    waveforms = generate_test_waveforms(n_steps=800, dt_s=1e-4)

    ref = NeuroweaveN1Neuron(spec)
    n = len(waveforms["t_s"])
    ref_v = np.zeros(n, dtype=np.float64)
    ref_spikes = np.zeros(n, dtype=np.float64)
    for k in range(n):
        out = ref.step(
            exc_inputs=(
                waveforms["ei_exc"][k],
                waveforms["step"][k],
                waveforms["ramp"][k] * 0.5,
                waveforms["impulse"][k],
            ),
            inh_inputs=(waveforms["ei_inh"][k], 0.0, 0.0, 0.0),
        )
        ref_v[k] = out["v_mem"]
        ref_spikes[k] = out["fired"]

    assumptions = CircuitAssumptions(ideal_mode=ideal_circuit)
    sim = CircuitSimulator()
    cir_res = sim.run_transient(spec, waveforms, assumptions=assumptions, seed=seed)
    cir_v = cir_res["v_mem"]
    cir_spikes = cir_res["spikes"]

    rmse = float(np.sqrt(np.mean((ref_v - cir_v) ** 2)))
    corr = float(np.corrcoef(ref_v, cir_v)[0, 1]) if np.std(ref_v) > 1e-9 else 1.0
    spike_diff = abs(int(np.sum(ref_spikes)) - int(np.sum(cir_spikes)))

    min_corr = 0.95 if ideal_circuit else 0.80
    return {
        "backend": cir_res["backend"],
        "ideal_circuit": ideal_circuit,
        "rmse_v": round(rmse, 6),
        "pearson_r": round(corr, 6),
        "ref_spike_count": int(np.sum(ref_spikes)),
        "cir_spike_count": int(np.sum(cir_spikes)),
        "spike_count_diff": spike_diff,
        "pass_fidelity": bool(rmse < 0.15 and corr > min_corr and spike_diff <= 1),
        "t_s": waveforms["t_s"].tolist(),
        "ref_v_mem": ref_v.tolist(),
        "cir_v_mem": cir_v.tolist(),
        "v_dend_0": cir_res["v_dend"][:, 0].tolist(),
        "v_dend_1": cir_res["v_dend"][:, 1].tolist(),
        "v_dend_2": cir_res["v_dend"][:, 2].tolist(),
        "v_dend_3": cir_res["v_dend"][:, 3].tolist(),
    }


def run_channel_independence_test() -> Dict[str, Any]:
    """Verify changing S1 weight does not collapse or erase S2..S6 channel dynamics."""
    spec_a = NeuronSpec(name="ch_a", soma_weights=(0.30, 0.25, 0.15, 0.20, 0.15, 0.20))
    spec_b = NeuronSpec(name="ch_b", soma_weights=(0.00, 0.25, 0.15, 0.20, 0.15, 0.20))
    na = NeuroweaveN1Neuron(spec_a)
    nb = NeuroweaveN1Neuron(spec_b)
    for _ in range(100):
        oa = na.step(exc_inputs=(0.8, 0.6, 0.4, 0.5))
        ob = nb.step(exc_inputs=(0.8, 0.6, 0.4, 0.5))
    # S2..S6 voltages must remain active and nearly identical despite S1 weight zeroed
    s2_6_diff = float(np.max(np.abs(oa["v_soma_ch"][1:] - ob["v_soma_ch"][1:])))
    return {
        "s2_to_s6_max_delta_v": round(s2_6_diff, 6),
        "pass_independence": bool(s2_6_diff < 0.05),
    }


def run_monte_carlo_tolerance_sweep(n_trials: int = 20, seed: int = 100) -> Dict[str, Any]:
    """Evaluate circuit stability and spike-count variance under +/-1% R, +/-5% C, and noise."""
    spec = NeuronSpec(name="N1_mc")
    waveforms = generate_test_waveforms(n_steps=600, dt_s=1e-4)
    sim = CircuitSimulator()
    spike_counts: List[int] = []
    rmses: List[float] = []

    ref_res = run_waveform_fidelity_test(ideal_circuit=True, seed=seed)
    ref_v = np.array(ref_res["ref_v_mem"][:600])

    for i in range(n_trials):
        res = sim.run_transient(
            spec,
            waveforms,
            assumptions=CircuitAssumptions(ideal_mode=False),
            seed=seed + i,
        )
        spike_counts.append(res["spike_count"])
        rmses.append(float(np.sqrt(np.mean((ref_v - res["v_mem"]) ** 2))))

    return {
        "n_trials": n_trials,
        "spike_count_mean": round(float(np.mean(spike_counts)), 3),
        "spike_count_std": round(float(np.std(spike_counts)), 3),
        "rmse_mean_v": round(float(np.mean(rmses)), 5),
        "rmse_max_v": round(float(np.max(rmses)), 5),
        "all_bounded_no_nan": bool(np.all(np.isfinite(rmses))),
        "spike_counts": spike_counts,
    }


def run_temperature_proxy_sweep() -> List[Dict[str, Any]]:
    """Sweep ambient temperature proxy (-10 C, 25 C, 65 C) on N1 circuit."""
    spec = NeuronSpec(name="N1_temp")
    waveforms = generate_test_waveforms(n_steps=600, dt_s=1e-4)
    sim = CircuitSimulator()
    results = []
    for temp_c in (-10.0, 25.0, 65.0):
        res = sim.run_transient(
            spec,
            waveforms,
            assumptions=CircuitAssumptions(ideal_mode=False, temp_c=temp_c),
            seed=42,
        )
        results.append({
            "temp_c": temp_c,
            "spike_count": res["spike_count"],
            "v_mem_max": round(float(np.max(res["v_mem"])), 4),
            "v_mem_min": round(float(np.min(res["v_mem"])), 4),
        })
    return results


def run_saturation_and_reset_test() -> Dict[str, Any]:
    """Inject extreme drive and verify rail clamping and post-stimulus recovery."""
    cir = VirtualN1Circuit(assumptions=CircuitAssumptions(ideal_mode=False), seed=7)
    for _ in range(150):
        cir.step(exc_inputs=(2.0, 2.0, 2.0, 2.0))
    peak_v = float(cir.v_mem)
    for _ in range(1200):
        cir.step(exc_inputs=(0.0, 0.0, 0.0, 0.0))
    recovered_v = float(cir.v_mem)
    return {
        "peak_v_clamped": round(peak_v, 4),
        "recovered_v": round(recovered_v, 4),
        "within_rails": bool(0.0 <= peak_v <= 3.3 and 0.0 <= recovered_v <= 3.3),
        "recovered_near_rest": bool(abs(recovered_v - 0.8) < 0.15),
    }


def run_recurrent_stress_test(n_neurons: int = 16, steps: int = 300, seed: int = 42) -> Dict[str, Any]:
    """Stress-test 16-neuron recurrent micro-connectome for bounded activity and stability."""
    net = MicroConnectome(n_neurons=n_neurons, variant="n1_full", seed=seed)
    drive = np.full(n_neurons, 0.9, dtype=np.float64)
    spike_totals = []
    nan_detected = False
    for _ in range(steps):
        out = net.step(sensory_drive=drive, context_drive=0.3, reward_signal=0.1)
        if not np.all(np.isfinite(out["v_mems"])):
            nan_detected = True
        spike_totals.append(int(np.sum(out["spikes"])))
    return {
        "n_neurons": n_neurons,
        "steps": steps,
        "nan_detected": nan_detected,
        "mean_spikes_per_step": round(float(np.mean(spike_totals)), 3),
        "max_spikes_per_step": int(np.max(spike_totals)),
        "stable": bool(not nan_detected and np.max(spike_totals) <= n_neurons),
    }


def get_independent_review_checklist() -> List[Dict[str, str]]:
    """Return mandatory hardware-readiness checklist marking unvalidated electrical details."""
    return [
        {"item": "Op-amp GBW & phase margin with capacitive load", "status": "UNVALIDATED_VIRTUAL_ONLY", "notes": "Verify TLV9064 stability with 100nF + series isolation resistor in SPICE/bench."},
        {"item": "Analog switch charge injection & leakage", "status": "UNVALIDATED_VIRTUAL_ONLY", "notes": "Measure reset-switch charge injection on C_mem."},
        {"item": "Power supply decoupling & ground return", "status": "UNVALIDATED_VIRTUAL_ONLY", "notes": "Add 100nF + 10uF per rail IC; separate analog/digital ground."},
        {"item": "Thermal & supply-rail brownout protection", "status": "UNVALIDATED_VIRTUAL_ONLY", "notes": "Use current-limited bench supply (<= 50mA) for first N1 bring-up."},
        {"item": "DAC/switched-resistor crosstalk", "status": "UNVALIDATED_VIRTUAL_ONLY", "notes": "Shield SPI/I2C lines from high-impedance dendritic nodes."},
    ]


def run_full_verification_suite() -> Dict[str, Any]:
    """Execute all engineering verification checks and aggregate results."""
    return {
        "fidelity_ideal": run_waveform_fidelity_test(ideal_circuit=True),
        "fidelity_nonideal": run_waveform_fidelity_test(ideal_circuit=False),
        "channel_independence": run_channel_independence_test(),
        "monte_carlo": run_monte_carlo_tolerance_sweep(n_trials=20),
        "temperature_sweep": run_temperature_proxy_sweep(),
        "saturation_reset": run_saturation_and_reset_test(),
        "recurrent_stress": run_recurrent_stress_test(),
        "review_checklist": get_independent_review_checklist(),
    }
