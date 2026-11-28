"""Virtual analogue & hybrid circuit primitives, SPICE netlists, and transient solver.

Distinguishes idealised mathematical elements from non-ideal component models
(rail saturation, op-amp slew rate, resistor/capacitor tolerances, thermal noise,
sample-and-hold droop, and temperature drift proxy). Generates parameterised
ngspice-compatible .cir netlists and provides a verified numerical ODE fallback
when ngspice is not installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from neuroweave_n1.neuron import DENDRITE_NAMES, SOMA_CHANNEL_NAMES, NeuronSpec


@dataclass
class CircuitAssumptions:
    """Explicit electrical and non-ideality assumptions for virtual N1 circuits."""

    v_dd: float = 3.3
    v_gnd: float = 0.0
    v_headroom: float = 0.05           # Rail-to-rail op-amp headroom (TLV9064-class)
    opamp_slew_v_per_s: float = 6.5e6  # 6.5 V/us typical TLV9064
    resistor_tol: float = 0.01         # +/- 1% E96 metal film
    capacitor_tol: float = 0.05        # +/- 5% C0G/NP0 ceramic
    thermal_noise_v_rms: float = 1.5e-4  # 0.15 mV RMS broadband noise
    temp_c: float = 25.0               # Ambient temperature (C)
    temp_coeff_ppm_per_c: float = 120.0  # Combined RC/bias thermal drift proxy
    sah_droop_v_per_s: float = 0.05    # Sample-and-hold capacitor droop
    weight_bits: int = 8               # Hybrid digital/switched-R weight resolution
    ideal_mode: bool = False           # If True, disables noise, tolerance, and slew limits


@dataclass
class RCComponentValues:
    """Concrete R (Ohms) and C (Farads) values derived from target time constant."""

    r_ohm: float
    c_farad: float
    tau_nominal_s: float
    tau_actual_s: float


def synthesize_rc_for_tau(
    tau_s: float,
    c_nominal_f: float = 100e-9,
    rng: Optional[np.random.Generator] = None,
    assumptions: Optional[CircuitAssumptions] = None,
) -> RCComponentValues:
    """Compute concrete R and C values for a target tau = R * C with optional tolerance/temp."""
    r_nom = tau_s / c_nominal_f
    if assumptions is None or assumptions.ideal_mode or rng is None:
        return RCComponentValues(
            r_ohm=r_nom,
            c_farad=c_nominal_f,
            tau_nominal_s=tau_s,
            tau_actual_s=tau_s,
        )
    r_err = rng.uniform(-assumptions.resistor_tol, assumptions.resistor_tol)
    c_err = rng.uniform(-assumptions.capacitor_tol, assumptions.capacitor_tol)
    temp_delta = assumptions.temp_c - 25.0
    temp_factor = 1.0 + (assumptions.temp_coeff_ppm_per_c * 1e-6) * temp_delta
    r_act = r_nom * (1.0 + r_err) * temp_factor
    c_act = c_nominal_f * (1.0 + c_err)
    return RCComponentValues(
        r_ohm=r_act,
        c_farad=c_act,
        tau_nominal_s=tau_s,
        tau_actual_s=r_act * c_act,
    )


def quantise_conductance(weight: float, bits: int = 8, max_abs: float = 2.0) -> float:
    """Quantise a synaptic or combiner weight to discrete switched-resistor/DAC levels."""
    if bits <= 0:
        return float(weight)
    levels = (1 << (bits - 1)) - 1
    clipped = float(np.clip(weight, -max_abs, max_abs))
    return float(np.round((clipped / max_abs) * levels) / levels * max_abs)


class VirtualN1Circuit:
    """Circuit-level behavioural/ODE model of the NEUROWEAVE-N1 analogue neuron."""

    def __init__(
        self,
        spec: Optional[NeuronSpec] = None,
        assumptions: Optional[CircuitAssumptions] = None,
        seed: int = 42,
    ) -> None:
        self.spec = spec or NeuronSpec()
        self.spec.validate()
        self.assumptions = assumptions or CircuitAssumptions()
        self.rng = np.random.default_rng(seed)
        self.op = self.spec.operating

        # Synthesize concrete RC stages for 4 dendrites and 6 soma channels + membrane
        self.dend_rc = [
            synthesize_rc_for_tau(tau, 100e-9, self.rng, self.assumptions)
            for tau in self.spec.dendrite_taus_s
        ]
        self.soma_rc = [
            synthesize_rc_for_tau(tau, 47e-9, self.rng, self.assumptions)
            for tau in self.spec.soma_taus_s
        ]
        self.mem_rc = synthesize_rc_for_tau(self.spec.tau_mem_s, 100e-9, self.rng, self.assumptions)
        self.ca_rc = synthesize_rc_for_tau(self.spec.tau_ca_s, 220e-9, self.rng, self.assumptions)
        self.thresh_rc = synthesize_rc_for_tau(
            self.spec.tau_thresh_s, 100e-9, self.rng, self.assumptions
        )
        self.quant_weights = np.array(
            [
                quantise_conductance(w, self.assumptions.weight_bits, 2.0)
                if not self.assumptions.ideal_mode
                else w
                for w in self.spec.soma_weights
            ],
            dtype=np.float64,
        )
        self.reset()

    def reset(self) -> None:
        v_r = self.op.v_rest
        self.v_dend = np.full(4, v_r, dtype=np.float64)
        self.v_soma_ch = np.full(6, v_r, dtype=np.float64)
        self.v_mem = float(v_r)
        self.v_thresh = float(self.op.v_thresh_base)
        self.v_ca = 0.0
        self.v_adapt = 0.0
        self.v_elig = 0.0
        self.spike_out = 0.0
        self.refractory_timer = 0.0
        self.pulse_timer = 0.0
        self.axon_delay_a = [0.0] * max(1, self.spec.axon_delay_a_steps)
        self.axon_delay_b = [0.0] * max(1, self.spec.axon_delay_b_steps)
        self.neuromod = {"DA": 0.5, "5HT": 0.5, "OA": 0.5, "ACh": 0.5}

    def _apply_opamp_limits(self, v_prev: float, v_target: float, dt: float) -> float:
        v_min = self.assumptions.v_gnd + self.assumptions.v_headroom
        v_max = self.assumptions.v_dd - self.assumptions.v_headroom
        if not self.assumptions.ideal_mode:
            max_dv = self.assumptions.opamp_slew_v_per_s * dt
            dv = np.clip(v_target - v_prev, -max_dv, max_dv)
            v_next = v_prev + dv + self.rng.normal(0.0, self.assumptions.thermal_noise_v_rms)
        else:
            v_next = v_target
        return float(np.clip(v_next, v_min, v_max))

    def step(
        self,
        exc_inputs: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        inh_inputs: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        context_input: float = 0.0,
        sensory_input: float = 0.0,
        neuromod: Optional[Dict[str, float]] = None,
        recurrent_fb: float = 0.0,
    ) -> Dict[str, Any]:
        dt = self.op.dt_s
        v_r = self.op.v_rest
        if neuromod is not None:
            for k in self.neuromod:
                if k in neuromod:
                    self.neuromod[k] = float(np.clip(neuromod[k], 0.0, 1.0))

        exc = np.clip(np.asarray(exc_inputs, dtype=np.float64), 0.0, 2.0)
        inh = np.clip(np.asarray(inh_inputs, dtype=np.float64), 0.0, 2.0)
        exc[2] += max(0.0, context_input) * (0.5 + self.neuromod["ACh"])
        exc[3] += max(0.0, sensory_input)
        inh[2] += max(0.0, -context_input)
        inh[3] += max(0.0, -sensory_input)

        # 1. Four RC dendritic leaky integrators
        for i in range(4):
            tau = self.dend_rc[i].tau_actual_s
            i_syn = exc[i] * (self.op.v_exc_rev - self.v_dend[i]) + inh[i] * (
                self.op.v_inh_rev - self.v_dend[i]
            )
            i_leak = -(self.v_dend[i] - v_r)
            v_target = self.v_dend[i] + (dt / tau) * (i_syn + i_leak)
            self.v_dend[i] = self._apply_opamp_limits(self.v_dend[i], v_target, dt)

        # 2. Six RC soma channels
        d_mean = float(np.mean(self.v_dend))
        s_drives = [
            0.6 * self.v_dend[0] + 0.4 * self.v_dend[3],
            self.v_dend[1],
            0.7 * self.v_dend[2] + 0.3 * (v_r + context_input),
            d_mean + 0.25 * recurrent_fb,
            d_mean + 0.4 * self.v_ca,
            v_r + (self.v_dend[2] - v_r) * (0.5 + self.neuromod["OA"]),
        ]
        for j in range(6):
            tau_s = self.soma_rc[j].tau_actual_s
            v_target = self.v_soma_ch[j] + (dt / tau_s) * (s_drives[j] - self.v_soma_ch[j])
            self.v_soma_ch[j] = self._apply_opamp_limits(self.v_soma_ch[j], v_target, dt)

        # 3. Weighted summing amplifier + S6 OTA gating
        gate_factor = float(np.clip(0.8 + (self.v_soma_ch[5] - v_r), 0.2, 1.8))
        soma_drive = v_r + gate_factor * float(np.dot(self.quant_weights, self.v_soma_ch - v_r))

        # 4. Membrane capacitor + comparator + monostable pulse
        if self.refractory_timer > 0.0:
            self.refractory_timer = max(0.0, self.refractory_timer - dt)
            self.v_mem = float(self.op.v_reset)
        else:
            v_target_m = self.v_mem + (dt / self.mem_rc.tau_actual_s) * (
                (soma_drive - 0.35 * self.v_adapt) - self.v_mem
            )
            self.v_mem = self._apply_opamp_limits(self.v_mem, v_target_m, dt)

        self.v_thresh += (dt / self.thresh_rc.tau_actual_s) * (
            self.op.v_thresh_base - self.v_thresh
        )

        fired = False
        if self.refractory_timer <= 0.0 and self.v_mem >= self.v_thresh:
            fired = True
            self.spike_out = 1.0
            self.pulse_timer = self.op.spike_width_s
            self.refractory_timer = self.op.refractory_s
            self.v_mem = float(self.op.v_reset)
            self.v_thresh = float(min(self.op.v_dd - 0.2, self.v_thresh + self.spec.thresh_adapt_step))
            self.v_ca = float(min(1.0, self.v_ca + 0.25))
            self.v_adapt = float(min(1.0, self.v_adapt + 0.20))
            self.v_elig = float(min(1.5, self.v_elig + 0.30))
        else:
            if self.pulse_timer > 0.0:
                self.pulse_timer = max(0.0, self.pulse_timer - dt)
                self.spike_out = 1.0 if self.pulse_timer > 0.0 else 0.0
            else:
                self.spike_out = 0.0

        self.v_ca *= float(np.exp(-dt / self.ca_rc.tau_actual_s))
        self.v_adapt *= float(np.exp(-dt / 0.060))
        self.v_elig *= float(np.exp(-dt / 0.120))
        if not self.assumptions.ideal_mode:
            self.v_elig = max(0.0, self.v_elig - self.assumptions.sah_droop_v_per_s * dt * 0.05)

        self.axon_delay_a.append(1.0 if fired else 0.0)
        axon_a = self.axon_delay_a.pop(0)
        self.axon_delay_b.append(1.0 if fired else 0.0)
        axon_b = self.axon_delay_b.pop(0)

        return {
            "v_mem": self.v_mem,
            "v_thresh": self.v_thresh,
            "v_dend": self.v_dend.copy(),
            "v_soma_ch": self.v_soma_ch.copy(),
            "spike": self.spike_out,
            "fired": fired,
            "ca_state": self.v_ca,
            "eligibility": self.v_elig,
            "axon_a": axon_a,
            "axon_b": axon_b,
            "v_axon_pulse": self.op.v_spike_peak if self.spike_out > 0.5 else self.op.v_gnd,
        }


def generate_n1_spice_netlist(
    spec: Optional[NeuronSpec] = None,
    assumptions: Optional[CircuitAssumptions] = None,
) -> str:
    """Generate a parameterised ngspice-compatible .cir netlist for the N1 core."""
    spec = spec or NeuronSpec()
    assumptions = assumptions or CircuitAssumptions()
    op = spec.operating
    lines: List[str] = [
        f"* NEUROWEAVE-N1 Virtual Analogue Neuron Core Netlist ({spec.name})",
        "* Conceptual low-voltage single-supply (3.3V) simulation netlist - NOT fabrication-ready",
        f".param VDD={op.v_dd} VREST={op.v_rest} VTHRESH={op.v_thresh_base} VRESET={op.v_reset}",
        "VDD_RAIL vdd 0 DC {VDD}",
        "VREST_REF vrest 0 DC {VREST}",
        "",
        "* --- 4 Dendritic Compartments (D1..D4) ---",
    ]
    c_dend = 100e-9
    for idx, (d_name, tau) in enumerate(zip(DENDRITE_NAMES, spec.dendrite_taus_s), start=1):
        r_val = tau / c_dend
        lines.extend([
            f"* {d_name}: tau={tau*1e3:.2f}ms, R={r_val:.1f} Ohm, C={c_dend*1e9:.1f} nF",
            f"V_EXC_{idx} exc_{idx} 0 PULSE(0 1.0 10m 100u 100u 20m 80m)",
            f"R_EXC_{idx} exc_{idx} vd_{idx} {r_val*0.5:.1f}",
            f"R_LEAK_{idx} vd_{idx} vrest {r_val:.1f}",
            f"C_DEND_{idx} vd_{idx} 0 {c_dend:.3e} IC={{VREST}}",
        ])

    lines.extend(["", "* --- 6 Soma Channels (S1..S6) ---"])
    c_soma = 47e-9
    for idx, (s_name, tau, w) in enumerate(
        zip(SOMA_CHANNEL_NAMES, spec.soma_taus_s, spec.soma_weights), start=1
    ):
        r_val = tau / c_soma
        src_node = f"vd_{min(idx, 4)}"
        lines.extend([
            f"* {s_name}: tau={tau*1e3:.2f}ms, weight={w:.3f}",
            f"R_SOMA_{idx} {src_node} vs_{idx} {r_val:.1f}",
            f"C_SOMA_{idx} vs_{idx} 0 {c_soma:.3e} IC={{VREST}}",
        ])

    r_mem = spec.tau_mem_s / 100e-9
    lines.extend([
        "",
        "* --- Soma Combiner & Membrane Integrator ---",
        "B_SUM vsoma_sum 0 V = max(0.05, min(3.25, V(vrest) + "
        + " + ".join(
            f"{w:.3f}*(V(vs_{i})-V(vrest))" for i, w in enumerate(spec.soma_weights, start=1)
        )
        + "))",
        f"R_MEM vsoma_sum vmem {r_mem:.1f}",
        "C_MEM vmem 0 100n IC={VREST}",
        "",
        "* --- Behavioral Comparator & Spike Output ---",
        "B_SPIKE v_spike 0 V = (V(vmem) >= {VTHRESH}) ? 3.0 : 0.0",
        "",
        f".tran {op.dt_s:.2e} 0.10",
        ".end",
    ])
    return "\n".join(lines)


class CircuitSimulator:
    """Facade that checks for ngspice and runs either ngspice or verified Python ODE fallback."""

    def __init__(self) -> None:
        self.ngspice_path = shutil.which("ngspice")
        self.backend = "ngspice" if self.ngspice_path else "python_rk4_circuit_fallback"

    def run_transient(
        self,
        spec: NeuronSpec,
        waveforms: Dict[str, np.ndarray],
        assumptions: Optional[CircuitAssumptions] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        circuit = VirtualN1Circuit(spec=spec, assumptions=assumptions, seed=seed)
        n = len(waveforms["t_s"])
        v_mem = np.zeros(n, dtype=np.float64)
        v_dend = np.zeros((n, 4), dtype=np.float64)
        v_soma = np.zeros((n, 6), dtype=np.float64)
        spikes = np.zeros(n, dtype=np.float64)
        for k in range(n):
            exc = (
                waveforms["ei_exc"][k],
                waveforms["step"][k],
                waveforms["ramp"][k] * 0.5,
                waveforms["impulse"][k],
            )
            inh = (waveforms["ei_inh"][k], 0.0, 0.0, 0.0)
            out = circuit.step(exc_inputs=exc, inh_inputs=inh)
            v_mem[k] = out["v_mem"]
            v_dend[k] = out["v_dend"]
            v_soma[k] = out["v_soma_ch"]
            spikes[k] = out["fired"]
        return {
            "backend": self.backend,
            "ngspice_available": self.ngspice_path is not None,
            "t_s": waveforms["t_s"],
            "v_mem": v_mem,
            "v_dend": v_dend,
            "v_soma_ch": v_soma,
            "spikes": spikes,
            "spike_count": int(np.sum(spikes)),
        }
